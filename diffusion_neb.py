'''
This file performs NEB calculation of the adsorbate on the metal surface.
'''

import argparse
import numpy as np
from pathlib import Path
import sys

from ase.db import connect
from ase.mep import NEB, NEBTools
from ase.optimize import BFGS, FIRE
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('metal', choices= s.FCC_METALS)
    p.add_argument('ads', choices= s.ADSORBATES)
    p.add_argument('--dry-run', action='store_true',
                   help='build and describe the structure, no GPAW')

    return p.parse_args()

def scan_point_atoms(metal, ads, point):
    '''
    This function gets one finished scan point, ready for NEB.

    metal           - name of the metal
    ads             - name of the adsorbate
    point           - index of the scan point we want (0 = first)

    Returns the structure of atoms.
    '''

    path = h.result_db_path('diffusion_scan', metal, ads)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run diffusion_scan.py {metal} {ads}')
    row = h.finished_row(connect(path), metal = metal, ads = ads, step = 'dif_scan', 
                         point = point, ecut = s.ECUT)
    if row is None:
        raise LookupError(f'''no row with the specified combination in {path}:
        diffusion_scan.py {metal} {ads} not finished''')

    else:
        return h.slab_constraints(row.toatoms())

def end_point_index(metal,ads):
    '''
    This function is responsible to tell the user the scan point which is the end image.

    metal           - name of the metal
    ads             - name of the adsorbate

    Returns the integer denoting the scan point of the end image.
    '''

    path = h.result_db_path('diffusion_scan', metal, ads)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run diffusion_scan.py {metal} {ads}')
    row = h.finished_row(connect(path), metal = metal, ads = ads, step = 'summary')
    if row is None:
        raise LookupError(f'no summary row in {path}: diffusion_scan.py {metal} {ads} not finished')
    return row.points // 2

def relax_endpoint(metal, ads, which, point):
    '''
    This is the compute function for run_checkpoint.

    metal           - name of the metal
    ads             - name of the adsorbate
    which           - "start" or "end" (required for trajectory directory)
    point           - point at which relaxation is to be done

    Returns structure of atom and the scan point.
    '''

    s.TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    traj_path = str(s.TRAJ_DIR / f'neb_{metal}_{ads}_{which}.traj')
    atoms = scan_point_atoms(metal, ads, point)
    atoms.calc = h.gpaw_calculator(f'{metal}_{ads}_neb_{which}',
                                   symmetry={'point_group': False})
    BFGS(atoms, trajectory= traj_path).run(fmax=s.FMAX, steps=s.OPT_STEPS)
    return atoms, {'scan_point': point}

def make_band(start, end, n_images, metal, ads, gpaw_calc = True):
    """
    This function makes the bands for the NEB calculations.

    start           - atomic structure at starting point
    end             - atomic structure at end point
    n_images        - number of images for NEB calculation
    matal           - name of the metal
    ads             - name of the adsorbate

    Returns the tuple with initial neb structure and images.
    """

    images = [start] + [start.copy() for _ in range(n_images)] + [end]
    neb = NEB(images, climb=False, method= 'improvedtangent')
    neb.interpolate('idpp')
    if gpaw_calc:
        for i, im in enumerate(images[1:-1], start=1):
            im.calc = h.gpaw_calculator(f'{metal}_{ads}_neb_{i}',
                                        symmetry={'point_group': False})
    return neb, images

def run_neb(neb, metal, ads):
    '''
    This function runs the NEB calculations in 2 stages.

    neb         - initial neb structure
    metal       - name of metal
    ads         - name of the adsorbate

    Returns the optimised NEB structures.
    '''
    s.TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    traj = str(s.TRAJ_DIR / f'neb_{metal}_{ads}.traj')
    FIRE(neb, trajectory=traj).run(fmax=s.NEB_FMAX_ROUGH, steps=s.OPT_STEPS)  # rough band
    parprint(f'Stage 1 done (band fmax < {s.NEB_FMAX_ROUGH}); switching on the climbing image')
    neb.climb = True
    FIRE(neb, trajectory=traj, append_trajectory=True).run(fmax=s.NEB_FMAX, steps=s.OPT_STEPS)

    return neb

def band_profile(images):
    '''
    Energy profile of the NEB calculation.

    images       - the optimised images after neb calculation

    Returns a dictionary:
        "dE"            - energy relative to the start, per point (eV)
        "i_top"         - index of point with highest energy difference (eV)
        "barrier"       - maximum energy required to transverse from start to end point (eV)
        "dE_end"        - energy difference between the starting and the ending point (eV)
        "barrier_back"  - energy released while going from saddle point to the end point (eV)
    '''

    nt = NEBTools(images)
    barrier, _ = nt.get_barrier(fit=False)        # raw image energies, no spline
    E = np.array([im.get_potential_energy() for im in images])
    dE_img = E - E[0]
    i_top = int(dE_img.argmax())

    return {
        'dE' : dE_img,
        'i_top' : i_top,
        'barrier': barrier,
        'dE_end' : dE_img[-1],
        'barrier_back' : barrier - dE_img[-1]
    }

def report_band(metal, ads, prof):
    '''Print every image and the barriers; warn when a check fails.'''

    n = len(prof['dE'])
    names = {0: 'start', n - 1: 'end'}

    parprint(f'\nNEB of {ads} on {metal}(111): {n - 2} images between the two endpoints')
    parprint(f'{"image":>5}  {"dE (meV)":>9}')
    for i in range(n):
        label = names.get(i, '')
        if i == prof['i_top']:
            label = 'climbing image (saddle point)'
        parprint(f'{i:>5}  {prof["dE"][i] * 1000:>9.1f}  {label}')

    parprint(f'\nBarrier start -> end : {prof["barrier"]:.3f} eV  (image {prof["i_top"]})')
    parprint(f'Barrier end -> start : {prof["barrier_back"]:.3f} eV')
    parprint(f'E(end) - E(start)    : {prof["dE_end"]:.3f} eV')

    if prof['i_top'] in (0, n - 1):
        parprint('WARNING: the highest image is an endpoint, so the band has no barrier inside it; '
                 'check that both endpoints are real minima')
        
def write_summary(db, metal, ads, prof, images):
    """
    One 'summary' row: the climbing image's structure, the barriers as keys, the whole curve in data.
    Written only once; a re-run leaves it as it is.
    """    

    keys = {'metal': metal, 'ads': ads, 'step': 'summary', 'ecut': s.ECUT}
    if h.finished_row(db, **keys) is not None:
        parprint('Summary row already stored.')
        return

    climb = images[prof['i_top']]

    db.write(climb, **keys,
             points= len(prof['dE']),
             i_top = prof['i_top'],
             barrier = float(prof['barrier']),
             barrier_back = float(prof['barrier_back']),
             dE_end = float(prof['dE_end']),
             data = {'dE': prof['dE'].tolist()})
    
    parprint('Summary row written.')

def main():

    args = parse_args()
    p_end = end_point_index(args.metal, args.ads)

    if args.dry_run:
        start = scan_point_atoms(args.metal, args.ads, 0)
        end = scan_point_atoms(args.metal, args.ads, p_end)
        neb , images = make_band(start= start, end= end, n_images = s.NEB_IMAGES,
                                 metal= args.metal, ads= args.ads, gpaw_calc= False)

        parprint(f'[dry-run] {args.metal} {args.ads}: {s.NEB_IMAGES} images between '
                 f'scan point 0 and scan point {p_end}')
        parprint(f'{args.ads} moves {np.linalg.norm(end.positions[-1] - start.positions[-1]):.2f} A')
        parprint(f'{"image":>5}  {"h_ads (A)":>9}  {"d_min (A)":>9}')
        for i, im in enumerate(images):
            d = im.get_all_distances(mic=True)
            np.fill_diagonal(d, np.inf)
            h_ads = im.positions[-1, 2] - im.positions[:-1, 2].max()

            parprint(f'{i:>5}  {h_ads:>9.2f}  {d.min():>9.2f}')

        return neb, images

    neb_db = connect(h.result_db_path('neb', args.metal, args.ads))
    h.clear_empty_rows(neb_db)

    if h.finished_row(neb_db, metal=args.metal, ads=args.ads, step='summary', ecut=s.ECUT) is not None:
        parprint(f'NEB {args.metal} {args.ads} already finished, see the summary row.')
        return

    for which, point in [('start', 0), ('end', p_end)]:
        keys = {
            'metal': args.metal,
            'ads': args.ads, 
            'step': 'dif_neb', 
            'end': which, 
            'ecut': s.ECUT}
        h.run_checkpoint(neb_db, keys, 
                         lambda: relax_endpoint(
                             metal= args.metal,
                             ads= args.ads,
                             which= which,
                             point= point
                         ))

    start = h.finished_row(db = neb_db, metal = args.metal, ads = args.ads, step = 'dif_neb',
                           end = 'start', ecut = s.ECUT).toatoms()
    end = h.finished_row(db = neb_db, metal = args.metal, ads = args.ads, step = 'dif_neb',
                           end = 'end', ecut = s.ECUT).toatoms()

    neb,images = make_band(start= start, end= end, n_images = s.NEB_IMAGES,
                           metal= args.metal, ads= args.ads)
    run_neb(neb, metal= args.metal, ads = args.ads)
    prof = band_profile(images= images)
    report_band(metal= args.metal, ads= args.ads, prof= prof)
    write_summary(db=neb_db, metal= args.metal, ads = args.ads, prof= prof, images= images)

if __name__=='__main__':
    main()
