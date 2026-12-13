'''
This python file is responsible for the diffusion calculation of adsorbates on the metal slab.
'''

import argparse
import numpy as np
from pathlib import Path
import sys

from ase.db import connect
from ase.optimize import BFGS
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description= __doc__.splitlines()[0])
    p.add_argument('metal', choices= s.FCC_METALS)
    p.add_argument('ads', choices= s.ADSORBATES)
    p.add_argument('--points', type = int, default= s.SCAN_POINTS)
    p.add_argument('--dry-run', action= 'store_true',
                   help= 'build and describe the structure, no GPAW')
    args = p.parse_args()
    if args.points <3 or args.points % 2 == 0:
        p.error('--points must be at least 3')
    return args


def start_structure(metal, ads):
    '''
    This function gives back the relaxed fcc structure, ready for scanning
    '''

    path = h.result_db_path('ads', metal, ads, 'fcc')
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run adsorption.py {metal} {ads} --site fcc')
    row = h.finished_row(connect(path), metal=metal, ads = ads, site = 'fcc', ecut = s.ECUT)
    if row is None:
        raise LookupError(f'''no row with the specified combination in {path}:
            adsorption.py {metal} {ads} --site fcc not finished''')
    
    else:
        atoms = row.toatoms()
        cons_atoms = h.diffusion_constraints(atoms)
        return cons_atoms

def scan_xs(start, n = s.SCAN_POINTS):
    '''
    This function gives the list of x positions for diffusion.
    '''
    x0 = start.positions[-1,0]
    d = start.cell[0,0] / s.SLAB_SIZE[0]
    x = list(np.linspace(x0, x0+d, n))

    return x0, d, x

def scan_point(prev, metal, ads, i, x):
    '''
    This function moves the adsorbate, relaxes the structure.
    '''

    atoms = prev.copy()
    atoms[-1].x = x
    atoms.calc = h.gpaw_calculator(f'{metal}_{ads}_dif_scan_{i}', 
                                   symmetry={'point_group': False})
    s.TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    BFGS(atoms, trajectory= str(s.TRAJ_DIR / f'dos_scan_{metal}_{ads}_{i:02d}.traj')).run(fmax=s.FMAX, steps= s.OPT_STEPS)
    return (atoms, {'x': x})

# -------------------------------------------------------------------------------------------------------------
# Function to analyse the energy profile of the scan
# -------------------------------------------------------------------------------------------------------------

def profile(xs, energies):
    """
    Energy profile of the scan, measured from the first point (the fcc site).

    xs       - x position of the adsorbate at each point (Angstrom)
    energies - energy of each relaxed point (eV), same order

    Returns a dictionary:
      'dx'           - distance moved from the start, per point (Angstrom)
      'dE'           - energy relative to the start, per point (eV)
      'i_barrier'    - index of the highest point between fcc and hcp
      'barrier'      - fcc -> hcp barrier (eV)
      'dE_hcp'       - energy of the middle point (the hcp site) = E(hcp) - E(fcc) (eV)
      'barrier_back' - hcp -> fcc barrier = barrier - dE_hcp (eV)
      'closure'      - energy of the last point; both ends are fcc sites, so ~0
    """
    dx = np.array(xs) - xs[0]
    dE = np.array(energies) - energies[0]
    mid = len(dE) // 2                          # odd number of points: mid is the hcp site
    i_barrier = int(dE[:mid + 1].argmax())      # highest point on the way fcc -> hcp
    return {
        'dx': dx,
        'dE': dE,
        'i_barrier': i_barrier,
        'barrier': dE[i_barrier],
        'dE_hcp': dE[mid],
        'barrier_back': dE[i_barrier] - dE[mid],
        'closure': dE[-1],
    }

# -------------------------------------------------------------------------------------------------------------
# Function to print the scan as a table, with the numbers that matter
# -------------------------------------------------------------------------------------------------------------

def report_profile(metal, ads, prof):
    """Print every point and the barriers; warn when a check fails."""
    n = len(prof['dE'])
    mid = n // 2
    names = {0: 'fcc', mid: 'hcp', n - 1: 'fcc'}

    parprint(f'\nDiffusion scan of {ads} on {metal}(111):  fcc -> bridge -> hcp -> bridge -> fcc')
    parprint(f'{"point":>5}  {"x - x0 (A)":>10}  {"dE (meV)":>9}')
    for i in range(n):
        label = names.get(i, '')
        if i == prof['i_barrier']:
            label = 'highest point fcc -> hcp'
        parprint(f'{i:>5}  {prof["dx"][i]:>10.3f}  {prof["dE"][i] * 1000:>9.1f}  {label}')

    parprint(f'\nBarrier fcc -> hcp : {prof["barrier"]:.3f} eV'
             f'  (at x - x0 = {prof["dx"][prof["i_barrier"]]:.2f} A)')
    parprint(f'Barrier hcp -> fcc : {prof["barrier_back"]:.3f} eV')
    parprint(f'E(hcp) - E(fcc)    : {prof["dE_hcp"]:.3f} eV')
    parprint(f'Last - first point : {prof["closure"] * 1000:.1f} meV  (both are fcc sites: should be ~0)')

    if abs(prof['closure']) > 0.010:
        parprint('WARNING: first and last points differ by more than 10 meV; '
                 'check the y positions along the scan')
    if prof['barrier_back'] < 0.005:
        parprint('WARNING: no dip at hcp; the hcp site may not be a minimum')

# -------------------------------------------------------------------------------------------------------------
# Function to store the result once, as a summary row (like bulk_eos.py)
# -------------------------------------------------------------------------------------------------------------

def write_summary(db, metal, ads, prof):
    """
    One 'summary' row: the highest point's structure (a first guess for the
    NEB transition state), the barriers as keys, the whole curve in data.
    Written only once; a re-run leaves it as it is.
    """
    keys = {'metal': metal, 'ads': ads, 'step': 'summary', 'ecut': s.ECUT}
    if h.finished_row(db, **keys) is not None:
        parprint('Summary row already stored.')
        return

    top = h.finished_row(db, metal=metal, ads=ads, step='dif_scan',
                         point=prof['i_barrier'], ecut=s.ECUT).toatoms()
    db.write(top, **keys,
             points=len(prof['dE']),
             barrier=float(prof['barrier']),
             barrier_back=float(prof['barrier_back']),
             dE_hcp=float(prof['dE_hcp']),
             x_barrier=float(prof['dx'][prof['i_barrier']]),
             data={'dx': prof['dx'].tolist(), 'dE': prof['dE'].tolist()})
    parprint('Summary row written.')

def main():

    args = parse_args()

    if args.dry_run:
        atoms = start_structure(args.metal, args.ads)
        x0 , d , x = scan_xs(atoms, args.points)

        parprint(f'''[dry-run] metal: {args.metal}, adsorbate: {args.ads}, 
            number of points: {args.points}, first x : {x0}, d: {d}, last x: {x[-1]}, 
            step size: {x[1] - x[0]}''')
            
        return atoms

    else:

        dif_scan_db = connect(h.result_db_path('diffusion_scan', args.metal, args.ads))
        h.clear_empty_rows(dif_scan_db)
        
        prev = start_structure(args.metal, args.ads)
        x0 , d, xs = scan_xs(prev, args.points)
        energies = []
        for i, x in enumerate(xs):
            keys = {'metal': args.metal, 'ads': args.ads, 'step': 'dif_scan', 'point': i, 
                        'ecut': s.ECUT}
            prev, _ =  h.run_checkpoint(dif_scan_db,keys,
                                         lambda: scan_point(prev, metal=args.metal, ads = args.ads,
                                                            i = i, x = x))
            energies.append(prev.get_potential_energy())
                
        prof = profile(xs, energies)
        report_profile(args.metal, args.ads, prof)
        write_summary(dif_scan_db, args.metal, args.ads, prof)


if __name__=='__main__':
    main()
