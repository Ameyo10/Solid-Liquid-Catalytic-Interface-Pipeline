'''
Calculate the Vibrational Models of CO molecule on the surface of the metal slabs.
'''

import argparse
from pathlib import Path
import sys

from ase.db import connect
from ase.constraints import FixAtoms
from ase.optimize import BFGS
from ase.parallel import parprint
from ase.vibrations import Vibrations

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402
from minima_hopping import describe #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('metal', choices = s.FCC_METALS)
    p.add_argument('--site', choices=s.VIB_SITES, required= True)
    p.add_argument('--dry-run', action= 'store_true',
                   help= 'build and describe the structure, no GPAW')

    return p.parse_args()

def vib_keys_loader(metal, site, step):
    return {'metal': metal, 'adsorbate': 'CO', 'site': site, 'step': step,
            'ecut': s.ECUT, 'kpts': str(s.SLAB_KPTS['size']),
            'vib_fmax': s.VIB_FMAX, 'delta': s.VIB_DELTA}

def load_minimum(metal, site):
    '''
    Reads the minimum from the minhop database.

    metal                   - Picks the database file and filters the rows
    site                    - Picks which minimum in that file

    Returns atoms, without any GPAW calculator, after freezing the metal atoms.
    '''

    path = h.result_db_path('minhop', metal)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run minima_hopping.py {metal}')
    row = h.finished_row(connect(path), metal = metal, step = 'minimum', site = site)
    if row is None:
        raise LookupError(f'no minimum row in {path}: minima_hopping.py {metal} not finished')
    
    atoms =  row.toatoms()
    atoms.set_constraint(FixAtoms(mask=atoms.get_tags() != 0))

    return atoms

def tighten(db, atoms, metal, site):
    '''
    This function relaxes C and O until the forces are below s.VIB_FMAX. 
    Vibrations assume you start at the exact bottom of the valley. 
    
    db                      - where run_checkpoint looks for a finished relaxation and 
    saves a new one
    atoms                   - the structure to relax
    metal                   - name of the metal on whose slab the CO is vibrated
    site                    - name the site on which CO rests on the metal slab

    Returns tuple (atoms, data) straight from run_checkpoint
    '''

    def compute():
        atoms.calc = h.gpaw_calculator(f'vib_tighten_{metal}_{site}',
                                       symmetry={'point_group': False})
        s.TRAJ_DIR.mkdir(parents=True, exist_ok=True)
        opt = BFGS(atoms, trajectory=str(s.TRAJ_DIR / f'vib_tighten_{metal}_CO_{site}.traj'))
        if not opt.run(fmax=s.VIB_FMAX, steps=s.OPT_STEPS):
            raise RuntimeError(f'''CO on {metal} at {site}: 
            not relaxed after {s.OPT_STEPS} steps''')
        return atoms, {}

    return h.run_checkpoint(db, vib_keys_loader(metal, site, 'tighten'), compute)

def run_vibrations(atoms, metal, site):
    '''
    This function moves C and O by ±0.01 Å along x, y and z, collects the forces, 
    and turns them into frequencies.

    atoms               - The valley bottom that every push starts from
    metal               - name of the metal on whose slab the CO is vibrated
    site                - name of the site where the CO rests above the metal slab

    Returns 6 complex frequencies in cm⁻¹, and the zero-point energy in eV.
    '''

    i_c = int(atoms.symbols.search('C')[0])
    i_o = int(atoms.symbols.search('O')[0])

    moving = atoms.copy()
    moving.calc = h.gpaw_calculator(f'vib_{metal}_CO_{site}',
                                    symmetry={'point_group': False})

    folder = s.TRAJ_DIR / f'vib_{metal}_CO_{site}'
    folder.mkdir(parents=True, exist_ok=True)

    vib = Vibrations(moving, indices=sorted([i_c, i_o]), name=str(folder / 'vib'),
                     delta=s.VIB_DELTA, nfree=s.VIB_NFREE)
    vib.clean(empty_files=True)
    vib.run()

    frequencies = vib.get_frequencies(method=s.VIB_METHOD)
    return frequencies, float(vib.get_zero_point_energy())

def signed(frequencies):
    return [float(-abs(f.imag)) if abs(f.imag) > abs(f.real) else float(f.real)
            for f in frequencies]

def report_vibrations(metal, site, frequencies, zpe):
    '''
    This function prints the 6 modes, 
    points out the C - O stretch (the highest one), and warns about imaginary modes. 
    It only prints.

    metal               - name of the metal on whose slab the CO is vibrated
    site                - name of the site where the CO rests above the metal slab
    frequencies         - list of frequencies on which the CO molecule vibrates over the metal slab
    zpe                 - zero point energy of the vibrations

    '''

    values = signed(frequencies)
    parprint(f'\nCO on {metal}(111), {site} site')
    for i, f in enumerate(values, start=1):
        parprint(f'{i:4d}  {f:10.1f} cm^-1')
    parprint(f'C-O stretch       : {max(values):.1f} cm^-1')
    parprint(f'Zero-point energy : {zpe:.3f} eV')
    if min(values) < 0:
        parprint('WARNING: imaginary mode, this may not be a true minimum.')        

def write_summary(db, atoms, metal, site, frequencies, zpe):
    '''
    This function saves the final result as one row with step='summary'.

    db                  - The database to write to
    atoms               - The structure stored in the row
    metal               - name of the metal on whose slab the CO is vibrated
    site                - name of the site where the CO rests above the metal slab
    frequencies         - list of frequencies on which the CO molecule vibrates over the metal slab
    zpe                 - zero point energy of the vibrations

    '''

    values = signed(frequencies)
    db.write(atoms, zpe=zpe, co_stretch=max(values),
             n_imaginary=sum(f < 0 for f in values),
             data={'frequencies': values}, **vib_keys_loader(metal, site, 'summary'))    

def main():
    args = parse_args()

    atoms = load_minimum(metal= args.metal,
                         site= args.site)

    if args.dry_run:
        parprint (f'The atomic structure is: \n{atoms}')
        parprint(f'\nThe energy of the structure is: {atoms.get_potential_energy()}')

        return atoms

    vib_db = connect(h.result_db_path('vibrations', args.metal , 'CO', args.site))

    h.clear_empty_rows(vib_db)
    if h.finished_row(vib_db, **vib_keys_loader(args.metal, args.site, 'summary')) is not None:
        parprint(f'{args.metal} {args.site}: already finished, skipping.')
        return
    
    relaxed_atoms , _ = tighten(vib_db, atoms, metal= args.metal, 
                                             site= args.site)

    final_site = describe(relaxed_atoms)['site']
    if final_site != args.site:
        parprint(f'WARNING: CO moved from {args.site} to {final_site}; '
                 'no vibrations calculated.')
        return

    frequencies, zpe = run_vibrations(atoms=relaxed_atoms, 
                                      metal=args.metal,
                                      site=args.site)

    report_vibrations(metal= args.metal,
                      site = args.site,
                      frequencies= frequencies,
                      zpe= zpe)

    write_summary(
        db = vib_db,
        atoms= relaxed_atoms,
        metal= args.metal,
        site = args.site,
        frequencies= frequencies,
        zpe = zpe
    )

if __name__=='__main__':
    main()
