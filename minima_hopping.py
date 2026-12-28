'''
Searching for the Global Optimum Geometric Configuration using the minima hopping algorithm,
along with the Hookean class of Constraints to preserve the molecular identity of an adsorbate.

We look for the optimum binding configuration of a CO on a fixed metal(111) surface.
'''

import argparse
import numpy as np
import os
from pathlib import Path
import sys

from ase.build import molecule, add_adsorbate
from ase.constraints import FixAtoms, Hookean
from ase.db import connect
from ase.io import read
from ase.optimize.minimahopping import MHPlot, MinimaHopping
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('metal', choices = s.FCC_METALS)
    p.add_argument('--dry-run', action= 'store_true',
                   help= 'build and describe the structure, no GPAW')

    return p.parse_args()

def build_co_slab(metal):
    '''
    This function builds the metal slab and adds CO molecule above it.

    metal               - name of the metal

    Returns metal slab with CO molecule above it, format Atoms.
    '''

    atoms = h.build_slab(metal)
    add_adsorbate(atoms, molecule('CO'), height=1.8, position='ontop', mol_index=1)
    return atoms

def add_constraints(atoms):
    '''
    This function adds constraints to the structure made, freezing the metal atoms and 
    adding the bond spring and plane spring.

    atoms                   - atomic structure

    Returns Atoms with constraints added.
    '''

    fix = FixAtoms(mask=atoms.get_tags() != 0)

    i_c = int(atoms.symbols.search('C')[0])
    i_o = int(atoms.symbols.search('O')[0])

    ceiling = atoms.positions[atoms.get_tags() != 0, 2].max() + s.BOND_MAX_HEIGHT
    bond_constraint = Hookean(
        a1 = int(i_c),
        a2 = int(i_o),
        k = s.K_BOND,
        rt = s.BOND_LIMIT
    )
    z_plane_constraint = Hookean(
        a1= int(i_c),
        a2= (0.0, 0.0, 1.0, -ceiling),
        k = s.K_PLANE
    )

    atoms.set_constraint([fix, bond_constraint, z_plane_constraint])

    return atoms

def run_search(atoms, metal):
    folder = s.TRAJ_DIR / f'minhop_{metal}'
    folder.mkdir(parents=True, exist_ok=True)

    atoms.calc = h.gpaw_calculator(f'minhop_{metal}',
                                   symmetry={'point_group': False})
    old = Path.cwd()
    os.chdir(folder)
    try:
        mh = MinimaHopping(
            atoms,
            T0=s.MIN_HOP_T0,
            Ediff0=s.MIN_HOP_E_DIFF0,
            mdmin=s.MIN_HOP_MIN,
            fmax=s.MIN_HOP_FMAX,
            logfile='hop.log',
            minima_traj='minima.traj',
            rng=np.random.default_rng(s.SEED))
        mh(totalsteps=s.MIN_HOP_TOTAL_STEPS)
    finally:
        os.chdir(old)
    return folder / 'minima.traj'

def find_site(atoms, i_c):
    '''
    Names the adsorption site of C from its nearest top-layer atoms.

    atoms               - atomic structure
    i_c                 - index of the C atom

    Returns 'top', 'bridge', 'hcp' or 'fcc'.
    '''

    tags = atoms.get_tags()
    top = np.where(tags == 1)[0]
    d = atoms.get_distances(i_c, top, mic=True)
    n = (d < 1.2 * d.min()).sum()
    if n == 1:
        return 'top'
    if n == 2:
        return 'bridge'

    second = np.where(tags == 2)[0]
    v = atoms.get_distances(i_c, second, mic=True, vector=True)
    sideways = np.linalg.norm(v[:, :2], axis=1)
    return 'hcp' if sideways.min() < 0.5 else 'fcc'

def describe(atoms):
    '''
    Measures one structure.

    Returns a dictionary: C height and O height above the metal, C-O length (Angstrom), site.
    '''

    i_c = int(atoms.symbols.search('C')[0])
    i_o = int(atoms.symbols.search('O')[0])
    top_z = atoms.positions[atoms.get_tags() != 0, 2].max()

    return {
        'height': float(atoms.positions[i_c, 2] - top_z),
        'o_height': float(atoms.positions[i_o, 2] - top_z),
        'bond': float(atoms.get_distance(i_c, i_o)),
        'site': find_site(atoms, i_c)
    }

def analyse_minima(path):
    '''
    This function finds the energy, C height, C-O length and adsorption site of every minimum.

    path                - path at which the minima hopping trajectory is saved

    Returns a list of dictionaries, lowest energy first.
    '''

    minima = []
    for atoms in read(path, index=':'):
        minimum = describe(atoms)
        minimum['atoms'] = atoms
        minimum['energy'] = float(atoms.get_potential_energy())
        minima.append(minimum)

    return sorted(minima, key=lambda m: m['energy'])

def report_minima(metal, minima):
    '''
    This function prints the ranked minima and flags anything suspicious.
    '''

    e_min = minima[0]['energy']

    parprint(f'\nCO on {metal}(111): {len(minima)} minima found')
    parprint('rank  dE (eV)  site    C height (A)  C-O (A)')
    for rank, m in enumerate(minima, start=1):
        parprint(f'{rank:4d}  {m["energy"] - e_min:7.3f}  {m["site"]:6s}  '
                 f'{m["height"]:12.3f}  {m["bond"]:7.3f}')

    for rank, m in enumerate(minima, start=1):
        if m['bond'] > s.BOND_LIMIT - 0.02:
            parprint(f'WARNING: minimum {rank}: C-O is at the spring limit, energy not reliable.')
        if m['height'] > s.BOND_MAX_HEIGHT - 0.2:
            parprint(f'WARNING: minimum {rank}: C is near the ceiling, CO may have desorbed.')
        if m['o_height'] < m['height']:
            parprint(f'WARNING: minimum {rank}: O is below C, the molecule is upside down.')

def search_keys(metal):
    '''
    Returns the keys that identify one search in the database.
    '''

    return {
        'metal': metal,
        'adsorbate': 'CO',
        'T0': s.MIN_HOP_T0,
        'hop_steps': s.MIN_HOP_TOTAL_STEPS,
        'ecut': s.ECUT,
        'size': str(s.SLAB_SIZE)
    }

def write_minima(db, metal, minima):
    '''
    One row per minimum, then one 'summary' row holding the best structure.
    The summary is written last, so if it exists, everything before it was saved.
    '''

    keys = search_keys(metal)

    # rows left by a run that died before its summary
    old = [row.id for row in db.select(step='minimum', **keys)]
    if old:
        db.delete(old)

    for rank, m in enumerate(minima, start=1):
        db.write(m['atoms'], step='minimum', rank=rank, site=m['site'],
                 height=m['height'], bond=m['bond'], **keys)

    best = minima[0]
    db.write(best['atoms'], step='summary', n_minima=len(minima), site=best['site'],
             height=best['height'], bond=best['bond'], **keys)
    parprint('Minima and summary row written.')

def main():
    args = parse_args()

    atoms = add_constraints(build_co_slab(args.metal))

    if args.dry_run:
        start = describe(atoms)
        parprint(atoms)
        parprint(f'Site                : {start["site"]}')
        parprint(f'C above the metal   : {start["height"]:.3f} A (ceiling {s.BOND_MAX_HEIGHT} A)')
        parprint(f'O above the metal   : {start["o_height"]:.3f} A')
        parprint(f'C-O length          : {start["bond"]:.3f} A (limit {s.BOND_LIMIT} A)')
        return

    db = connect(h.result_db_path('minhop', args.metal))
    h.clear_empty_rows(db)

    if h.finished_row(db, step='summary', **search_keys(args.metal)) is not None:
        parprint(f'{args.metal}: search already finished, skipping.')
        return

    path = run_search(atoms, args.metal)
    minima = analyse_minima(path)
    report_minima(args.metal, minima)
    write_minima(db, args.metal, minima)

if __name__ == '__main__':
    main()
