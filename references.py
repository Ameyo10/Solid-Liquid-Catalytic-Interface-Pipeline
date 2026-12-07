"""
This file creates the reference databases for computing adsorption energies and 
other properties.
"""

import argparse
from pathlib import Path
import sys

from ase import Atoms
from ase.db import connect
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='kind', required=True)   # replaces 'kind'

    slab = sub.add_parser('slab', help='clean-slab reference')
    slab.add_argument('name', choices=s.FCC_METALS, metavar= 'metal')

    atom = sub.add_parser('atom', help='isolated-atom reference')
    atom.add_argument('name', choices=s.ADSORBATES, metavar= 'ads')

    for sp in (slab, atom):          # --dry-run on both
        sp.add_argument('--dry-run', action='store_true',
                        help='build and describe the structure, no GPAW')
    return p.parse_args()

def slab_reference(metal):
    slab_db = connect(h.result_db_path('refs', 'slab', metal))
    h.clear_empty_rows(slab_db)

    slab_keys = {'ref': 'slab', 'metal': metal, 'a': h.lattice_constant(metal)}

    h.run_checkpoint(slab_db, slab_keys, lambda: (h.clean_surface(metal), {}))

def atom_reference(symbol):
    atom_db = connect(h.result_db_path('refs', 'atom', symbol))
    h.clear_empty_rows(atom_db)

    atom_keys = {'ref': 'atom', 'symbol': symbol}

    h.run_checkpoint(atom_db, atom_keys, lambda: (h.isolated_atom(symbol), {})) 

def describe(kind, name):
    if kind == 'slab':
        atoms = h.build_slab(name)
        return atoms
    
    elif kind == 'atom':
        atoms = Atoms(name, cell=[s.ATOM_BOX] * 3, pbc=True)
        atoms.center()
        return atoms

def main():
    args = parse_args()

    if args.dry_run:
        atoms_dr = describe(args.kind, args.name)
        parprint(f'[dry-run] {args.name}: {len(atoms_dr)} atoms' ,
                 f'kind = {args.kind}',
                 f'magmom = {atoms_dr.get_initial_magnetic_moments()}')
        return atoms_dr

    if args.kind == 'slab':
        slab_reference(args.name)
        parprint(f'Metal: {args.name}, a= {h.lattice_constant(args.name)}')

    elif args.kind == 'atom':
        atom_reference(args.name)
        parprint(f'Atom: {args.name}')

if __name__ == '__main__':
    main()
