'''
In this python file we introduce a subsurface vacancy defect near the adsorption site and 
see how it changes the binding energy and barrier. 
'''

import argparse
from pathlib import Path
import sys

from ase.build import fcc111
from ase.db import connect
from ase.optimize import BFGS, FIRE
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('metal', choices= s.FCC_METALS)
    p.add_argument('--dry-run', action= 'store_true',
                   help= 'build and describe the structure, no GPAW')
    return p.parse_args()

def build_vacancy_slab(metal, size = s.VACANCY_SLAB_SIZE, vacancy = True):
    '''
    Subsurface vacancy formation energy in a clean fcc(111) slab (bare metal, no adsorbate).

    metal       - name of the metal
    size        - tuple with the size of the slab to be created
    vacancy     - boolean variable that determines if we need the vacancy in the slab or not

    Returns the atomic structure.
    '''
    atoms = fcc111(metal, size, a=h.lattice_constant(metal), vacuum=s.VACUUM)
    if metal in s.INITIAL_MAGMOMS:
        atoms.set_initial_magnetic_moments([s.INITIAL_MAGMOMS[metal]] * len(atoms))

    if vacancy:
        i_vac = [a.index for a in atoms if a.tag == 2][0]
        del atoms[i_vac]

    atoms = h.slab_constraints(atoms= atoms, bottom_fixed = True)

    return atoms

def relax_slab(db , metal, kind, fmax = s.FMAX):
    '''
    This relaxes metal slabs.

    db              - database to store the relaxed structures
    metal           - name of the metal atom
    fmax            - the force on which the relaxation converges
    kind            - ('clean', 'vacancy')
                        this denotes the type of slab we are relaxing.

    Returns the relaxed atomic structure.
    '''
    

