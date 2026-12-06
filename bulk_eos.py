"""
This Python File builds bulk FCC metals (Al, Ni, Cu, Pd, Ag, Pt, Au);
Relax them with GPAW;
Fit an Equation of State to get the DFT Lattice Constant and Bulk Modulus.
"""

import argparse
import numpy as np
from pathlib import Path
import sys

from ase.build import bulk
from ase.db import connect
from ase.eos import EquationOfState
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from ase.parallel import parprint
from ase.units import kJ

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('metal', choices= s.FCC_METALS)
    p.add_argument('--dry-run', action='store_true',
                   help= 'build and describe the structure, no GPAW')
    
    return p.parse_args()

# -------------------------------------------------------------------------------------------------------------
# Function to perform bulk relaxation
# -------------------------------------------------------------------------------------------

def relax_bulk(bulk_structure, fmax = s.FMAX):
    """
    Relaxing a bulk structure using the BFGS algorithm.
    bulk_structure - bulk structure to be optimised
    fmax - value of force to converge the optimisation
    """
    bulk_structure.calc = h.gpaw_calculator(f'{bulk_structure.symbols[0]}_relax',
                                             kpts= s.BULK_KPTS)
    bulk_filter = FrechetCellFilter(bulk_structure)
    opt = BFGS(atoms = bulk_filter)
    opt.run(fmax= fmax)

    return bulk_structure

# -------------------------------------------------------------------------------------------------------------
# Function to fit EOS for given atoms
# -------------------------------------------------------------------------------------------

def eos_point(start, metal, i, factor):
    """One EOS point: scale the relaxed cell by factor, compute its energy."""
    atoms = start.copy()
    atoms.set_cell(start.get_cell() * factor, scale_atoms=True)
    atoms.calc = h.gpaw_calculator(f'{metal}_eos_{i}', kpts=s.BULK_KPTS)
    atoms.get_potential_energy()
    return atoms, {'factor': factor}

def fit_eos(db, relaxed, metal):
    """ Generate the Equation Of State (EOS) for the given atoms"""

    factors = np.linspace((1 - s.EOS_STRAIN),(1 + s.EOS_STRAIN),s.EOS_POINTS)
    volumes = []
    energies = []

    for i, factor in enumerate(factors):
        keys = {'metal': metal, 'step': 'eos', 'point': i}
        atoms, _ = h.run_checkpoint(db, keys,
                                       lambda: eos_point(relaxed, metal, i, factor))
        volumes.append(atoms.get_volume())
        energies.append(atoms.get_potential_energy())

    eos = EquationOfState(volumes, energies)
    v0, e0, B = eos.fit()

    return v0, e0, B

# -------------------------------------------------------------------------------------------------------------
# Function to calculate the lattice constant from the values got after EOS calculation
# -------------------------------------------------------------------------------------------

def find_lattice_constant_eos(v0):
    """
    Calculates the lattice constant from the equilibrium volume from the EOS.
    """
    a = (4 * v0) ** (1/3)
    return a

# -------------------------------------------------------------------------------------------------------------
# Function to calculate the lattice constant from the optimised structure using Stress Tensor
# -------------------------------------------------------------------------------------------

def find_lattice_constant_stress_tensor(atoms):
    """
    Calculate the lattice constant from the optimised structure using the stress tensor
    """
    cell = atoms.get_cell()
    a = 2 * cell[0,1]

    return a

def build_bulk(metal):
    """Clean bulk metal, with initial magnetic moments where needed."""
    atoms = bulk(metal, 'fcc')
    if metal in s.INITIAL_MAGMOMS:
        atoms.set_initial_magnetic_moments([s.INITIAL_MAGMOMS[metal]] * len(atoms))
    return atoms

def main():
    args = parse_args()

    if args.dry_run:
        bulk_metals = build_bulk(args.metal)
        parprint(f'[dry-run] {args.metal}: {len(bulk_metals)} atoms' ,
                 f'kpts = {s.BULK_KPTS}')
        return

    db = connect(h.result_db_path('bulk', args.metal))
    h.clear_empty_rows(db)

    relaxed, _ = h.run_checkpoint(db, {'metal': args.metal, 'step': 'relax'}, 
                                  lambda: (relax_bulk(build_bulk(args.metal)), {}))
    v0, e0, B  = fit_eos(db, relaxed, args.metal)
    B_GPa = B / kJ *1.0e24
    alat_eos = find_lattice_constant_eos(v0)
    alat_st = find_lattice_constant_stress_tensor(relaxed)

    summary = h.finished_row(db, metal=args.metal, step='summary')

    if summary is None:
        db.write(relaxed, metal=args.metal, step='summary', a_eos=alat_eos, a_st = alat_st,
             v0 = v0, e0 = e0, B_GPa = B_GPa)
        parprint(f'''{args.metal}: V0 = {v0:.3f}, E = {e0:.3f} eV/atom, B_GPa = {B_GPa:.3f},       
        a_eos = {alat_eos:.3f}, a_st = {alat_st:.3f},
        difference in a = a_eos - a_st = {(alat_eos - alat_st):.3f}''')

    else:
        parprint(f'''{args.metal}: V0 = {summary.v0:.3f}, E = {summary.e0:.3f} eV/atom, B_GPa = {summary.B_GPa:.3f},
        a_eos = {summary.a_eos:.3f}, a_st = {summary.a_st:.3f},
        difference in a = a_eos - a_st = {(summary.a_eos - summary.a_st):.3f}''')

if __name__== '__main__':
    main()