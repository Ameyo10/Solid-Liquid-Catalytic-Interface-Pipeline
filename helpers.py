"""
This file contains the Helper Functions that are to be used throughout the project.
This file imports the values from the settings.py file and functions are made on those.
This file contains functions to:
- create database path for any operation on the metal-> result_db_path(kind, *labels)
- create gpaw calculators for the calculation-> gpaw_calculator(label, kpts, **kwargs)
- find lattice constants of the metal structures-> lattice_constant(metal)
- build slab of metals-> build_slab(metal)
- build slab with adsorbate on the metal surface-> build_adsorbate_slab(metal,ads)
- put constraints on the atoms before diffusion-> diffusion_constraints(atoms)
- find forces on the clean-slab energy reference for metals-> clean_surface(metal)
- find the potential energy of an isolated atom-> isolated_atom(symbol)
- optimise the adsorbate above the surface of the metal-> optimise_adsorbate(metal, ads, fmax)
- delete rows in database left by reserve() when a run was killed before write()-> clear_empty_rows(db)
- find finished rows matching the key-> finished_row(db, **key)
- run operations and save them to the database-> run_checkpoint(db, keys, compute)
"""

import sys
from pathlib import Path

from ase import Atoms
from ase.build import add_adsorbate, fcc111
from ase.constraints import FixAtoms,FixedPlane
from ase.db import connect
from ase.optimize import BFGS
from ase.parallel import parprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402


# -------------------------------------------------------------------------------------------------------------
# Function to create database path for any operation on the metal
# -------------------------------------------------------------------------------------------------------------

def result_db_path(kind, *labels):
    """
    kind-> kind of operation performed on the metal
    'bulk' - operations on bulk metal structures
    'refs' - reference databases for other operations
    'ads' - adsorption of adsorbate on the adsorbent
    'diffusion' - diffusion of adsorbate on adsorbent
    'neb' - neb calculation of adsorbate on adsorbent
    'vacancy' - subsurface vacancy calculation on slabs
    'vibrations' - vibration calculations on the structures

    labels-> passed straight to the file name, (tuple)

    """
    labels_list = [str(item) for item in [kind, *labels]]
    folder = s.RESULTS_DIR / labels_list[0]
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f'{"_".join(labels_list)}.db'



# -------------------------------------------------------------------------------------------------------------
# Function to create gpaw calculator for the calculation
# -------------------------------------------------------------------------------------------------------------

def gpaw_calculator(label, kpts = s.SLAB_KPTS, **kwargs):
    """
    label-> log file name: logs/gpaw_<label>.txt
    kwargs-> passed straight to GPAW (e.g. hund=True, symmetry = 'off')

    gpaw is imported here to make the import stay light.
    """

    from gpaw import GPAW, PW

    s.LOG_DIR.mkdir(parents=True, exist_ok=True)
    return GPAW(
        mode=PW(s.ECUT), xc= s.XC, kpts= kpts,
        occupations={'name': 'fermi-dirac', 'width': s.SMEARING},
        txt=str(s.LOG_DIR / f'gpaw_{label}.txt'), **kwargs        
        )

# -------------------------------------------------------------------------------------------------------------
# Function to find lattice constants of the metal structures
# -------------------------------------------------------------------------------------------------------------

def lattice_constant(metal):
    """Finding the lattice constant"""

    path = result_db_path('bulk', metal)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run bulk_eos.py {metal}')
    row = finished_row(connect(path), metal = metal, step = 'summary')
    if row is None:
        raise LookupError(f'no summary row in {path}: bulk_eos.py {metal} not finished')
    return row.a_eos

# -------------------------------------------------------------------------------------------------------------
# Function to build slab of metals
# -------------------------------------------------------------------------------------------------------------

def build_slab(metal):
    """Clean fcc(111) slab, with initial magnetic moments where needed."""
    atoms = fcc111(metal, s.SLAB_SIZE, a=lattice_constant(metal), vacuum=s.VACUUM)
    if metal in s.INITIAL_MAGMOMS:
        atoms.set_initial_magnetic_moments([s.INITIAL_MAGMOMS[metal]] * len(atoms))
    return atoms

# -------------------------------------------------------------------------------------------------------------
# Function to build slab with adsorbate on the metal surface
# -------------------------------------------------------------------------------------------------------------

def build_adsorbate_slab(metal, ads, site):
    """Slab + adsorbate on the specified site; all metal atoms frozen."""
    atoms = build_slab(metal)
    add_adsorbate(atoms, ads, height = s.ADS_HEIGHT, position = site)
    atoms.constraints = [FixAtoms(indices=range(len(atoms) - 1))]
    return atoms

# -------------------------------------------------------------------------------------------------------------
# Function to put constraints on the atoms before diffusion
# -------------------------------------------------------------------------------------------------------------

def diffusion_constraints(atoms):
    """Bottom layer fixed; adsorbate (last atom) may only move in the y-z
    plane, so its x coordinate is the scan coordinate."""
    atoms.set_constraint([FixAtoms(mask=[a.tag > 1 for a in atoms]),
                          FixedPlane(-1, (1, 0, 0))])
    return atoms

# -------------------------------------------------------------------------------------------------------------
# Function to put constraints on the slab before diffusion, keeping the adsorbate and top layer fixed
# -------------------------------------------------------------------------------------------------------------

def slab_constraints(atoms, bottom_fixed = False):
    """Bottom layer fixed only; adsorbate and top layer free (endpoints and NEB)."""
    atoms.set_constraint(FixAtoms(mask=[a.tag > 1 for a in atoms]))
    if bottom_fixed:
        atoms.set_constraint(FixAtoms(mask= atoms.get_tags() == atoms.get_tags().max()))
    return atoms

# -------------------------------------------------------------------------------------------------------------
# Function to compute the clean-slab energy reference of metal
# -------------------------------------------------------------------------------------------------------------

def clean_surface(metal):
    atoms = build_slab(metal)
    atoms.calc = gpaw_calculator(f'{metal}_clean')
    atoms.get_forces()
    return atoms

# -------------------------------------------------------------------------------------------------------------
# Function to find the potential energy of an isolated atom
# -------------------------------------------------------------------------------------------------------------

def isolated_atom(symbol):
    """Open-shell atom in a box: Gamma point only, Hund's rule spin state."""
    atoms = Atoms(symbol, cell=[s.ATOM_BOX] * 3, pbc=True)
    atoms.center()
    atoms.calc = gpaw_calculator(f'{symbol}_atom', kpts=(1, 1, 1), hund=True)
    atoms.get_potential_energy()
    return atoms

# -------------------------------------------------------------------------------------------------------------
# Function to optimise the adsorbate above the surface of the metal
# -------------------------------------------------------------------------------------------------------------

def optimise_adsorbate(metal, ads, site, fmax=s.FMAX):
    atoms = build_adsorbate_slab(metal, ads, site)
    atoms.calc = gpaw_calculator(f'{metal}_{ads}_{site}_ads')
    s.TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    BFGS(atoms, 
         trajectory=str(s.TRAJ_DIR / f'ads_{metal}_{ads}_{site}.traj')).run(
             fmax=fmax, steps= s.OPT_STEPS)
    return atoms

# -------------------------------------------------------------------------------------------------------------
# Function to delete rows in database left by reserve() when a run was killed before write()
# -------------------------------------------------------------------------------------------------------------

def clear_empty_rows(db):
    """Delete rows left by reserve() when a run was killed before write().
    Only safe while no other process is writing to this database."""
    ids = [row.id for row in db.select() if row.natoms == 0]
    if ids:
        db.delete(ids)
    return ids

# -------------------------------------------------------------------------------------------------------------
# Function to find finished rows matching the key
# -------------------------------------------------------------------------------------------------------------

def finished_row(db, **key):
    """The finished row matching key, or None."""
    for row in db.select(**key):
        if row.natoms > 0:
            return row
    return None

# -------------------------------------------------------------------------------------------------------------
# Function to run operations and save them to the database
# -------------------------------------------------------------------------------------------------------------

def run_checkpoint(db, keys, compute):
    """
    db - connection from connect(...)
    keys - keys used to find a row in the database,
    dictionary of structure {'surf': metal, 'ads': ads, 'image': i}
    compute - function to compute and takes no arguments
    compute must return atoms with the calculator attached
    returns (atoms , data)
    dict ({} when resumed)
    """

    done = finished_row(db, **keys)
    if done is not None:
        parprint(f'{keys}: already done, skipping')
        return done.toatoms(), done.data

    myid = db.reserve(**keys)
    if myid is not None:    
        try:
            atoms, data = compute()
            db.write(atoms, id = myid, data = data, **keys)

        except BaseException:
            del db[myid]
            raise

        energy = db.get(id = myid).get('energy')
        parprint(f'{keys}: finished, row {myid}, E = {energy} eV')
        return atoms, data


    else:
        raise RuntimeError(f'row {keys} is already reserved')

# -------------------------------------------------------------------------------------------------------------
# Function to find and read the energy of one metal atom sitting inside a perfect bulk crystal
# -------------------------------------------------------------------------------------------------------------

def bulk_reference(metal):
    path = result_db_path('bulk', metal)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run bulk_eos.py {metal}')
    row = finished_row(connect(path), metal=metal, step='summary')
    if row is None:
        raise LookupError(f'no summary row in {path}: bulk_eos.py {metal} not finished')
    return row.e0

# -------------------------------------------------------------------------------------------------------------
# Function to find and read the Energy (eV) of the clean (111) slab of metal, as computed by references.py.
# -------------------------------------------------------------------------------------------

def slab_energy(metal):
    '''
    It reads the slab ref row.
    '''
    path = result_db_path('refs', 'slab', metal)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run references.py slab {metal}')
    row = finished_row(connect(path), ref = 'slab', metal = metal,
                       a = lattice_constant(metal))
    if row is None:
        raise LookupError(f'no finished slab row in {path}: references.py slab {metal} not finished')
    return row.energy

# -------------------------------------------------------------------------------------------------------------
# Function to find and read the Energy (eV) of the individual atom, as computed by references.py.
# -------------------------------------------------------------------------------------------

def atom_energy(symbol):
    '''
    It reads the atom ref row.
    '''
    path = result_db_path('refs', 'atom', symbol)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run references.py atom {symbol}')
    row = finished_row(connect(path), ref = 'atom', symbol = symbol)
    if row is None:
        raise LookupError(f'no finished atom row in {path}: references.py atom {symbol} not finished')
    return row.energy
