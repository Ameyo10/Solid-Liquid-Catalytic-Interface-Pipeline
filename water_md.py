'''
It puts a thin layer of water on the clean metal,
keeps it at 300 K, and records where the molecules go.

No DFT here: TIP3P gives the water-water forces and a Lennard-Jones formula the
metal-water forces. The metal is frozen, and water can't break or form bonds.
'''

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')       # draw to a file, no window needed
import matplotlib.pyplot as plt #noqa: E402
import numpy as np #noqa: E402

from ase import units #noqa: E402
from ase.build import fcc111, molecule #noqa: E402
from ase.calculators.combine_mm import CombineMM #noqa: E402
from ase.calculators.counterions import AtomicCounterIon #noqa: E402
from ase.calculators.tip3p import angleHOH, epsilon0, rOH, sigma0 #noqa: E402
from ase.constraints import FixAtoms #noqa: E402
from ase.db import connect #noqa: E402
from ase.io.trajectory import Trajectory #noqa: E402
from ase.md.langevin import Langevin #noqa: E402
from ase.md.velocitydistribution import thermalize_momenta #noqa: E402
from ase.optimize import FIRE #noqa: E402
from ase.parallel import parprint, world #noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=' '.join(__doc__.split('\n\n')[0].split()))
    p.add_argument('metal', choices= s.FCC_METALS)
    p.add_argument('--dry-run', action= 'store_true',
                   help= 'build and describe the structure, no MD')
    return p.parse_args()

def water_keys(metal, step):
    '''
    Labels that identify one result in the database.

    metal                   - name of the metal
    step                    - 'equil', 'production' or 'summary'

    Returns a dictionary.
    '''

    keys = {'metal': metal, 'step': step, 'slab_size': str(s.WATER_SLAB_SIZE),
            'layers': s.WATER_LAYERS, 'rc': s.WATER_RC, 'temp': s.MD_TEMP,
            'timestep': s.MD_TIMESTEP, 'friction': s.MD_FRICTION,
            'equil_steps': s.MD_EQUIL_STEPS, 'seed': s.SEED}
    if step != 'equil':     # a longer production can reuse the same equilibration
        keys['prod_steps'] = s.MD_PROD_STEPS
    return keys

def build_metal(metal):
    '''
    Builds a wide slab with a rectangular cell, which TIP3P needs.
    h.build_slab can't be used: its cell is slanted and too small.

    metal                   - name of the metal

    Returns the slab, without empty space.
    '''

    return fcc111(metal, s.WATER_SLAB_SIZE, a=h.lattice_constant(metal),
                  orthogonal=True)

def make_water(rng):
    '''
    Makes one water molecule with the exact TIP3P shape, turned in a random direction.

    rng                     - random number generator, gives the three angles

    Returns 3 atoms in the order O, H, H, with O at the origin.
    '''

    water = molecule('H2O')
    water.set_distance(0, 1, rOH, fix=0)
    water.set_distance(0, 2, rOH, fix=0)
    water.set_angle(1, 0, 2, angleHOH)
    water.euler_rotate(*(rng.random(3) * 360))
    water.positions -= water.positions[0]
    return water

def add_water(slab, rng):
    '''
    Places water molecules on a grid above the metal, layer by layer, and adds
    empty space on top. The layer spacing gives the density of real water.

    slab                    - the metal from build_metal
    rng                     - passed to make_water

    Returns the full system: metal first, then water.
    '''

    lx, ly = slab.cell[0, 0], slab.cell[1, 1]
    top = slab.positions[:, 2].max()

    nx, ny = int(lx // s.WATER_SPACING), int(ly // s.WATER_SPACING)
    dz = nx * ny / (s.WATER_DENSITY * lx * ly)

    atoms = slab.copy()
    for layer in range(s.WATER_LAYERS):
        for i in range(nx):
            for j in range(ny):
                water = make_water(rng)
                water.positions += [(i + 0.5) * lx / nx,
                                    (j + 0.5) * ly / ny,
                                    top + s.WATER_GAP + layer * dz]
                atoms += water

    height = top + s.WATER_GAP + s.WATER_LAYERS * dz + s.WATER_VACUUM
    atoms.set_cell([lx, ly, height])
    atoms.set_pbc((True, True, False))
    return atoms

def apply_constraints(atoms, n_metal):
    '''
    Freezes the metal and keeps every water molecule rigid.

    atoms                   - the system to constrain
    n_metal                 - atoms before this number are metal, the rest is water

    Returns atoms.
    '''

    # GPAW's compiled version; ASE's FixBondLengths does the same but took about
    # 1 s per step.
    from gpaw.utilities.watermodel import FixBondLengthsWaterModel

    # O-H1, H1-H2 and H2-O of every molecule
    pairs = [(first + i, first + (i + 1) % 3)
             for first in range(n_metal, len(atoms), 3) for i in range(3)]
    atoms.set_constraint([FixAtoms(indices=range(n_metal)),
                          FixBondLengthsWaterModel(pairs)])
    return atoms

def make_calculator(metal, n_metal):
    '''
    Joins the metal-water and water-water formulas into one calculator.

    metal                   - picks the Lennard-Jones numbers from s.METAL_LJ
    n_metal                 - atoms before this number are metal

    Returns a CombineMM calculator.
    '''

    from gpaw.utilities.watermodel import TIP3PWaterModel

    r0, strength = s.METAL_LJ[metal]
    sigma = r0 / 2 ** (1 / 6)                           # r0 is the bottom of the LJ valley
    epsilon = strength * units.kcal / units.mol         # kcal/mol to eV

    # No charge and no strength: the frozen metal atoms don't act on each other.
    metal_calc = AtomicCounterIon(charge=0.0, epsilon=0.0, sigma=sigma, rc=s.WATER_RC)

    return CombineMM(
        idx=list(range(n_metal)), apm1=1, apm2=3,
        calc1=metal_calc, calc2=TIP3PWaterModel(rc=s.WATER_RC),
        sig1=np.array([sigma]), eps1=np.array([epsilon]),
        sig2=np.array([sigma0, 0.0, 0.0]),              # only O has an LJ term
        eps2=np.array([epsilon0, 0.0, 0.0]),
        rc=s.WATER_RC)

def run_md(db, atoms, metal, step, n_steps, rng):
    '''
    Runs one stage of MD at constant temperature and saves it.

    db                      - where run_checkpoint looks for a finished stage and saves a new one
    atoms                   - the system that moves
    metal                   - name of the metal
    step                    - 'equil' (settle, not used for the results) or 'production'
    n_steps                 - number of MD steps
    rng                     - random kicks of the thermostat

    Returns tuple (atoms, data) straight from run_checkpoint. data has the
    temperature (K), the energy (eV) and the O heights above the metal (Angstrom)
    of every recorded frame.
    '''

    n_metal = int(sum(atoms.symbols == metal))

    def compute():
        # Set here and not outside: atoms read from the database have no
        # calculator and only the slow version of the constraint.
        apply_constraints(atoms, n_metal)
        atoms.calc = make_calculator(metal, n_metal)

        if step == 'equil':
            FIRE(atoms, logfile=None).run(fmax=0.5, steps=100)      # push overlaps apart
            thermalize_momenta(atoms, temperature_K=s.MD_TEMP, rng=rng)

        md = Langevin(atoms, s.MD_TIMESTEP * units.fs, temperature_K=s.MD_TEMP,
                      friction=s.MD_FRICTION / units.fs, fixcm=False, rng=rng)

        top = atoms.positions[:n_metal, 2].max()
        temperatures, energies, heights = [], [], []

        def record():
            temperatures.append(atoms.get_temperature())
            energies.append(atoms.get_potential_energy())
            heights.append(atoms.positions[n_metal::3, 2] - top)

        def progress():
            parprint(f'{metal} {step}: step {md.nsteps} of {n_steps}, '
                     f'T = {atoms.get_temperature():.0f} K', flush=True)

        s.TRAJ_DIR.mkdir(parents=True, exist_ok=True)
        with Trajectory(str(s.TRAJ_DIR / f'water_{metal}_{step}.traj'), 'w', atoms) as traj:
            md.attach(record, interval=s.MD_RECORD)
            md.attach(traj.write, interval=s.MD_RECORD)
            md.attach(progress, interval=max(1, n_steps // 5))
            md.run(n_steps)

        return atoms, {'temperature': np.array(temperatures),
                       'energy': np.array(energies),
                       'heights': np.array(heights)}

    return h.run_checkpoint(db, water_keys(metal, step), compute)

def analyse(data, area):
    '''
    Turns the recorded frames into results.

    data                    - from run_md, step 'production'
    area                    - surface area of the cell, square Angstrom

    Returns a dictionary:
    temperature             - mean temperature, K
    energy_per_water        - mean potential energy per molecule, eV
    first_peak              - height of the densest slice, Angstrom
    first_layer             - mean number of molecules below s.WATER_FIRST_LAYER
    z, density              - the profile: middle of every slice (Angstrom) and its
                              density (g/cm^3)
    '''

    heights = data['heights']
    n_frames, n_water = heights.shape

    edges = np.arange(0, heights.max() + s.WATER_BIN, s.WATER_BIN)
    counts, edges = np.histogram(heights, bins=edges)
    per_volume = counts / (n_frames * area * s.WATER_BIN)       # molecules per cubic Angstrom
    grams = molecule('H2O').get_masses().sum() / units.mol      # mass of one molecule, g
    density = per_volume * grams * 1e24                         # 1 cm^3 = 1e24 Angstrom^3
    z = (edges[:-1] + edges[1:]) / 2

    return {'temperature': float(np.mean(data['temperature'])),
            'energy_per_water': float(np.mean(data['energy']) / n_water),
            'first_peak': float(z[density.argmax()]),
            'first_layer': float((heights < s.WATER_FIRST_LAYER).sum(axis=1).mean()),
            'z': z, 'density': density}

def plot_profile(metal, results):
    '''
    Saves a picture of the water density against the height above the metal.

    metal                   - name of the metal, used in the title and the file name
    results                 - dictionary from analyse

    Returns the path of the picture. Only one MPI process draws it.
    '''

    path = s.FIG_DIR / f'water_profile_{metal}.png'
    if world.rank != 0:
        return path

    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    ax.plot(results['z'], results['density'], color='#257de0', lw=2)
    ax.axhline(1.0, color='#666666', lw=1, ls=':')
    ax.annotate('liquid water, 1 g/cm³', (1, 1.0), xycoords=('axes fraction', 'data'),
                xytext=(0, 4), textcoords='offset points', ha='right', color='#666666',
                fontsize=9)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Height of O above the top metal layer (Å)')
    ax.set_ylabel('Water density (g/cm³)')
    ax.set_title(f'Water on {metal}(111) at {s.MD_TEMP} K, '
                 f'{s.MD_PROD_STEPS * s.MD_TIMESTEP / 1000:g} ps', loc='left', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)

    s.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

def report_water(metal, atoms, results):
    '''
    This function prints the results and warns if something looks wrong.
    It only prints.

    metal                   - name of the metal
    atoms                   - the final structure, to check that the water stayed rigid
    results                 - dictionary from analyse
    '''

    n_metal = int(sum(atoms.symbols == metal))
    n_water = (len(atoms) - n_metal) // 3
    bonds = np.linalg.norm(atoms.positions[n_metal + 1::3] - atoms.positions[n_metal::3], axis=1)

    parprint(f'\nWater on {metal}(111): {n_water} molecules')
    parprint(f'Mean temperature         : {results["temperature"]:.0f} K')
    parprint(f'Energy per molecule      : {results["energy_per_water"]:.3f} eV')
    parprint(f'First peak above metal   : {results["first_peak"]:.2f} Angstrom')
    parprint(f'Molecules in first layer : {results["first_layer"]:.1f}')

    if abs(results['temperature'] - s.MD_TEMP) > 15:
        parprint(f'WARNING: the mean temperature is far from {s.MD_TEMP} K.')
    if abs(bonds - rOH).max() > 1e-4:
        parprint('WARNING: an O-H bond changed length, the water did not stay rigid.')

def write_summary(db, atoms, metal, results):
    '''
    This function saves the final result as one row with step='summary'.

    db                      - the database to write to
    atoms                   - the final structure, stored in the row
    metal                   - name of the metal
    results                 - dictionary from analyse; the profile goes into data
    '''

    keys = water_keys(metal, 'summary')
    if h.finished_row(db, **keys) is not None:
        parprint('Summary row is already stored.')
        return

    db.write(atoms, mean_temp=results['temperature'],
             energy_per_water=results['energy_per_water'],
             first_peak=results['first_peak'], first_layer=results['first_layer'],
             data={'z': results['z'], 'density': results['density']}, **keys)
    parprint('Summary row written.')

def main():
    args = parse_args()

    rng = np.random.default_rng(s.SEED)
    slab = build_metal(args.metal)
    atoms = add_water(slab, rng)
    lx, ly, lz = atoms.cell.lengths()

    if s.WATER_RC >= min(lx, ly) / 2:
        raise ValueError(f'WATER_RC = {s.WATER_RC} must be below half the shortest '
                         f'cell side ({min(lx, ly) / 2:.2f} Angstrom)')

    if args.dry_run:
        parprint(f'[dry-run] {args.metal}: {len(slab)} metal atoms, '
                 f'{(len(atoms) - len(slab)) // 3} water molecules, '
                 f'cell = {lx:.2f} x {ly:.2f} x {lz:.2f} Angstrom')
        return

    db = connect(h.result_db_path('water', args.metal))
    h.clear_empty_rows(db)

    # Finished stages are read back from the database, so a rerun only redraws the plot.
    atoms, _ = run_md(db, atoms, args.metal, 'equil', s.MD_EQUIL_STEPS, rng)
    atoms, data = run_md(db, atoms, args.metal, 'production', s.MD_PROD_STEPS, rng)

    results = analyse(data, area=lx * ly)
    report_water(args.metal, atoms, results)
    write_summary(db, atoms, args.metal, results)
    parprint(f'Plot: {plot_profile(args.metal, results)}')

if __name__ == '__main__':
    main()
