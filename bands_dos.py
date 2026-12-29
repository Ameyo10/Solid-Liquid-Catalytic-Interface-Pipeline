'''
Band structure, density of states (DOS) and d-band centre of a metal: bulk crystal and (111) surface atom.
'''

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')       # draw to a file, no window needed
import matplotlib.pyplot as plt #noqa: E402
import numpy as np #noqa: E402

from ase.build import bulk #noqa: E402
from ase.db import connect #noqa: E402
from ase.parallel import parprint, world #noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

GROUND_KPTS = {'bulk': s.BULK_KPTS, 'surface': s.SLAB_KPTS}

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('metal', choices= s.FCC_METALS)
    p.add_argument('--dry-run', action= 'store_true',
                   help= 'build and describe the structures, no GPAW')
    return p.parse_args()

def dos_keys(metal, step):
    '''
    Labels that identify one result in the database.

    metal                   - name of the metal
    step                    - 'bands', 'dos_bulk', 'dos_surface' or 'summary'

    Returns a dictionary. The k-point grids are strings, because a database key
    can't hold a tuple.
    '''

    return {'metal': metal, 'step': step, 'ecut': s.ECUT,
            'bulk_kpts': str(s.BULK_KPTS), 'slab_kpts': str(s.SLAB_KPTS['size']),
            'dos_kpts': str(s.DOS_KPTS), 'dos_nbands': str(s.DOS_NBANDS),
            'dos_conv': str(s.DOS_CONV_BANDS), 'dos_width': s.DOS_WIDTH,
            'dos_range': str(s.DOS_RANGE),
            'band_path': f'path {s.BAND_PATH} {s.BAND_POINTS}'}

def build_structure(metal, kind):
    '''
    Builds the structure, using our own lattice constant from bulk_eos.py.

    metal                   - name of the metal
    kind                    - 'bulk' (1-atom crystal) or 'surface' (clean (111) slab)

    Returns atoms, without a calculator.
    '''

    if kind == 'surface':
        return h.build_slab(metal)

    atoms = bulk(metal, 'fcc', a=h.lattice_constant(metal))
    if metal in s.INITIAL_MAGMOMS:
        atoms.set_initial_magnetic_moments([s.INITIAL_MAGMOMS[metal]] * len(atoms))
    return atoms

def ground_state(atoms, metal, kind):
    '''
    Runs the normal calculation once and saves it with its electron density,
    which the ASE database can't store. If the file exists, nothing is calculated.

    atoms                   - the structure to calculate
    metal                   - name of the metal, used in the file names
    kind                    - 'bulk' or 'surface', picks the k-points and the file name

    Returns the path of the .gpw file.
    '''

    kpts = GROUND_KPTS[kind]
    size = kpts['size'] if isinstance(kpts, dict) else kpts
    grid = 'x'.join(str(k) for k in size)
    folder = h.result_db_path('bands', metal).parent
    gpw = folder / f'{metal}_{kind}_a{h.lattice_constant(metal):.4f}_ecut{s.ECUT}_k{grid}.gpw'

    if gpw.exists():
        parprint(f'{gpw.name}: already there, skipping the ground state')
        return gpw

    atoms = atoms.copy()
    atoms.calc = h.gpaw_calculator(f'bands_{metal}_{kind}', kpts=kpts)
    atoms.get_potential_energy()

    # Write under another name first: a run killed while writing then can't
    # leave a broken file that looks finished.
    unfinished = gpw.with_name(f'unfinished_{gpw.name}')
    atoms.calc.write(str(unfinished))
    world.barrier()
    if world.rank == 0:
        unfinished.replace(gpw)
    world.barrier()

    return gpw

def fixed_density(gpw, label, **kwargs):
    '''
    Loads a ground state and recalculates the bands at new k-points, keeping the
    electron density fixed.

    gpw                     - path of the ground state file
    label                   - log file name: logs/gpaw_<label>.txt
    kwargs                  - passed straight to GPAW (kpts, nbands, ...)

    Returns the new calculator.
    '''

    from gpaw import GPAW

    s.LOG_DIR.mkdir(parents=True, exist_ok=True)
    return GPAW(str(gpw), txt=None).fixed_density(
        txt=str(s.LOG_DIR / f'gpaw_{label}.txt'), **kwargs)

def calculate_bands(db, atoms, gpw, metal):
    '''
    Finds the allowed energies along the route s.BAND_PATH through the bulk crystal.

    db                      - where run_checkpoint looks for a finished result and saves a new one
    atoms                   - the bulk crystal, stored in the row
    gpw                     - its ground state file
    metal                   - name of the metal

    Returns a dictionary:
    energies                - eV from the Fermi level, shape (spins, k-points, bands)
    x                       - position of every k-point along the route
    ticks, labels           - position and name of the special points
    '''

    def compute():
        calc = fixed_density(gpw, f'bands_{metal}_path',
                             kpts={'path': s.BAND_PATH, 'npoints': s.BAND_POINTS},
                             symmetry='off',        # the route passes equivalent points
                             nbands=s.DOS_NBANDS['bulk'],
                             convergence={'bands': s.DOS_CONV_BANDS['bulk']})
        bands = calc.band_structure()
        x, ticks, labels = bands.get_labels()

        # Only the converged bands are kept, the highest ones are rough.
        energies = bands.energies[:, :, :s.DOS_CONV_BANDS['bulk']] - bands.reference
        return atoms, {'energies': energies, 'x': x, 'ticks': ticks,
                       'labels': list(labels)}

    _, data = h.run_checkpoint(db, dos_keys(metal, 'bands'), compute)
    return data

def calculate_dos(db, atoms, gpw, metal, kind):
    '''
    Counts the states at each energy on a dense k-point grid.

    db                      - where run_checkpoint looks for a finished result and saves a new one
    atoms                   - the structure, stored in the row
    gpw                     - its ground state file
    metal                   - name of the metal
    kind                    - 'bulk' or 'surface', picks the grid and the number of bands

    Returns a dictionary:
    energies                - eV from the Fermi level
    dos                     - all states of the whole cell, states/eV
    d_dos                   - d states of one atom (for 'surface', a top-layer atom), states/eV
    '''

    def compute():
        calc = fixed_density(gpw, f'dos_{metal}_{kind}',
                             kpts={'size': s.DOS_KPTS[kind], 'gamma': True},
                             nbands=s.DOS_NBANDS[kind] * len(atoms),
                             convergence={'bands': s.DOS_CONV_BANDS[kind] * len(atoms)})
        dos_calc = calc.dos()
        energies = np.linspace(*s.DOS_RANGE, s.DOS_POINTS)      # already from the Fermi level

        # The bulk has one atom; in the slab, tag 1 is the top layer.
        i_atom = 0 if kind == 'bulk' else [a.index for a in atoms if a.tag == 1][0]
        return atoms, {
            'energies': energies,
            'dos': dos_calc.raw_dos(energies, width=s.DOS_WIDTH),
            'd_dos': dos_calc.raw_pdos(energies, i_atom, 2, width=s.DOS_WIDTH)}

    _, data = h.run_checkpoint(db, dos_keys(metal, f'dos_{kind}'), compute)
    return data

def analyse_dos(energies, dos, d_dos):
    '''
    Turns the curves into a few numbers.

    energies                - eV from the Fermi level
    dos                     - all states; its area below 0 is the number of electrons
    d_dos                   - d states of one atom; its average energy is the d-band centre

    Returns a dictionary with n_electrons, dos_fermi (states/eV) and d_centre (eV).
    d_centre is None for a metal without d states (Al), where it would be 0/0.
    '''

    filled = energies <= 0
    d_states = np.trapezoid(d_dos, energies)

    d_centre = None
    if d_states > 0.1:
        d_centre = float(np.trapezoid(energies * d_dos, energies) / d_states)

    return {'n_electrons': float(np.trapezoid(dos[filled], energies[filled])),
            'dos_fermi': float(np.interp(0.0, energies, dos)),
            'd_centre': d_centre}

def plot_results(metal, bands, bulk_dos, surface_dos):
    '''
    Saves one picture: bands on the left, DOS on the right, on the same energy axis.

    metal                   - name of the metal, used in the title and the file name
    bands                   - dictionary from calculate_bands
    bulk_dos                - dictionary from calculate_dos, kind 'bulk'
    surface_dos             - dictionary from calculate_dos, kind 'surface'

    Returns the path of the picture. Only one MPI process draws it.
    '''

    path = s.FIG_DIR / f'bands_dos_{metal}.png'
    if world.rank != 0:
        return path

    blue, orange, aqua, grey = '#257de0', '#f47230', '#00b894', '#666666'
    fig, (ax_bands, ax_dos) = plt.subplots(
        1, 2, sharey=True, figsize=(9, 5), layout='constrained',
        gridspec_kw={'width_ratios': [3, 2]})

    for i, spin_bands in enumerate(bands['energies']):
        ax_bands.plot(bands['x'], spin_bands, color=blue, lw=1.5,
                      ls=['-', '--'][i])
    for tick in bands['ticks']:
        ax_bands.axvline(tick, color='#dddddd', lw=0.8, zorder=0)
    ax_bands.set_xticks(bands['ticks'],
                        ['Γ' if name == 'G' else name for name in bands['labels']])
    ax_bands.set_xlim(bands['x'][0], bands['x'][-1])
    ax_bands.set_ylim(*s.DOS_RANGE)
    ax_bands.set_ylabel('Energy from the Fermi level (eV)')
    title = f'{metal} bulk: bands'
    if len(bands['energies']) == 2:
        title += ' (solid: spin up, dashed: spin down)'
    ax_bands.set_title(title, loc='left', fontsize=10)

    ax_dos.plot(bulk_dos['dos'], bulk_dos['energies'], color=blue, lw=2,
                label='bulk, all states')
    if analyse_dos(**bulk_dos)['d_centre'] is not None:
        ax_dos.plot(bulk_dos['d_dos'], bulk_dos['energies'], color=orange, lw=1.5,
                    label='bulk, d states')
        ax_dos.plot(surface_dos['d_dos'], surface_dos['energies'], color=aqua, lw=1.5,
                    label='surface atom, d states')
        ax_dos.legend(frameon=False, fontsize=9, loc='upper right')
    ax_dos.set_xlim(left=0)
    ax_dos.set_xlabel('States per eV per atom')
    ax_dos.set_title('Density of states', loc='left', fontsize=10)

    for ax in (ax_bands, ax_dos):
        ax.axhline(0, color=grey, lw=1, ls=':')
        ax.spines[['top', 'right']].set_visible(False)

    s.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

def report_dos(metal, bands, bulk_results, surface_results):
    '''
    This function prints the results and warns if the electron count is wrong.
    It only prints.

    metal                   - name of the metal
    bands                   - dictionary from calculate_bands
    bulk_results            - dictionary from analyse_dos for the bulk
    surface_results         - dictionary from analyse_dos for the slab
    '''

    expected = s.VALENCE_ELECTRONS[metal]
    in_window = bands['energies'][bands['energies'] > s.DOS_RANGE[0]]

    parprint(f'\n{metal}: bands and DOS (energies from the Fermi level)')
    parprint(f'Electrons below 0        : {bulk_results["n_electrons"]:.2f} (expected {expected})')
    parprint(f'Lowest band              : {in_window.min():.2f} eV')
    parprint(f'DOS at the Fermi level   : {bulk_results["dos_fermi"]:.2f} states/eV per atom')

    if bulk_results['d_centre'] is None:
        parprint('d-band centre            : none, this metal has no d states')
    else:
        parprint(f'd-band centre, bulk      : {bulk_results["d_centre"]:.2f} eV')
        parprint(f'd-band centre, surface   : {surface_results["d_centre"]:.2f} eV')

    if abs(bulk_results['n_electrons'] - expected) > 0.1:
        parprint('WARNING: the electron count is off. Check DOS_RANGE, DOS_KPTS and DOS_NBANDS.')

def write_summary(db, atoms, metal, bulk_results, surface_results):
    '''
    This function saves the final numbers as one row with step='summary'.
    The curves are in the 'bands', 'dos_bulk' and 'dos_surface' rows.

    db                      - the database to write to
    atoms                   - the bulk crystal, stored in the row
    metal                   - name of the metal
    bulk_results            - dictionary from analyse_dos for the bulk
    surface_results         - dictionary from analyse_dos for the slab
    '''

    keys = dos_keys(metal, 'summary')
    if h.finished_row(db, **keys) is not None:
        parprint('Summary row is already stored.')
        return

    numbers = {'n_electrons': bulk_results['n_electrons'],
               'dos_fermi': bulk_results['dos_fermi']}
    if bulk_results['d_centre'] is not None:
        numbers['d_centre_bulk'] = bulk_results['d_centre']
        numbers['d_centre_surface'] = surface_results['d_centre']

    db.write(atoms, **numbers, **keys)
    parprint('Summary row written.')

def main():
    args = parse_args()

    crystal = build_structure(args.metal, 'bulk')
    slab = build_structure(args.metal, 'surface')

    if args.dry_run:
        parprint(f'[dry-run] {args.metal} bulk: {len(crystal)} atom, '
                 f'a = {h.lattice_constant(args.metal):.4f} Angstrom, '
                 f'path = {s.BAND_PATH}, DOS kpts = {s.DOS_KPTS["bulk"]}')
        parprint(f'[dry-run] {args.metal} slab: {len(slab)} atoms, '
                 f'DOS kpts = {s.DOS_KPTS["surface"]}')
        return

    db = connect(h.result_db_path('bands', args.metal))
    h.clear_empty_rows(db)

    # Finished steps are read back from the database, so a rerun only redraws the plot.
    crystal_gpw = ground_state(crystal, args.metal, 'bulk')
    bands = calculate_bands(db, crystal, crystal_gpw, args.metal)
    bulk_dos = calculate_dos(db, crystal, crystal_gpw, args.metal, 'bulk')

    slab_gpw = ground_state(slab, args.metal, 'surface')
    surface_dos = calculate_dos(db, slab, slab_gpw, args.metal, 'surface')

    bulk_results = analyse_dos(**bulk_dos)
    surface_results = analyse_dos(**surface_dos)

    report_dos(args.metal, bands, bulk_results, surface_results)
    write_summary(db, crystal, args.metal, bulk_results, surface_results)
    parprint(f'Plot: {plot_results(args.metal, bands, bulk_dos, surface_dos)}')

if __name__ == '__main__':
    main()
