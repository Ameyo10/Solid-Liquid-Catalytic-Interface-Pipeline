'''
Post-processing of the water-layer MD from water_md.py: equilibration, O-O distances, orientation and diffusion.

It runs no new MD and no DFT. It reads traj/water_<metal>_production.traj and the
'production' row of the water database, for any length of the run.

Limits:
- The metal acts on water only through a Lennard-Jones term on O, with no charges
  and no image effects. The orientation near the metal is therefore a property of
  this model, not a real metal-water effect.
- One run per metal, a small cell and a short cutoff.
- The Langevin thermostat rubs against every atom, which slows diffusion down. In a
  test on bulk TIP3P water (216 molecules, 50 ps) this script gave D = 1.8 with
  MD_FRICTION = 0.01 per fs, 3.3 with 0.002 and 4.4 with 0.0005 (x 1e-5 cm^2/s;
  published: 5.19).
'''

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')       # draw to a file, no window needed
import matplotlib.pyplot as plt #noqa: E402
import numpy as np #noqa: E402

from ase import units #noqa: E402
from ase.build import molecule #noqa: E402
from ase.db import connect #noqa: E402
from ase.io.trajectory import Trajectory #noqa: E402
from ase.parallel import parprint #noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

# Published values for bulk TIP3P water at 298 K. For context only: ours is a thin
# film with a short cutoff and a thermostat that slows the molecules down.
BULK_PEAK_R = 2.77          # Angstrom, Izadi et al., J. Phys. Chem. Lett. 5, 3863 (2014), Table 3
BULK_PEAK_G = 2.62          # Wade, Wang and Huggins, J. Chem. Inf. Model. 58, 1766 (2018)
BULK_D = 5.19               # 1e-5 cm^2/s, Mahoney and Jorgensen, J. Chem. Phys. 114, 363 (2001), Table I

GRAMS = molecule('H2O').get_masses().sum() / units.mol      # mass of one molecule, g
COLOURS = ['#257de0', '#f47230', '#00b894']
GREY = '#666666'

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('metal', nargs='?', choices= s.FCC_METALS,
                   help= 'analyse one metal')
    p.add_argument('--compare', nargs='+', choices= s.FCC_METALS, metavar= 'metal',
                   help= 'overlay two or three metals')
    p.add_argument('--dry-run', action= 'store_true',
                   help= 'list the input files and the number of frames, compute nothing')
    args = p.parse_args()

    if (args.metal is None) == (args.compare is None):
        p.error('give one metal, or --compare with two or three metals')
    if args.compare and len(set(args.compare)) not in (2, 3):
        p.error('--compare needs two or three different metals')
    return args

# -------------------------------------------------------------------------------------------------------------
# Reading the run
# -------------------------------------------------------------------------------------------------------------

def input_paths(metal):
    '''
    Finds the two input files.

    metal                   - name of the metal

    Returns the paths of the trajectory and of the database.
    '''

    traj = s.TRAJ_DIR / f'water_{metal}_production.traj'
    path = h.result_db_path('water', metal)
    for p in (traj, path):
        if not p.exists():
            raise FileNotFoundError(f'{p} missing: run water_md.py {metal}')
    return traj, path

def load_run(metal):
    '''
    Reads all frames and the database row that belongs to them.

    metal                   - name of the metal

    Returns a dictionary:
    time                    - time of every frame, ps
    temperature, energy     - K, and eV per molecule, one value per frame
    o, h1, h2               - positions, shape (frames, molecules, 3). z is the height
                              above the top metal layer
    cell                    - cell sides in x and y, Angstrom
    atoms                   - the last frame
    target                  - temperature of the thermostat, K
    friction, equil_steps   - settings of the run, from the database
    '''

    traj_path, db_path = input_paths(metal)

    with Trajectory(str(traj_path)) as traj:
        last = traj[-1]
        n_metal = int(sum(last.symbols == metal))
        positions = np.array([atoms.positions for atoms in traj])

    positions[:, :, 2] -= positions[0, :n_metal, 2].max()
    water = positions[:, n_metal:]
    o, h1, h2 = water[:, 0::3], water[:, 1::3], water[:, 2::3]

    # There can be several production rows (10 ps, 100 ps); take the one with the
    # same O heights as this trajectory.
    for row in connect(db_path).select(step='production', metal=metal):
        if row.natoms == 0:
            continue
        heights = row.data['heights']
        if heights.shape == o.shape[:2] and np.allclose(heights, o[:, :, 2], atol=1e-6):
            break
    else:
        raise LookupError(f'no production row in {db_path} belongs to {traj_path}: '
                          f'water_md.py {metal} is still running or was stopped')

    # MD_RECORD can change in settings.py, so the time step comes from the data.
    time = np.linspace(0, row.prod_steps * row.timestep / 1000, len(o))

    return {'metal': metal, 'time': time, 'temperature': row.data['temperature'],
            'energy': row.data['energy'] / o.shape[1], 'o': o, 'h1': h1, 'h2': h2,
            'cell': last.cell.lengths()[:2], 'atoms': last, 'target': row.temp,
            'friction': row.friction, 'equil_steps': row.equil_steps}

# -------------------------------------------------------------------------------------------------------------
# Errors
# -------------------------------------------------------------------------------------------------------------

def standard_error(block_means):
    '''
    Standard error of the mean of independent blocks.
    '''

    block_means = np.asarray(block_means)
    return float(block_means.std(ddof=1) / np.sqrt(len(block_means)))

def block_average(values):
    '''
    Mean of a time series and its block-average error. Frames that follow each other
    are nearly the same, so std/sqrt(frames) would be far too small. Means of long
    blocks are nearly independent.

    values                  - one number per frame; nan where there is nothing to average

    Returns mean, error, stable. The error is stable if it no longer grows when the
    blocks are made twice as long; if it still grows, the true error is larger.
    '''

    def error(n):
        return standard_error([np.nanmean(b) for b in np.array_split(values, n)])

    long, short = error(s.MDA_BLOCKS), error(2 * s.MDA_BLOCKS)
    return float(np.nanmean(values)), long, bool(long <= 1.5 * short)

# -------------------------------------------------------------------------------------------------------------
# 1. Equilibration
# -------------------------------------------------------------------------------------------------------------

def analyse_equilibration(run):
    '''
    Checks whether temperature and energy are steady.

    run                     - dictionary from load_run

    Returns a dictionary: temperature and energy as (mean, error, stable), the drift
    of the energy (eV/ps per molecule), and drifting (True if the energy changes over
    the whole run by more than it fluctuates around the fitted line).
    '''

    slope, start = np.polyfit(run['time'], run['energy'], 1)
    fluctuation = (run['energy'] - (start + slope * run['time'])).std()
    change = abs(slope) * run['time'][-1]

    return {'temperature': block_average(run['temperature']),
            'energy': block_average(run['energy']),
            'drift': float(slope), 'drifting': bool(change > fluctuation)}

# -------------------------------------------------------------------------------------------------------------
# 2. O-O radial distribution function
# -------------------------------------------------------------------------------------------------------------

def density_profile(heights, area, width):
    '''
    Molecules per cubic Angstrom in thin slices above the metal.

    heights                 - O heights, shape (frames, molecules)
    area                    - surface area of the cell, square Angstrom
    width                   - thickness of a slice, Angstrom

    Returns the edges of the slices and the density in each.
    '''

    first = np.floor(min(0, heights.min()) / width)
    edges = np.arange(first, np.ceil(heights.max() / width) + 1) * width
    counts, _ = np.histogram(heights, bins=edges)
    return edges, counts / (len(heights) * area * width)

def film_limits(heights, area):
    '''
    Bottom and top of the water: the outermost slices with at least half the density
    of liquid water.
    '''

    edges, density = density_profile(heights, area, s.WATER_BIN)
    wet = np.where(density >= s.WATER_DENSITY / 2)[0]
    return float(edges[wet[0]]), float(edges[wet[-1] + 1])

def count_pairs(o, cell, centres, edges):
    '''
    Counts O-O distances from the chosen centres to all other O atoms. Only x and y
    are periodic.

    o                       - O positions, shape (frames, molecules, 3)
    cell                    - cell sides in x and y
    centres                 - True for the atoms to count from, shape (frames, molecules)
    edges                   - edges of the distance bins

    Returns the counts, shape (s.MDA_BLOCKS, bins), one line per time block.
    '''

    counts = []
    for block in np.array_split(np.arange(len(o)), s.MDA_BLOCKS):
        total = np.zeros(len(edges) - 1)
        for part in np.array_split(block, len(block) // 200 + 1):     # saves memory
            d = o[part][:, :, None] - o[part][:, None, :]
            d[..., :2] -= cell * np.round(d[..., :2] / cell)
            r = np.sqrt((d ** 2).sum(axis=-1))[centres[part]]
            total += np.histogram(r[r > 0], bins=edges)[0]
        counts.append(total)
    return np.array(counts)

def find_peak(r, g):
    '''
    Position of the highest point, refined with a parabola through its neighbours.
    '''

    i = int(np.argmax(g))
    if i in (0, len(g) - 1):
        return float(r[i])
    left, top, right = g[i - 1:i + 2]
    bend = left - 2 * top + right
    shift = 0.5 * (left - right) / bend if bend else 0.0
    return float(r[i] + shift * (r[1] - r[0]))

def describe_peak(r, g_blocks, g):
    '''
    First peak of g(r), with errors from the time blocks.

    Returns a dictionary with r and g, each as (value, error).
    '''

    i = int(np.argmax(g))
    return {'r': (find_peak(r, g), standard_error([find_peak(r, b) for b in g_blocks])),
            'g': (float(g[i]), standard_error(g_blocks[:, i]))}

def analyse_rdf(run):
    '''
    O-O radial distribution function g(r): how much more likely a neighbour is at
    distance r than in a gas of the same density. Two versions:

    strict                  - centres in the middle of the film only, and r so short that
                              the whole neighbour sphere stays inside the water. The
                              density is the mean density of the film. The first layer
                              makes that mean high, so this peak comes out lower than
                              in bulk water.
    corrected               - centres everywhere above the first layer. Each centre is
                              compared with the real density at the heights its
                              neighbour sphere passes through, so r can go up to the
                              cutoff. An approximation: it averages over directions,
                              although a film is not the same in all directions.

    run                     - dictionary from load_run

    Returns a dictionary with r, g and peak for each version, r_max of the strict one
    and the film limits. The strict peak is None if the film is too thin to show it.
    '''

    o, cell = run['o'], run['cell']
    z, area = o[:, :, 2], cell[0] * cell[1]
    bottom, top = film_limits(z, area)

    def shells(r_max):
        edges = np.arange(0, int(r_max / s.MDA_RDF_BIN + 1e-9) + 1) * s.MDA_RDF_BIN
        return edges, (edges[1:] + edges[:-1]) / 2

    # Strict
    r_max = min((top - bottom) / 2 - s.MDA_RDF_SLAB, s.WATER_RC, min(cell) / 2)
    edges, r = shells(max(r_max, 0))
    centres = abs(z - (bottom + top) / 2) < s.MDA_RDF_SLAB
    inside = (z > bottom) & (z < top)
    density = inside.sum() / (len(z) * area * (top - bottom))
    strict = {'r': r, 'g': np.zeros(len(r)), 'peak': None}

    n_centres = np.array([b.sum() for b in np.array_split(centres, s.MDA_BLOCKS)])
    if len(r) and n_centres.min() > 0:
        ideal = density * 4 / 3 * np.pi * (edges[1:]**3 - edges[:-1]**3)
        blocks = count_pairs(o, cell, centres, edges) / (n_centres[:, None] * ideal)
        strict['g'] = (blocks * n_centres[:, None]).sum(axis=0) / n_centres.sum()
        # A peak needs water on both sides of it.
        if edges[-1] >= BULK_PEAK_R + 3 * s.MDA_RDF_BIN:
            strict['peak'] = describe_peak(r, blocks, strict['g'])

    # Corrected. A thin shell of radius r cuts every height slice with the same area,
    # 2 pi r dr per Angstrom of height, so the expected count needs only the density
    # summed from z - r to z + r.
    edges, r = shells(min(s.WATER_RC, min(cell) / 2))
    centres = (z > s.WATER_FIRST_LAYER) & (z < top)
    slices, profile = density_profile(z, area, 0.1)
    summed = np.concatenate([[0], np.cumsum(profile * np.diff(slices))])
    others = (z.shape[1] - 1) / z.shape[1]      # an atom is not its own neighbour

    expected = []
    for z_block, c_block in zip(np.array_split(z, s.MDA_BLOCKS),
                                np.array_split(centres, s.MDA_BLOCKS)):
        height = z_block[c_block][:, None]
        between = (np.interp(height + r, slices, summed)
                   - np.interp(height - r, slices, summed)).sum(axis=0)
        expected.append(2 * np.pi * r * s.MDA_RDF_BIN * between * others)
    expected = np.array(expected)
    counts = count_pairs(o, cell, centres, edges)
    g = counts.sum(axis=0) / expected.sum(axis=0)

    return {'strict': strict,
            'corrected': {'r': r, 'g': g, 'peak': describe_peak(r, counts / expected, g)},
            'r_max': float(r_max), 'film': (bottom, top)}

# -------------------------------------------------------------------------------------------------------------
# 3. Orientation by height
# -------------------------------------------------------------------------------------------------------------

def analyse_orientation(run):
    '''
    Direction of the molecules against their height. cos(theta) is 1 if a vector
    points straight away from the metal, -1 straight towards it, 0 parallel to it.

    run                     - dictionary from load_run

    Returns a dictionary:
    z_edges, cos_edges      - edges of the bins
    dipole, bonds           - probability density of cos(theta) for each height, for the
                              dipole (O to the H-H midpoint) and the O-H bonds. No
                              preferred direction gives 0.5. nan where water is rare
    mean_dipole             - mean cos(theta) of the dipole for each height
    first, rest             - mean cos(theta) of the dipole in the first layer and above
                              it, as (mean, error, stable)
    '''

    z = run['o'][:, :, 2]

    def cosine(vector):
        return vector[..., 2] / np.linalg.norm(vector, axis=-1)

    dipole = cosine((run['h1'] + run['h2']) / 2 - run['o'])
    bonds = np.array([cosine(run['h1'] - run['o']), cosine(run['h2'] - run['o'])])

    z_edges = np.arange(0, np.ceil(z.max() / s.WATER_BIN) + 1) * s.WATER_BIN
    cos_edges = np.linspace(-1, 1, s.MDA_COS_BINS + 1)
    per_height, _ = np.histogram(z, bins=z_edges)
    rare = per_height < len(z) / 10             # less than one molecule in 10 frames

    def distribution(heights, cosines):
        counts, _, _ = np.histogram2d(heights.ravel(), cosines.ravel(),
                                      bins=[z_edges, cos_edges])
        counts[rare] = np.nan
        return counts / (counts.sum(axis=1, keepdims=True) * np.diff(cos_edges))

    def layer_mean(mask):
        return block_average(np.nanmean(np.where(mask, dipole, np.nan), axis=1))

    total, _ = np.histogram(z, bins=z_edges, weights=dipole)
    mean_dipole = np.full(len(total), np.nan)
    mean_dipole[~rare] = total[~rare] / per_height[~rare]

    return {'z_edges': z_edges, 'cos_edges': cos_edges,
            'dipole': distribution(z, dipole),
            'bonds': distribution(np.array([z, z]), bonds),
            'mean_dipole': mean_dipole,
            'first': layer_mean(z < s.WATER_FIRST_LAYER),
            'rest': layer_mean(z >= s.WATER_FIRST_LAYER)}

# -------------------------------------------------------------------------------------------------------------
# 4. In-plane diffusion
# -------------------------------------------------------------------------------------------------------------

def unwrap(xy, cell):
    '''
    Removes jumps across the periodic boundaries: between two frames every atom takes
    the shortest way.

    xy                      - positions in x and y, shape (frames, molecules, 2)
    cell                    - cell sides in x and y

    Returns continuous paths of the same shape.
    '''

    steps = np.diff(xy, axis=0)
    steps -= cell * np.round(steps / cell)
    return np.concatenate([xy[:1], xy[:1] + np.cumsum(steps, axis=0)])

def frames_left(in_layer):
    '''
    For every frame and molecule: how many more frames it stays in the layer without
    a break. -1 if it is not in the layer.
    '''

    left = np.where(in_layer[-1], 0, -1)
    result = [left]
    for now in in_layer[-2::-1]:
        left = np.where(now, left + 1, -1)
        result.append(left)
    return np.array(result[::-1])

def mean_square_displacement(xy, in_layer, lags):
    '''
    Mean square distance moved in x and y after a waiting time. Every frame is used as
    a starting point, and a molecule counts only while it stays in the layer.

    xy                      - unwrapped positions, shape (frames, molecules, 2)
    in_layer                - True where a molecule is in the layer
    lags                    - waiting times, in frames

    Returns the MSD (square Angstrom) and the mean number of molecules behind each value.
    '''

    left = frames_left(in_layer)
    msd, molecules = np.full(len(lags), np.nan), np.zeros(len(lags))
    for i, lag in enumerate(lags):
        n_starts = len(xy) - lag
        stays = left[:n_starts] >= lag
        molecules[i] = stays.sum() / n_starts
        if stays.any():
            moved = ((xy[lag:] - xy[:n_starts]) ** 2).sum(axis=-1)
            msd[i] = moved[stays].mean()
    return msd, molecules

def fit_diffusion(time, xy, in_layer):
    '''
    Diffusion coefficient D from the straight part of the MSD (in 2D, MSD = 4 D t).
    The run is cut into blocks that are analysed one by one, which gives the error.
    The fit goes from s.MDA_MSD_START to half a block.

    time                    - time of every frame, ps
    xy                      - unwrapped positions, shape (frames, molecules, 2)
    in_layer                - True where a molecule is in the layer

    Returns a dictionary: lag (ps), msd, molecules, D as (value, error) in 1e-5 cm^2/s
    or None, reason (why there is no D), and window (ps), the fitted part.
    '''

    dt = time[1] - time[0]
    block_frames = len(time) // s.MDA_BLOCKS
    end = block_frames // 2
    start = max(1, int(round(s.MDA_MSD_START / dt)))

    # Up to a quarter of the run: longer waits have too few independent starts.
    lags = np.unique(np.linspace(1, max(2, len(time) // 4), 120).astype(int))
    msd, molecules = mean_square_displacement(xy, in_layer, lags)
    result = {'lag': lags * dt, 'msd': msd, 'molecules': molecules, 'D': None,
              'reason': '', 'window': (start * dt, end * dt)}

    if end < 2 * start:
        needed = 4 * s.MDA_BLOCKS * s.MDA_MSD_START
        result['reason'] = (f'the run is too short: {time[-1]:g} ps, '
                            f'at least {needed:g} ps are needed')
        return result

    fit_lags = np.unique(np.linspace(start, end, 40).astype(int))
    whole, n_stay = mean_square_displacement(xy, in_layer, fit_lags)
    if n_stay[-1] < 1:
        result['reason'] = 'too few molecules stay in the layer long enough'
        return result

    # Diffusion means MSD ~ t^1. Molecules that still rattle in place give less.
    power = np.polyfit(np.log(fit_lags * dt), np.log(whole), 1)[0]
    if abs(power - 1) > 0.15:
        result['reason'] = f'the MSD is not linear yet (it grows as t^{power:.2f})'
        return result

    slopes = []
    for i in range(s.MDA_BLOCKS):
        part = slice(i * block_frames, (i + 1) * block_frames)
        block, _ = mean_square_displacement(xy[part], in_layer[part], fit_lags)
        slopes.append(np.polyfit(fit_lags * dt, block, 1)[0])
    if not np.all(np.isfinite(slopes)):
        result['reason'] = 'in some blocks no molecule stays in the layer long enough'
        return result

    # 1 Angstrom^2/ps = 1e-4 cm^2/s = 10 x 1e-5 cm^2/s
    d, error = float(np.mean(slopes)) / 4 * 10, standard_error(slopes) / 4 * 10
    if error > 0.5 * abs(d):
        result['reason'] = f'the error is too large (D = {d:.1f} +/- {error:.1f})'
        return result

    result['D'] = (d, error)
    return result

def analyse_diffusion(run):
    '''
    In-plane diffusion of the first layer and of the water above it.

    run                     - dictionary from load_run

    Returns {'first': ..., 'rest': ...}, each from fit_diffusion.
    '''

    xy = unwrap(run['o'][:, :, :2], run['cell'])
    first = run['o'][:, :, 2] < s.WATER_FIRST_LAYER
    return {'first': fit_diffusion(run['time'], xy, first),
            'rest': fit_diffusion(run['time'], xy, ~first)}

# -------------------------------------------------------------------------------------------------------------
# Plots
# -------------------------------------------------------------------------------------------------------------

def save_figure(fig, name):
    '''
    Saves a figure in figures/ and returns its path.
    '''

    s.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = s.FIG_DIR / f'{name}.png'
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path

def tidy(ax, title, xlabel, ylabel):
    '''
    The same look for every plot.
    '''

    ax.set_title(title, loc='left', fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[['top', 'right']].set_visible(False)

def plot_equilibration(run, result):
    '''
    Temperature and energy against time, with the running mean and the energy drift.
    '''

    time = run['time']
    frames = np.arange(1, len(time) + 1)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 5), layout='constrained')

    for ax, name in zip(axes, ['temperature', 'energy']):
        ax.plot(time, run[name], color='#9dc8f7', lw=1, label='every frame')
        ax.plot(time, np.cumsum(run[name]) / frames, color=COLOURS[0], lw=2,
                label='running mean')
    axes[0].axhline(run['target'], color=GREY, lw=1, ls=':', label='thermostat')

    slope = result['drift']
    line = run['energy'].mean() + slope * (time - time.mean())
    axes[1].plot(time, line, color=COLOURS[1], lw=1.5, ls='--',
                 label=f'drift {slope:+.4f} eV/ps')
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, ncols=3, loc='upper right')
        ax.margins(y=0.2)

    tidy(axes[0], f'Water on {run["metal"]}(111): is the run steady?', '', 'Temperature (K)')
    tidy(axes[1], '', 'Time (ps)', 'Energy per molecule (eV)')
    return save_figure(fig, f'md_equilibration_{run["metal"]}')

def plot_rdf(metals, results, name):
    '''
    O-O distribution functions. One metal: both versions. Several: the corrected ones.

    metals                  - list of metal names
    results                 - dictionaries from analyse_rdf, in the same order
    name                    - ending of the file name
    '''

    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    if len(metals) == 1:
        strict, corrected = results[0]['strict'], results[0]['corrected']
        ax.plot(corrected['r'], corrected['g'], color=COLOURS[0], lw=2,
                label='corrected for the density at each height (approximation)')
        if len(strict['r']):
            ax.plot(strict['r'], strict['g'], color=COLOURS[1], lw=2,
                    label=f'strict, middle of the film, up to {strict["r"][-1]:.1f} Å')
    else:
        for metal, result, colour in zip(metals, results, COLOURS):
            ax.plot(result['corrected']['r'], result['corrected']['g'], color=colour, lw=2,
                    label=f'on {metal}(111)')

    ax.plot(BULK_PEAK_R, BULK_PEAK_G, 'o', ms=8, mfc='none', mec=GREY, mew=1.5,
            ls='none', label='first peak of bulk TIP3P, published')
    ax.axhline(1, color=GREY, lw=1, ls=':')
    ax.set_xlim(2, s.WATER_RC)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9)
    tidy(ax, f'O-O distances in the water on {" and ".join(metals)}', 'O-O distance (Å)', 'g(r)')
    return save_figure(fig, f'md_rdf_{name}')

def plot_orientation(metal, result):
    '''
    Two maps: height against cos(theta), for the dipole and for the O-H bonds.
    '''

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4.5), layout='constrained')
    blues = matplotlib.colors.LinearSegmentedColormap.from_list(
        'blues', ['#ffffff', '#84b9f3', '#257de0', '#0e3d7e'])
    blues.set_bad('#eeeeee')
    highest = np.nanpercentile([result['dipole'], result['bonds']], 99.5)

    for ax, key, title in zip(axes, ['dipole', 'bonds'], ['dipole', 'O-H bonds']):
        image = ax.pcolormesh(result['cos_edges'], result['z_edges'],
                              np.ma.masked_invalid(result[key]), cmap=blues,
                              vmin=0, vmax=highest)
        ax.axhline(s.WATER_FIRST_LAYER, color=GREY, lw=1, ls=':')
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        tidy(ax, f'Water on {metal}(111): {title}',
             'cos θ  (−1: towards the metal, 1: away)', '')
    axes[0].set_ylabel('Height of O above the top metal layer (Å)')
    axes[0].set_ylim(bottom=2)
    fig.colorbar(image, ax=axes, label='Probability density (no preference: 0.5)')
    return save_figure(fig, f'md_orientation_{metal}')

def plot_msd(metals, results, name):
    '''
    In-plane MSD of the first layer (solid) and of the water above it (dashed).

    metals                  - list of metal names
    results                 - dictionaries from analyse_diffusion, in the same order
    name                    - ending of the file name
    '''

    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    for metal, result, colour in zip(metals, results, COLOURS):
        for layer, style, text in [('first', '-', 'first layer'), ('rest', '--', 'above it')]:
            part = result[layer]
            label = f'{metal}, {text}: '
            label += 'no D' if part['D'] is None else 'D = {:.1f} ± {:.1f}'.format(*part['D'])
            ax.plot(part['lag'], part['msd'], color=colour, ls=style, lw=2, label=label)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, title='D in 10⁻⁵ cm²/s', title_fontsize=9,
              alignment='left')
    tidy(ax, f'Sideways motion of the water on {" and ".join(metals)}', 'Waiting time (ps)',
         'Mean square displacement in x, y (Å²)')
    return save_figure(fig, f'md_msd_{name}')

def plot_mean_orientation(metals, results, name):
    '''
    Mean cos(theta) of the dipole against height, for several metals.
    '''

    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    for metal, result, colour in zip(metals, results, COLOURS):
        z = (result['z_edges'][:-1] + result['z_edges'][1:]) / 2
        ax.plot(z, result['mean_dipole'], color=colour, lw=2, label=f'on {metal}(111)')
    ax.axhline(0, color=GREY, lw=1, ls=':')
    ax.legend(frameon=False, fontsize=9)
    tidy(ax, 'Mean direction of the water dipole (1: away from the metal)',
         'Height of O above the top metal layer (Å)', 'Mean cos θ')
    return save_figure(fig, f'md_orientation_{name}')

# -------------------------------------------------------------------------------------------------------------
# Report and database
# -------------------------------------------------------------------------------------------------------------

def report(run, equilibration, rdf, orientation, diffusion):
    '''
    This function prints the results and the warnings. It only prints.

    run                     - dictionary from load_run
    equilibration, rdf, orientation, diffusion - dictionaries from the analyse functions
    '''

    def show(name, value, unit='', digits=3):
        mean, error, stable = value
        note = '' if stable else '   (error still growing, the true one is larger)'
        parprint(f'{name:27s}: {mean:.{digits}f} +/- {error:.{digits}f} {unit}{note}')

    n_frames, n_water = run['o'].shape[:2]
    parprint(f'\nWater on {run["metal"]}(111): {run["time"][-1]:g} ps, '
             f'{n_frames} frames, {n_water} molecules')

    parprint('\n1. Equilibration')
    show('Temperature', equilibration['temperature'], 'K', 1)
    show('Energy per molecule', equilibration['energy'], 'eV', 4)
    parprint(f'{"Energy drift":27s}: {equilibration["drift"]:+.5f} eV/ps per molecule')
    if equilibration['drifting']:
        parprint('WARNING: the energy drifts by more than it fluctuates. The run is not in '
                 'equilibrium yet, use a longer equilibration.')

    parprint('\n2. O-O distances')
    parprint(f'{"Water film":27s}: {rdf["film"][0]:.2f} to {rdf["film"][1]:.2f} Angstrom '
             'above the metal')
    for key in ('strict', 'corrected'):
        peak = rdf[key]['peak']
        if peak is None:
            parprint(f'{"First peak, " + key:27s}: none, the film is too thin '
                     f'(r_max = {max(rdf["r_max"], 0):.1f} Angstrom)')
        else:
            parprint(f'{"First peak, " + key:27s}: '
                     '{:.3f} +/- {:.3f} Angstrom, height {:.2f} +/- {:.2f}'.format(
                         *peak['r'], *peak['g']))
    parprint(f'{"Bulk TIP3P, published":27s}: {BULK_PEAK_R} Angstrom, height {BULK_PEAK_G} '
             '(Izadi 2014; Wade 2018)')

    parprint('\n3. Orientation of the dipole (1: away from the metal, -1: towards it)')
    show('Mean cos, first layer', orientation['first'])
    show('Mean cos, above it', orientation['rest'])
    parprint('Model only: the metal has no charges here, so this is no real metal-water effect.')

    parprint('\n4. Sideways diffusion')
    for key, name in (('first', 'D, first layer'), ('rest', 'D, above it')):
        part = diffusion[key]
        if part['D'] is None:
            parprint(f'{name:27s}: not reported, {part["reason"]}')
        else:
            parprint(f'{name:27s}: ' + '{:.2f} +/- {:.2f}'.format(*part['D'])
                     + f' x 1e-5 cm^2/s (fit {part["window"][0]:g} to {part["window"][1]:g} ps)')
    parprint(f'{"Bulk TIP3P, published":27s}: {BULK_D} x 1e-5 cm^2/s (Mahoney and Jorgensen '
             '2001), no metal and no thermostat friction, for context only')
    if run['friction'] > 0.001:
        parprint(f'NOTE: the thermostat friction ({run["friction"]:g} per fs) slows diffusion '
                 'down, see the top of this file.')

def analysis_keys(run):
    '''
    Labels that identify one analysis in the database.

    run                     - dictionary from load_run

    Returns a dictionary. The length and the settings of the run are keys, so a longer
    or different run gets its own row.
    '''

    return {'metal': run['metal'], 'step': 'summary', 'length_ps': float(run['time'][-1]),
            'friction': run['friction'], 'equil_steps': run['equil_steps'],
            'first_layer_below': s.WATER_FIRST_LAYER, 'blocks': s.MDA_BLOCKS,
            'rdf': f'bin {s.MDA_RDF_BIN} slab {s.MDA_RDF_SLAB}',
            'msd_start': s.MDA_MSD_START}

def write_summary(run, equilibration, rdf, orientation, diffusion):
    '''
    This function saves the numbers as one row with step='summary'. The curves go into
    data. A quantity that could not be determined has no key.

    run                     - dictionary from load_run
    equilibration, rdf, orientation, diffusion - dictionaries from the analyse functions
    '''

    db = connect(h.result_db_path('md_analysis', run['metal']))
    h.clear_empty_rows(db)
    keys = analysis_keys(run)
    if h.finished_row(db, **keys) is not None:
        parprint('Summary row is already stored.')
        return

    found = {'mean_temp': equilibration['temperature'], 'energy_per_water': equilibration['energy'],
             'cos_first': orientation['first'], 'cos_rest': orientation['rest'],
             'd_first': diffusion['first']['D'], 'd_rest': diffusion['rest']['D']}
    for version in ('strict', 'corrected'):
        if rdf[version]['peak'] is not None:
            found[f'peak_r_{version}'] = rdf[version]['peak']['r']
            found[f'peak_g_{version}'] = rdf[version]['peak']['g']

    numbers = {'drift': equilibration['drift'], 'drifting': equilibration['drifting']}
    for name, value in found.items():
        if value is not None:
            numbers[name], numbers[f'{name}_err'] = value[0], value[1]

    db.write(run['atoms'], **numbers, **keys, data={
        'rdf': {v: {'r': rdf[v]['r'], 'g': rdf[v]['g']} for v in ('strict', 'corrected')},
        'orientation': {k: orientation[k] for k in
                        ('z_edges', 'cos_edges', 'dipole', 'bonds', 'mean_dipole')},
        'msd': {k: {'lag': diffusion[k]['lag'], 'msd': diffusion[k]['msd'],
                    'reason': diffusion[k]['reason']} for k in ('first', 'rest')}})
    parprint('Summary row written.')

# -------------------------------------------------------------------------------------------------------------

def dry_run(metal):
    '''
    Lists the input of one metal without computing anything.
    '''

    traj_path, db_path = input_paths(metal)
    with Trajectory(str(traj_path)) as traj:
        n_frames = len(traj)
    rows = [row for row in connect(db_path).select(step='production', metal=metal)
            if row.natoms > 0]
    lengths = ', '.join(f'{row.prod_steps * row.timestep / 1000:g} ps' for row in rows)
    parprint(f'[dry-run] {metal}: {traj_path.name}, {n_frames} frames; '
             f'{db_path.name}, production rows: {lengths or "none"}')

def main():
    args = parse_args()
    metals = [args.metal] if args.metal else list(dict.fromkeys(args.compare))

    if args.dry_run:
        for metal in metals:
            dry_run(metal)
        return

    if args.compare:
        runs = [load_run(metal) for metal in metals]
        lengths = {round(float(run['time'][-1]), 3) for run in runs}
        if len(lengths) > 1:
            parprint(f'WARNING: the runs have different lengths ({sorted(lengths)} ps).')
        name = '_'.join(metals)
        paths = [plot_rdf(metals, [analyse_rdf(run) for run in runs], name),
                 plot_mean_orientation(metals, [analyse_orientation(run) for run in runs], name),
                 plot_msd(metals, [analyse_diffusion(run) for run in runs], name)]
    else:
        run = load_run(args.metal)
        equilibration = analyse_equilibration(run)
        rdf = analyse_rdf(run)
        orientation = analyse_orientation(run)
        diffusion = analyse_diffusion(run)

        report(run, equilibration, rdf, orientation, diffusion)
        parprint()
        write_summary(run, equilibration, rdf, orientation, diffusion)
        paths = [plot_equilibration(run, equilibration),
                 plot_rdf(metals, [rdf], args.metal),
                 plot_orientation(args.metal, orientation),
                 plot_msd(metals, [diffusion], args.metal)]

    for path in paths:
        parprint(f'Plot: {path}')

if __name__ == '__main__':
    main()
