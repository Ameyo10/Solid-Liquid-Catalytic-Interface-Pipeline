'''
Animations (GIF and MP4) and a plot for four stages of the project: water, diffusion, hopping and vibrations.

It runs no new calculation. Every animation shows the atoms next to the result, and
is made from the trajectories in traj/ and the databases in results/:

water           - the water layer on the metal, with temperature and energy
diffusion       - C along the NEB path, with the energy barrier
hopping         - the minima hopping search of CO, with the energy
vibrations      - the six vibrations of CO at every site, with the frequencies
'''

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')       # draw to a file, no window needed
import matplotlib.pyplot as plt #noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation #noqa: E402
from matplotlib.collections import EllipseCollection #noqa: E402
import numpy as np #noqa: E402

from ase.data import atomic_numbers, covalent_radii #noqa: E402
from ase.db import connect #noqa: E402
from ase.geometry import find_mic #noqa: E402
from ase.io import read #noqa: E402
from ase.parallel import parprint #noqa: E402
from ase.utils.forcecurve import fit_images #noqa: E402
from ase.vibrations import Vibrations #noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402
from minima_hopping import describe #noqa: E402

BLUE, ORANGE, GREY = '#257de0', '#f47230', '#666666'
ATOM_COLOURS = {'H': '#ffffff', 'C': '#404040', 'O': '#e03c31',
                'Al': '#b8bcc4', 'Ni': '#7fb58a', 'Cu': '#d08a4e', 'Pd': '#6f9fb0',
                'Ag': '#c9ccd1', 'Pt': '#a9a9bd', 'Au': '#e6c13c'}

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument('stage', choices= [*STAGES, 'all'])
    p.add_argument('metals', nargs='*', metavar= 'metal',
                   help= 'default: VALIDATION_METALS in settings.py')
    p.add_argument('--dry-run', action= 'store_true',
                   help= 'only check that the input files are there')
    args = p.parse_args()

    for metal in args.metals:       # argparse can't check a list that may be empty
        if metal not in s.FCC_METALS:
            p.error(f'unknown metal {metal!r} (choose from {", ".join(s.FCC_METALS)})')
    args.metals = args.metals or s.VALIDATION_METALS
    return args

# -------------------------------------------------------------------------------------------------------------
# Drawing atoms
# -------------------------------------------------------------------------------------------------------------

class AtomView:
    '''
    Draws atoms as circles, looking along one direction. Atoms closer to the viewer
    cover the ones behind them.

    ax                      - matplotlib axes to draw in
    symbols                 - element of every atom
    right, up               - the two directions that become the x and y axis of the
                              picture, as vectors of length 1
    n_front                 - the last n atoms are always drawn in front, so that the
                              metal can't hide them
    '''

    def __init__(self, ax, symbols, right, up, n_front=0):
        self.right, self.up = np.array(right, float), np.array(up, float)
        self.towards = np.cross(self.right, self.up)        # points at the viewer
        self.n_front = n_front
        self.colours = np.array([matplotlib.colors.to_rgba(ATOM_COLOURS[x]) for x in symbols])
        self.sizes = 1.8 * np.array([covalent_radii[atomic_numbers[x]] for x in symbols])
        self.circles = EllipseCollection(self.sizes, self.sizes, np.zeros(len(symbols)),
                                         units='xy', offsets=np.zeros((len(symbols), 2)),
                                         offset_transform=ax.transData,
                                         edgecolors='#333333', linewidths=0.6)
        ax.add_collection(self.circles)
        ax.set_aspect('equal')

    def update(self, positions):
        '''
        Moves the circles to new positions, shape (atoms, 3).
        '''

        depth = positions @ self.towards
        if self.n_front:
            depth[-self.n_front:] += 1000
        order = np.argsort(depth)       # far atoms first
        flat = np.column_stack([positions @ self.right, positions @ self.up])
        self.circles.set_offsets(flat[order])
        self.circles.set_facecolor(self.colours[order])
        self.circles.set_widths(self.sizes[order])
        self.circles.set_heights(self.sizes[order])

def tile_metal(atoms):
    '''
    Copies the metal atoms of a small cell to its neighbours, so that the picture shows
    a surface and not only 8 atoms. The adsorbate is left out: it is drawn once.

    atoms                   - slab with adsorbate (tag 0)

    Returns symbols and positions of the 3 x 3 copies, with the original in the middle.
    '''

    metal = atoms[atoms.get_tags() != 0]
    metal.set_constraint()
    tiled = metal.repeat((3, 3, 1))
    tiled.positions -= atoms.cell[0] + atoms.cell[1]
    return list(tiled.symbols), tiled.positions

def adsorbate_path(frames):
    '''
    Positions of the adsorbate in every frame, moved into the middle cell. A molecule
    is kept in one piece.

    frames                  - list of atoms

    Returns symbols and positions, shape (frames, adsorbate atoms, 3).
    '''

    indices = np.where(frames[0].get_tags() == 0)[0]
    path = []
    for atoms in frames:
        first = atoms.positions[indices[0]]
        inside = atoms.cell.scaled_positions(first[None])[0]
        inside[:2] %= 1
        start = inside @ atoms.cell
        path.append([start + find_mic(atoms.positions[i] - first, atoms.cell, atoms.pbc)[0]
                     for i in indices])
    return [frames[0].symbols[i] for i in indices], np.array(path)

def slab_views(axes, frames):
    '''
    Prepares a side view and a top view of a small slab with its adsorbate. In the side
    view the adsorbate is always drawn in front.

    axes                    - two matplotlib axes
    frames                  - list of atoms

    Returns a function that draws the atoms at the positions it is given, and these
    positions for every frame, shape (frames, atoms, 3), the adsorbate last.
    '''

    atoms = frames[0]
    metal_symbols, _ = tile_metal(atoms)
    symbols, adsorbate = adsorbate_path(frames)
    metal = np.array([tile_metal(frame)[1] for frame in frames])
    top = atoms.positions[atoms.get_tags() != 0, 2].max()
    path = np.concatenate([metal, adsorbate], axis=1) - [0, 0, top]

    side = AtomView(axes[0], metal_symbols + symbols, right=(1, 0, 0), up=(0, 0, 1),
                    n_front=len(symbols))
    above = AtomView(axes[1], metal_symbols + symbols, right=(1, 0, 0), up=(0, 1, 0))

    corners = np.array([[0, 0, 0], atoms.cell[0], atoms.cell[1], atoms.cell[0] + atoms.cell[1]])
    x, y = corners[:, 0], corners[:, 1]
    axes[0].set_xlim(x.min() - 1.5, x.max() + 1.5)
    axes[0].set_ylim(path[..., 2].min() - 1.8, max(path[..., 2].max(), 2) + 1.5)
    axes[1].set_xlim(x.min() - 1.5, x.max() + 1.5)
    axes[1].set_ylim(y.min() - 1.5, y.max() + 1.5)
    outline = corners[[0, 1, 3, 2, 0]]
    axes[1].plot(outline[:, 0], outline[:, 1], color=GREY, lw=1, ls=':', zorder=3)

    for ax, title in zip(axes, ['From the side', 'From above']):
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    def draw(positions):
        side.update(positions)
        above.update(positions)

    return draw, path

# -------------------------------------------------------------------------------------------------------------
# Saving
# -------------------------------------------------------------------------------------------------------------

def tidy(ax, title, xlabel, ylabel):
    '''
    The same look for every graph.
    '''

    ax.set_title(title, loc='left', fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[['top', 'right']].set_visible(False)

def save_plot(fig, name):
    '''
    Saves a still picture in figures/.
    '''

    s.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = s.FIG_DIR / f'{name}.png'
    fig.savefig(path, dpi=200)
    plt.close(fig)
    parprint(f'Plot: {path}')

def save_animation(fig, draw_frame, n_frames, name):
    '''
    Saves an animation as MP4 and GIF in figures/.

    fig                     - the figure
    draw_frame              - function that draws frame number i
    n_frames                - number of frames
    name                    - file name without ending
    '''

    s.FIG_DIR.mkdir(parents=True, exist_ok=True)
    mp4, gif = s.FIG_DIR / f'{name}.mp4', s.FIG_DIR / f'{name}.gif'

    draw_frame(0)
    fig.canvas.draw()
    fig.set_layout_engine('none')       # keep the layout fixed, otherwise the picture shakes

    # H.264 needs an even number of pixels, and yuv420p plays everywhere.
    writer = FFMpegWriter(fps=s.ANIM_FPS, codec='libx264', extra_args=[
        '-pix_fmt', 'yuv420p', '-crf', '20', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2'])
    FuncAnimation(fig, draw_frame, frames=n_frames).save(mp4, writer=writer, dpi=150)
    plt.close(fig)

    # The GIF is made from the MP4, with its own table of 256 colours.
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(mp4), '-vf',
                    f'fps={s.ANIM_FPS // 2},scale={s.ANIM_GIF_WIDTH}:-1:flags=lanczos,'
                    'split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none',
                    str(gif)], check=True)

    for path in (mp4, gif):
        parprint(f'Animation: {path} ({path.stat().st_size / 1e6:.1f} MB)')

def pick_frames(n):
    '''
    Numbers of the frames to show: all of them, or s.ANIM_FRAMES spread evenly.
    '''

    return np.unique(np.linspace(0, n - 1, min(n, s.ANIM_FRAMES)).astype(int))

def need(path, script):
    '''
    Returns the path, or stops with the name of the script that makes the file.
    '''

    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run {script}')
    return path

# -------------------------------------------------------------------------------------------------------------
# Water
# -------------------------------------------------------------------------------------------------------------

def load_water(metal):
    '''
    Reads the production run of the water layer.

    metal                   - name of the metal

    Returns the frames and the database row of the run.
    '''

    path = need(s.TRAJ_DIR / f'water_{metal}_production.traj', f'water_md.py {metal}')
    frames = read(path, index=':')

    db = connect(need(h.result_db_path('water', metal), f'water_md.py {metal}'))
    for row in db.select(step='production', metal=metal):
        if row.natoms > 0 and np.allclose(row.positions, frames[-1].positions, atol=1e-6):
            return frames, row
    raise LookupError(f'no finished production row belongs to {path}: '
                      f'water_md.py {metal} is still running or was stopped')

def animate_water(metal):
    '''
    The water layer from the side, next to its temperature and energy, and a still
    picture of the last frame from the side and from above.

    metal                   - name of the metal
    '''

    frames, row = load_water(metal)
    length = row.prod_steps * row.timestep / 1000       # ps
    n_metal = int(sum(frames[0].symbols == metal))
    n_water = (len(frames[0]) - n_metal) // 3
    symbols = list(frames[0].symbols)
    lx, ly = frames[0].cell.lengths()[:2]
    top = frames[0].positions[:n_metal, 2].max()

    def wrapped(atoms):
        # Molecules that left through a side come back in through the other one.
        positions = atoms.positions - [0, 0, top]
        o = positions[n_metal::3, :2]
        shift = np.floor(o / [lx, ly]) * [lx, ly]
        positions[n_metal:, :2] -= np.repeat(shift, 3, axis=0)
        return positions

    time = np.linspace(0, length, len(frames))
    temperature = [atoms.get_temperature() for atoms in frames]
    energy = [atoms.get_potential_energy() / n_water for atoms in frames]
    shown = pick_frames(len(frames))
    highest = max(atoms.positions[n_metal:, 2].max() for atoms in frames) - top

    def prepare(ax, title, right, up, limits):
        view = AtomView(ax, symbols, right, up)
        ax.set_xlim(-1.5, lx + 1.5)
        ax.set_ylim(*limits)
        ax.set_xticks([])
        tidy(ax, title, '', '')
        return view

    # Animation
    fig = plt.figure(figsize=(10, 5), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])
    ax = fig.add_subplot(grid[:, 0])
    view = prepare(ax, '', (1, 0, 0), (0, 0, 1), (-4, highest + 1))
    ax.set_ylabel('Height above the top metal layer (Å)')
    ax.axhline(s.WATER_FIRST_LAYER, color=GREY, lw=1, ls=':')

    lines = []
    for i, (values, label) in enumerate([(temperature, 'Temperature (K)'),
                                         (energy, 'Energy per molecule (eV)')]):
        graph = fig.add_subplot(grid[i, 1])
        graph.plot(time, values, color='#dddddd', lw=1)
        lines.append((graph.plot([], [], color=BLUE, lw=1.5)[0], np.array(values)))
        tidy(graph, '', 'Time (ps)' if i else '', label)

    def draw(i):
        frame = shown[i]
        view.update(wrapped(frames[frame]))
        ax.set_title(f'{n_water} water molecules on {metal}(111), {row.temp:g} K, '
                     f't = {time[frame]:.1f} ps', loc='left', fontsize=10)
        for line, values in lines:
            line.set_data(time[:frame + 1], values[:frame + 1])

    save_animation(fig, draw, len(shown), f'anim_water_{metal}')

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout='constrained')
    views = [prepare(axes[0], f'Water on {metal}(111) after {length:g} ps, from the side',
                     (1, 0, 0), (0, 0, 1), (-4, highest + 1)),
             prepare(axes[1], 'From above', (1, 0, 0), (0, 1, 0), (-1.5, ly + 1.5))]
    axes[0].set_ylabel('Height above the top metal layer (Å)')
    axes[1].set_yticks([])
    for v in views:
        v.update(wrapped(frames[-1]))
    save_plot(fig, f'water_snapshot_{metal}')

# -------------------------------------------------------------------------------------------------------------
# Diffusion of C
# -------------------------------------------------------------------------------------------------------------

def load_band(metal, ads):
    '''
    Reads the final NEB path.

    metal, ads              - names of the metal and the adsorbate

    Returns the images and the summary row of diffusion_neb.py.
    '''

    script = f'diffusion_neb.py {metal} {ads}'
    db = connect(need(h.result_db_path('neb', metal, ads), script))
    row = h.finished_row(db, metal=metal, ads=ads, step='summary')
    if row is None:
        raise LookupError(f'no summary row for {metal} {ads}: {script} not finished')

    # The file holds every step of the optimisation; the last images are the result.
    images = read(need(s.TRAJ_DIR / f'neb_{metal}_{ads}.traj', script), index=f'-{row.points}:')
    energies = np.array([atoms.get_potential_energy() for atoms in images])
    if not np.allclose(energies - energies[0], row.data['dE'], atol=1e-3):
        raise LookupError(f'neb_{metal}_{ads}.traj does not belong to the summary row')
    return images, row

def animate_diffusion(metal, ads=s.VALIDATION_ADS[0]):
    '''
    The adsorbate moving along the NEB path and back, next to the energy curve, and a
    still picture of the curve.

    metal, ads              - names of the metal and the adsorbate
    '''

    images, row = load_band(metal, ads)
    fit = fit_images(images)            # smooth curve through energies and forces

    def draw_curve(ax):
        ax.plot(fit.fit_path, fit.fit_energies, color=BLUE, lw=2)
        ax.plot(fit.path, fit.energies, 'o', color=BLUE, ms=8, mec='white', mew=1.5,
                label=f'{len(images)} calculated images')
        ax.axhline(0, color=GREY, lw=1, ls=':')
        ax.margins(y=0.15)
        ax.legend(frameon=False, fontsize=9, loc='best')
        tidy(ax, f'{ads} on {metal}(111): barrier {row.barrier:.2f} eV',
             'Distance along the path (Å)', 'Energy from the start (eV)')

    # Animation: there and back, with even steps along the path
    fig = plt.figure(figsize=(10, 5), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], height_ratios=[1, 1.2])
    views = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
    graph = fig.add_subplot(grid[:, 1])
    draw_atoms, path = slab_views(views, images)
    draw_curve(graph)
    marker, = graph.plot([], [], 'o', color=ORANGE, ms=13, mec='white', mew=2, zorder=5)
    fig.supxlabel('The motion between the calculated images is interpolated. '
                  f'From the side, {ads} is always drawn in front of the metal.',
                  fontsize=9, color=GREY)

    # adsorbate_path puts the adsorbate into the cell; undo jumps between images.
    for i in range(1, len(path)):
        step = find_mic(path[i] - path[i - 1], images[0].cell, images[0].pbc)[0]
        path[i] = path[i - 1] + step

    there = np.linspace(0, fit.path[-1], s.ANIM_FRAMES // 4)
    way = np.concatenate([there, there[::-1]])

    def draw(i):
        x = way[i]
        flat = path.reshape(len(path), -1)
        point = [np.interp(x, fit.path, column) for column in flat.T]
        draw_atoms(np.reshape(point, path.shape[1:]))
        marker.set_data([x], [np.interp(x, fit.fit_path, fit.fit_energies)])

    save_animation(fig, draw, len(way), f'anim_diffusion_{metal}_{ads}')

    # Plot
    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    draw_curve(ax)
    save_plot(fig, f'neb_barrier_{metal}_{ads}')

# -------------------------------------------------------------------------------------------------------------
# Minima hopping of CO
# -------------------------------------------------------------------------------------------------------------

def load_search(metal):
    '''
    Reads the whole search in the order it happened: relaxation, MD, relaxation, ...

    metal                   - name of the metal

    Returns a list of parts, each a tuple (kind, frames) with kind 'MD' or 'relaxation'.
    '''

    script = f'minima_hopping.py {metal}'
    db = connect(need(h.result_db_path('minhop', metal), script))
    if h.finished_row(db, metal=metal, step='summary') is None:
        raise LookupError(f'no summary row for {metal}: {script} not finished')

    folder = s.TRAJ_DIR / f'minhop_{metal}'
    parts = [('relaxation', read(need(folder / 'qn00000.traj', script), index=':'))]
    number = 1
    while (folder / f'qn{number:05d}.traj').exists():
        parts.append(('MD', read(folder / f'md{number:05d}.traj', index=':')))
        parts.append(('relaxation', read(folder / f'qn{number:05d}.traj', index=':')))
        number += 1
    return parts

def animate_hopping(metal):
    '''
    The search of CO for the best site, next to the energy, and a still picture of the
    energy with the site found after every relaxation.

    metal                   - name of the metal
    '''

    parts = load_search(metal)
    frames = [atoms for _, part in parts for atoms in part]
    energy = np.array([atoms.get_potential_energy() for atoms in frames])
    ends = np.cumsum([len(part) for _, part in parts])

    # Energies are compared with the best relaxed structure, not with a passing MD frame.
    found = [(end - 1, describe(part[-1])['site'])
             for (kind, part), end in zip(parts, ends) if kind == 'relaxation']
    energy -= min(energy[i] for i, _ in found)

    def draw_energy(ax):
        for (kind, _), end, start in zip(parts, ends, np.concatenate([[0], ends])):
            if kind == 'MD':
                ax.axvspan(start - 0.5, end - 0.5, color='#fdeee5', lw=0)
        ax.axvspan(np.nan, np.nan, facecolor='#fdeee5', edgecolor=ORANGE, lw=0.8, label='hot MD burst')
        ax.margins(x=0.02, y=0.18)
        tidy(ax, f'CO on {metal}(111): searching for the best site', 'Saved step of the search',
             'Energy above the best site (eV)')

    # Animation
    fig = plt.figure(figsize=(10, 5), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], height_ratios=[1, 1.1])
    views = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
    graph = fig.add_subplot(grid[:, 1])
    draw_atoms, path = slab_views(views, frames)
    draw_energy(graph)
    graph.plot(energy, color='#cccccc', lw=1)
    line, = graph.plot([], [], color=BLUE, lw=2)
    marker, = graph.plot([], [], 'o', color=ORANGE, ms=10, mec='white', mew=2, zorder=5)
    graph.legend(fontsize=9, loc='upper right', framealpha=1)
    status = fig.supxlabel(' ', fontsize=10)

    # Always show the relaxed structures, also when frames are skipped.
    shown = np.unique(np.concatenate([pick_frames(len(frames)), [i for i, _ in found]]))

    def draw(i):
        frame = shown[i]
        draw_atoms(path[frame])
        line.set_data(np.arange(frame + 1), energy[:frame + 1])
        marker.set_data([frame], [energy[frame]])
        kind = parts[int(np.searchsorted(ends, frame, side='right'))][0]
        sites = [site for step, site in found if step <= frame]
        text = 'hot MD burst' if kind == 'MD' else 'relaxation'
        status.set_text(f'Now: {text}.   Sites found so far: {", ".join(sites) or "none"}')

    save_animation(fig, draw, len(shown), f'anim_hopping_{metal}')

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    draw_energy(ax)
    ax.plot(energy, color=BLUE, lw=1.5)
    for step, site in found:
        ax.plot(step, energy[step], 'o', color=ORANGE, ms=8, mec='white', mew=1.5)
        ax.annotate(site, (step, energy[step]), xytext=(0, -8), textcoords='offset points',
                    ha='center', va='top', fontsize=9)
    ax.plot([], [], 'o', color=ORANGE, ms=8, mec='white', mew=1.5, label='relaxed structure')
    ax.legend(fontsize=9, loc='upper right', framealpha=1)
    save_plot(fig, f'hopping_{metal}')

# -------------------------------------------------------------------------------------------------------------
# Vibrations of CO
# -------------------------------------------------------------------------------------------------------------

def load_vibrations(metal):
    '''
    Reads the vibrations of CO at every site that was finished.

    metal                   - name of the metal

    Returns a list of dictionaries with site, atoms, frequencies (cm^-1, negative if
    imaginary) and modes (movement of every atom, shape (6, atoms, 3)).
    '''

    results = []
    for site in s.VIB_SITES:
        path = h.result_db_path('vibrations', metal, 'CO', site)
        row = None
        if path.exists():
            row = h.finished_row(connect(path), metal=metal, site=site, step='summary')
        if row is None:
            continue

        atoms = row.toatoms()
        co = sorted(int(atoms.symbols.search(x)[0]) for x in 'CO')
        cache = need(s.TRAJ_DIR / f'vib_{metal}_CO_{site}' / 'vib',
                     f'vibrations.py {metal} --site {site}')
        vib = Vibrations(atoms, indices=co, name=str(cache), delta=s.VIB_DELTA, nfree=s.VIB_NFREE)
        vib.read(method=s.VIB_METHOD)       # only reads the saved forces

        frequencies = np.array(row.data['frequencies'])
        if not np.allclose(abs(vib.get_frequencies(method=s.VIB_METHOD)), abs(frequencies), atol=0.5):
            raise LookupError(f'the saved forces in {cache} do not belong to the summary row')
        results.append({'site': site, 'atoms': atoms, 'frequencies': frequencies,
                        'modes': np.array([vib.get_mode(n) for n in range(6)])})

    if not results:
        raise FileNotFoundError(f'no finished vibrations for {metal}: '
                                f'run vibrations.py {metal} --site <site>')
    return results

def animate_vibrations(metal):
    '''
    One animation per site with the six vibrations of CO above their frequencies, and a
    still picture of the frequencies at all sites.

    metal                   - name of the metal
    '''

    results = load_vibrations(metal)

    for result in results:
        atoms, frequencies = result['atoms'], result['frequencies']
        metal_symbols, metal_positions = tile_metal(atoms)
        symbols, path = adsorbate_path([atoms])
        co = np.where(atoms.get_tags() == 0)[0]
        top = atoms.positions[atoms.get_tags() != 0, 2].max()
        centre = np.array([*path[0][0, :2], top])

        # Only the metal atoms around CO
        metal_positions = metal_positions - centre
        near = np.linalg.norm(metal_positions[:, :2], axis=1) < 4.5
        metal_symbols = [x for x, keep in zip(metal_symbols, near) if keep]
        metal_positions = metal_positions[near]
        still = path[0] - centre

        fig = plt.figure(figsize=(10, 5.5), layout='constrained')
        grid = fig.add_gridspec(2, 6, height_ratios=[2.2, 1])
        views = []
        for n in range(6):
            mode = result['modes'][n][co]
            mode = mode / np.linalg.norm(mode, axis=1).max() * s.ANIM_VIB_AMPLITUDE

            # Look from the side on which this vibration can be seen best: its main
            # sideways direction becomes the x axis of the picture.
            right = np.linalg.svd(mode[:, :2])[2][0]
            if np.linalg.norm(mode[:, :2]) < 0.1 * np.linalg.norm(mode):
                right = np.array([1.0, 0.0])
            ax = fig.add_subplot(grid[0, n])
            view = AtomView(ax, metal_symbols + symbols, (*right, 0), (0, 0, 1))
            ax.set_xlim(-2.6, 2.6)
            ax.set_ylim(-3.5, still[:, 2].max() + 1.3)
            ax.set_xticks([])
            ax.set_yticks([])
            name = 'C-O stretch\n' if n == int(np.argmax(frequencies)) else '\n'
            wave = f'{abs(frequencies[n]):.0f}{"i" if frequencies[n] < 0 else ""} cm⁻¹'
            ax.set_title(name + wave, fontsize=10)
            views.append((view, mode))

        graph = fig.add_subplot(grid[1, :])
        graph.vlines(frequencies, 0, 1, color=BLUE, lw=2.5)
        graph.set_ylim(0, 1.2)
        graph.set_xlim(min(0, frequencies.min()) - 40, frequencies.max() * 1.05)
        graph.set_yticks([])
        tidy(graph, '', 'Frequency (cm⁻¹)', '')
        fig.suptitle(f'CO on {metal}(111), {result["site"]} site. Movement exaggerated, '
                     'all modes shown at the same speed', fontsize=10)

        n_frames = 2 * s.ANIM_FPS       # one swing of 2 s, so that the GIF loops smoothly

        def draw(i, views=views, metal_positions=metal_positions, still=still):
            swing = np.sin(2 * np.pi * i / n_frames)
            for view, mode in views:
                view.update(np.concatenate([metal_positions, still + swing * mode]))

        save_animation(fig, draw, n_frames, f'anim_vibrations_{metal}_{result["site"]}')

    # Plot: one row of lines per site
    fig, axes = plt.subplots(len(results), 1, sharex=True, squeeze=False,
                             figsize=(8, 1 + 1.5 * len(results)), layout='constrained')
    for ax, result in zip(axes[:, 0], results):
        frequencies = result['frequencies']
        ax.vlines(frequencies, 0, 1, color=BLUE, lw=2.5)
        ax.annotate(f'C-O stretch {frequencies.max():.0f}', (frequencies.max(), 1),
                    xytext=(-6, 0), textcoords='offset points', ha='right', va='top', fontsize=9)
        ax.set_ylim(0, 1.2)
        ax.set_yticks([])
        tidy(ax, f'CO on {metal}(111), {result["site"]} site', '', '')
    axes[-1, 0].set_xlabel('Frequency (cm⁻¹)')
    save_plot(fig, f'vibrations_{metal}')

# -------------------------------------------------------------------------------------------------------------

# stage: (function that makes everything, function that only reads the input)
STAGES = {'water': (animate_water, load_water),
          'diffusion': (animate_diffusion, lambda metal: load_band(metal, s.VALIDATION_ADS[0])),
          'hopping': (animate_hopping, load_search),
          'vibrations': (animate_vibrations, load_vibrations)}

def main():
    args = parse_args()

    if shutil.which('ffmpeg') is None:
        raise SystemExit('ffmpeg is missing: sudo apt install ffmpeg')

    for stage in STAGES if args.stage == 'all' else [args.stage]:
        animate, load = STAGES[stage]
        for metal in args.metals:
            if args.dry_run:
                load(metal)
                parprint(f'[dry-run] {stage} {metal}: input files found')
            else:
                parprint(f'\n{stage}, {metal}')
                animate(metal)

if __name__ == '__main__':
    main()
