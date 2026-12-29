"""
This python file is to be imported by other files and contains only the parameters and settings that are to be shared across the project.
This file consists of the Paths, Scope and Numerical Settings, that are to be used by the other files
"""

from pathlib import Path

#---------------------------------------------------------------------------
#  Paths 
# --------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / 'results'
LOG_DIR = PROJECT_DIR / 'logs'
TRAJ_DIR = PROJECT_DIR / 'traj'
FIG_DIR = PROJECT_DIR / 'figures'            # plots, tracked by git

ADS_REF_DB = PROJECT_DIR / 'legacy' / 'ads.db'


# --------------------------------------------------------------------------
# Scope
# --------------------------------------------------------------------------

FCC_METALS = ['Al',  'Ni', 'Cu', 'Pd', 'Ag', 'Pt', 'Au']
ADSORBATES = ['C', 'N', 'O']
VALIDATION_METALS = ['Al', 'Cu']
VALIDATION_ADS = ['C']

# --------------------------------------------------------------------------
# Numerical settings (cheap on purpose -- learning phase)
# --------------------------------------------------------------------------
ECUT = 550                                  # plane-wave cutoff, eV
SMEARING = 0.1                              # Fermi-Dirac width, eV
SLAB_SIZE = (2, 2, 2)                       # 2x2 surface cell, 2 layers
VACUUM = 10.0                               # Angstrom
SLAB_KPTS = {'size': (4, 4, 1), 'gamma': True}
ATOM_BOX = 12.0                             # isolated-atom box, Angstrom
INITIAL_MAGMOMS = {'Ni': 0.6}               # metals that need spin polarisation
ADS_HEIGHT = 1.0
ADS_SITES = ['fcc', 'hcp']
FAST = True
FMAX = 0.05 if FAST else 0.01                                 # eV/Angstrom
OPT_STEPS = 200
XC = 'PBE'

BULK_KPTS = (8, 8, 8)
EOS_POINTS = 7                              # number of volumes
EOS_STRAIN = 0.02                           # fractional change in lattice constant

SCAN_POINTS = 5 if FAST else 15
NEB_IMAGES      = 3 if FAST else 5      # interior images (beads), endpoints not counted
NEB_FMAX        = 0.1 if FAST else 0.05 # stage 2, climbing image
NEB_FMAX_ROUGH  = 0.3                   # stage 1, plain band
VACANCY_SLAB_SIZE = (2, 2, 3) if FAST else (3, 3, 4)

MIN_HOP_T0 = 1000                           # in Kelvin
MIN_HOP_FMAX = 0.05                         # maximum force difference for the run to converge (in eV)
MIN_HOP_E_DIFF0 = 1.0                       # initial acceptance window (in eV)
MIN_HOP_MIN = 2.0                           # MD stop criterion
BOND_LIMIT = 1.4                            # in angstrom
BOND_MAX_HEIGHT = 3.0                       # in angstrom
K_BOND = 10
K_PLANE = 5
MIN_HOP_TOTAL_STEPS = 5 if FAST else 10   
SEED = 72  

VIB_FMAX = 0.01
VIB_DELTA = 0.01
VIB_SITES = ['top', 'bridge', 'hcp', 'fcc']
VIB_NFREE = 2
VIB_METHOD = 'frederiksen'

# Band structure and DOS (bands_dos.py). 'bulk' = 1-atom crystal, 'surface' = clean slab
BAND_PATH = 'GXWKGL'                        # route through the Brillouin zone (G = Gamma)
BAND_POINTS = 60                            # k-points along the route
DOS_KPTS = {'bulk': (24, 24, 24), 'surface': (8, 8, 1)}
DOS_NBANDS = {'bulk': 16, 'surface': 12}    # bands per atom
DOS_CONV_BANDS = {'bulk': 12, 'surface': 10}    # bands per atom that must be accurate
DOS_WIDTH = 0.3                             # smoothing of the DOS, eV (0.1 only shows k-point noise)
DOS_RANGE = (-15.0, 5.0)                    # energy window from the Fermi level, eV
DOS_POINTS = 2001                           # energies in the window
# s, p and d electrons per atom: what the bulk DOS must contain below the Fermi level
VALENCE_ELECTRONS = {'Al': 3, 'Ni': 10, 'Cu': 11, 'Pd': 10, 'Ag': 11, 'Pt': 10, 'Au': 11}

# Water layer with Langevin MD (water_md.py)
WATER_SLAB_SIZE = (6, 6, 2)                 # wide metal slab, the second number must be even
WATER_LAYERS = 3                            # layers of molecules at the start
WATER_SPACING = 3.0                         # smallest sideways distance at the start, Angstrom
WATER_GAP = 3.0                             # metal to first water layer at the start, Angstrom
WATER_VACUUM = 15.0                         # empty space above the water, Angstrom
WATER_DENSITY = 0.0334                      # molecules per cubic Angstrom (1 g/cm^3)
WATER_RC = 6.5                              # cutoff, below half the shortest cell side, Angstrom
WATER_FIRST_LAYER = 4.0                     # O atoms below this height are the first layer, Angstrom
WATER_BIN = 0.25                            # slice thickness of the density profile, Angstrom
MD_TEMP = 300                               # Kelvin
MD_TIMESTEP = 2                             # fs
MD_FRICTION = 0.002                         # thermostat strength, 1/fs
MD_EQUIL_STEPS = 10000                      # 20 ps, not used for the results
MD_PROD_STEPS = 50000                       # 100 ps
MD_RECORD = 10                              # record a frame every this many steps
# Lennard-Jones r0 (Angstrom) and strength (kcal/mol) of the metals,
# Heinz et al., J. Phys. Chem. C 112, 17281 (2008), 12-6 form
METAL_LJ = {'Al': (2.925, 4.02), 'Ni': (2.552, 5.65), 'Cu': (2.616, 4.72),
            'Pd': (2.819, 6.15), 'Ag': (2.955, 4.56), 'Pt': (2.845, 7.80),
            'Au': (2.951, 5.29)}

# Post-processing of the water MD (md_analysis.py)
MDA_BLOCKS = 5                              # blocks for the error of every average
MDA_RDF_BIN = 0.1                           # width of the distance bins of g(r), Angstrom
MDA_RDF_SLAB = 0.5                          # strict g(r): centres this close to the middle of the film, Angstrom
MDA_COS_BINS = 20                           # bins for cos(theta) between -1 and 1
MDA_MSD_START = 2.0                         # the MSD fit starts here, after the fast first motion, ps

# Animations (animations.py)
ANIM_FRAMES = 200                           # at most this many frames; longer runs skip frames
ANIM_FPS = 20                               # frames per second of the MP4 (the GIF has half)
ANIM_GIF_WIDTH = 800                        # pixels
ANIM_VIB_AMPLITUDE = 0.35                   # largest swing shown for a vibration, Angstrom (exaggerated)
