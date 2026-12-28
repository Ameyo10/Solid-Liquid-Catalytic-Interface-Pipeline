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
