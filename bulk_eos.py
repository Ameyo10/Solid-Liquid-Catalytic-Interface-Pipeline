"""
This Python File builds bulk FCC metals (Al, Ni, Cu, Pd, Ag, Pt, Au);
Relax them with GPAW;
Fit an Equation of State to get the DFT Lattice Constant and Bulk Modulus.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings as s #noqa: E402
import helpers as h #noqa: E402

