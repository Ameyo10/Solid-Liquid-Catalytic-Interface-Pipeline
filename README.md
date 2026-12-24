# Solid–Liquid Catalytic Interface Pipeline

A DFT workflow built with [ASE](https://ase-lib.org) and [GPAW](https://gpaw.readthedocs.io) to study how small molecules adsorb and diffuse on FCC metal surfaces, with a water layer on the catalyst as the final step.

> **Status: work in progress.** The first stages run for C on Al(111) and Cu(111) with coarse test settings. The numbers are not converged and should not be cited.

## Progress

| Stage | Script | Status |
|---|---|---|
| Bulk relaxation, equation of state, stress-tensor cross-check | `bulk_eos.py` | Working (Al, Cu) |
| Clean-slab and isolated-atom references | `references.py` | Working |
| Adsorption energies at fcc and hcp sites | `adsorption.py` | Working |
| Constrained 1-D diffusion scan (fcc → hcp → fcc) | `diffusion_scan.py` | Working, see known issues |
| Climbing-image NEB with IDPP interpolation | `diffusion_neb.py` | Working, coarse (3 images) |
| Subsurface vacancy formation energy (bare metal) | `vacancy.py` | Working (Al, Cu), coarse |
| Minima hopping for diatomic adsorbates | `minima_hoping.py` | Planned |
| Vibrational analysis | `vibrations.py` | Planned |
| Band structure and DOS | `bands_dos.py` | Planned |
| TIP3P water layer with Langevin MD | `water_md.py` | Planned |

The full scope covers Al, Ni, Cu, Pd, Ag, Pt and Au with C, N and O adsorbates.

## Method

- PBE, plane-wave cutoff 550 eV, Fermi-Dirac smearing 0.1 eV
- Bulk k-points 8×8×8; slab k-points 4×4×1
- 2×2 fcc(111) slab, 2 layers, 10 Å vacuum; the vacancy step uses 3 layers with the bottom layer fixed
- Vacancy formation energy: E_vac = E(slab with vacancy) + E(bulk, per atom) − E(clean slab), with both slabs relaxed in the same way
- Shared settings are in `settings.py`; `FAST = True` selects the coarse test settings

## Running

Requires Linux or WSL with MPI, and a Python environment with ASE and GPAW at `~/gpaw-env`. Adjust `NPROC` and `PHYSICAL_CORES` in `launch.sh` for your machine.

```bash
bash launch.sh bulk    # lattice constants and bulk moduli
bash launch.sh refs    # reference energies
bash launch.sh ads     # adsorption energies
bash launch.sh scan    # diffusion scan
bash launch.sh neb     # NEB barrier
bash launch.sh vac     # vacancy formation energy (needs only bulk)
```

Run the stages in this order. Add `--dry-run` to check the jobs without starting GPAW. Finished steps are stored in ASE databases, so a rerun skips them.

## Known issues

- On Al(111), C moves below the surface during the diffusion scan, so the last point is a subsurface site about 0.65 eV lower than the starting fcc site. The Al scan is therefore not a surface diffusion barrier. The Al NEB instead follows the surface → subsurface path (barrier about 0.03 eV with coarse settings: 2-layer slab, 3 images).
- The subsurface vacancy energies (Al 0.87 eV, Cu 0.54 eV) are test values. In the 2×2 cell one atom in four of the subsurface layer is missing, and the slab has only 3 layers. They still need convergence tests with cell size, slab thickness and k-points, so the Al/Cu ordering should not be interpreted yet.
