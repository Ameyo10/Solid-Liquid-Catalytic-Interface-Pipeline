# Solid–Liquid Catalytic Interface Pipeline

A DFT workflow built with [ASE](https://ase-lib.org) and [GPAW](https://gpaw.readthedocs.io) to study how small molecules adsorb and diffuse on FCC metal surfaces, with a water layer on the catalyst as the final step.

> **Status: work in progress.** The stages up to the vibrational analysis run for Al(111) and Cu(111) with coarse test settings, using C as the adsorbate for adsorption and diffusion, and CO for minima hopping and vibrations. The numbers are not converged and should not be cited.

## Progress

| Stage | Script | Status |
|---|---|---|
| Bulk relaxation, equation of state, stress-tensor cross-check | `bulk_eos.py` | Working (Al, Cu) |
| Clean-slab and isolated-atom references | `references.py` | Working |
| Adsorption energies at fcc and hcp sites | `adsorption.py` | Working |
| Constrained 1-D diffusion scan (fcc → hcp → fcc) | `diffusion_scan.py` | Working, see known issues |
| Climbing-image NEB with IDPP interpolation | `diffusion_neb.py` | Working, coarse (3 images) |
| Subsurface vacancy formation energy (bare metal) | `vacancy.py` | Working (Al, Cu), coarse |
| Minima hopping for CO, with bond-preserving springs | `minima_hopping.py` | Working (Al, Cu), short search |
| Vibrational analysis of the CO minima | `vibrations.py` | Working (Al top, Cu hcp and top), coarse; Cu bridge see known issues |
| Band structure and DOS | `bands_dos.py` | Planned |
| TIP3P water layer with Langevin MD | `water_md.py` | Planned |

The full scope covers Al, Ni, Cu, Pd, Ag, Pt and Au with C, N and O adsorbates, and CO for the molecular steps.

## Method

- PBE, plane-wave cutoff 550 eV, Fermi-Dirac smearing 0.1 eV
- Bulk k-points 8×8×8; slab k-points 4×4×1
- 2×2 fcc(111) slab, 2 layers, 10 Å vacuum; the vacancy step uses 3 layers with the bottom layer fixed
- Vacancy formation energy: E_vac = E(slab with vacancy) + E(bulk, per atom) − E(clean slab), with both slabs relaxed in the same way
- Minima hopping: CO starts on the top site of a frozen slab; Hookean springs act only if the C–O bond stretches beyond 1.4 Å or C rises more than 3 Å above the surface. The search starts at 1000 K and is limited to 5 steps in the test settings
- Vibrations: each CO minimum is relaxed further to 0.01 eV/Å, then C and O are displaced by ±0.01 Å along x, y and z to build the Hessian by finite differences; the metal stays frozen. An imaginary mode marks a structure that is not a true minimum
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
bash launch.sh hop     # minima hopping for CO (needs only bulk)
bash launch.sh vib     # vibrations at every CO site that hop found
```

Run the stages in this order. Add `--dry-run` to check the jobs without starting GPAW. Finished steps are stored in ASE databases, so a rerun skips them.

## Test results for CO

Test values from the coarse settings. Energies are relative to the most stable site found on the same metal.

| Metal | Site | ΔE (eV) | C–O length (Å) | C–O stretch (cm⁻¹) | Zero-point energy (eV) | Imaginary modes |
|---|---|---|---|---|---|---|
| Cu(111) | hcp | 0.000 | 1.179 | 1829 | 0.177 | 0 |
| Cu(111) | bridge | 0.073 | 1.172 | not a stable minimum | – | – |
| Cu(111) | top | 0.243 | 1.154 | 2019 | 0.183 | 0 |
| Al(111) | top | 0.000 | 1.156 | 1973 | 0.176 | 0 |

For CO on top of Cu(111), the experimental C–O stretch is about 2070–2080 cm⁻¹, so the calculated value is roughly 3% too low. The stretch falls and the bond lengthens from top to hcp, where C has more metal neighbours.

## Known issues

- On Al(111), C moves below the surface during the diffusion scan, so the last point is a subsurface site about 0.65 eV lower than the starting fcc site. The Al scan is therefore not a surface diffusion barrier. The Al NEB instead follows the surface → subsurface path (barrier about 0.03 eV with coarse settings: 2-layer slab, 3 images).
- The subsurface vacancy energies (Al 0.87 eV, Cu 0.54 eV) are test values. In the 2×2 cell one atom in four of the subsurface layer is missing, and the slab has only 3 layers. They still need convergence tests with cell size, slab thickness and k-points, so the Al/Cu ordering should not be interpreted yet.
- The minima hopping searches are short. On Al(111) every hop returned to the top site, and on Cu(111) no fcc minimum was found, so other sites are untested rather than ruled out.
- The Cu(111) bridge site was accepted by minima hopping at a force limit of 0.05 eV/Å, but in the tighter relaxation (0.01 eV/Å) CO slid off the bridge towards the hcp hollow. That run was stopped before it converged. The bridge energy above is the minima hopping value and does not belong to a true minimum.
- PBE places CO in the hollow site on Cu(111), while experiments find it on top. This is a known error of PBE for CO on metals, so the calculated site order should not be read as a prediction.
- At the top sites the two softest CO modes are only 17 and 29 cm⁻¹ on Al(111), and 17 and 28 cm⁻¹ on Cu(111). Modes this soft are sensitive to numerical noise, so the absence of imaginary modes there needs confirming with tighter settings.
