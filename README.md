# Solid–Liquid Catalytic Interface Pipeline

A DFT workflow built with [ASE](https://ase-lib.org) and [GPAW](https://gpaw.readthedocs.io) to study how small molecules adsorb and diffuse on FCC metal surfaces, with a water layer on the catalyst as the final step.

> **Status: work in progress.** All stages run for Al and Cu with coarse test settings, using C as the adsorbate for adsorption and diffusion, and CO for minima hopping and vibrations. The numbers are not converged and should not be cited.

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
| Band structure, DOS and d-band centre (bulk and surface atom) | `bands_dos.py` | Working (Al, Cu), coarse slab |
| TIP3P water layer with Langevin MD | `water_md.py` | Working (Al, Cu), short (10 ps) |

The full scope covers Al, Ni, Cu, Pd, Ag, Pt and Au with C, N and O adsorbates, and CO for the molecular steps.

## Method

- PBE, plane-wave cutoff 550 eV, Fermi-Dirac smearing 0.1 eV
- Bulk k-points 8×8×8; slab k-points 4×4×1
- 2×2 fcc(111) slab, 2 layers, 10 Å vacuum; the vacancy step uses 3 layers with the bottom layer fixed
- Vacancy formation energy: E_vac = E(slab with vacancy) + E(bulk, per atom) − E(clean slab), with both slabs relaxed in the same way
- Minima hopping: CO starts on the top site of a frozen slab; Hookean springs act only if the C–O bond stretches beyond 1.4 Å or C rises more than 3 Å above the surface. The search starts at 1000 K and is limited to 5 steps in the test settings
- Vibrations: each CO minimum is relaxed further to 0.01 eV/Å, then C and O are displaced by ±0.01 Å along x, y and z to build the Hessian by finite differences; the metal stays frozen. An imaginary mode marks a structure that is not a true minimum
- Bands and DOS: one ground state, then fixed-density calculations along Γ–X–W–K–Γ–L for the bands and on a dense grid for the DOS (24×24×24 for the bulk, 8×8×1 for the slab, 0.3 eV smoothing). The d-band centre is the average energy of the d states of one atom between −15 and 5 eV from the Fermi level
- Water layer: classical MD, no DFT. 60 rigid TIP3P molecules on a frozen 6×6×2 slab at 300 K (Langevin thermostat, 2 fs steps, 5 ps equilibration, 10 ps production). The metal–water force is a Lennard-Jones term with the metal parameters of Heinz et al., *J. Phys. Chem. C* 112, 17281 (2008), combined with the TIP3P oxygen values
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
bash launch.sh bands   # band structure, DOS and d-band centre (needs only bulk)
bash launch.sh water   # water layer MD (needs only bulk)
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

## Test results for bands and DOS

Energies are relative to the Fermi level.

| Metal | Electrons below 0 (expected) | Lowest band (eV) | DOS at the Fermi level (states/eV per atom) | d-band centre, bulk (eV) | d-band centre, surface atom (eV) |
|---|---|---|---|---|---|
| Al | 2.99 (3) | −11.13 | 0.43 | no d states | no d states |
| Cu | 10.98 (11) | −9.17 | 0.29 | −2.73 | −2.70 |

![Band structure and DOS of Cu](figures/bands_dos_Cu.png)

![Band structure and DOS of Al](figures/bands_dos_Al.png)

## Test results for the water layer

| Metal | Mean temperature (K) | Energy per molecule (eV) | First density peak (Å) | Molecules in the first layer | First layer per Å² |
|---|---|---|---|---|---|
| Al(111) | 298 | −0.464 | 2.88 | 27.2 | 0.107 |
| Cu(111) | 302 | −0.470 | 2.62 | 22.7 | 0.110 |

Heights are those of the O atoms above the top metal layer, in slices of 0.25 Å; the first layer is everything below 4 Å. The Al cell is larger, so compare the values per Å²: the two metals are nearly the same.

![Water density above Cu(111)](figures/water_profile_Cu.png)

![Water density above Al(111)](figures/water_profile_Al.png)

## Known issues

- The surface d-band centre comes from the unrelaxed 2-layer slab, and its small shift from the bulk value (0.03 eV) has not been tested against slab thickness.
- The water results come from one 10 ps run per metal, with no error estimate. The model has no chemistry: water cannot dissociate or bond to the metal, and the oxide layer that forms on real Al is missing.
- On Al(111), C moves below the surface during the diffusion scan, so the last point is a subsurface site about 0.65 eV lower than the starting fcc site. The Al scan is therefore not a surface diffusion barrier. The Al NEB instead follows the surface → subsurface path (barrier about 0.03 eV with coarse settings: 2-layer slab, 3 images).
- The subsurface vacancy energies (Al 0.87 eV, Cu 0.54 eV) are test values. In the 2×2 cell one atom in four of the subsurface layer is missing, and the slab has only 3 layers. They still need convergence tests with cell size, slab thickness and k-points, so the Al/Cu ordering should not be interpreted yet.
- The minima hopping searches are short. On Al(111) every hop returned to the top site, and on Cu(111) no fcc minimum was found, so other sites are untested rather than ruled out.
- The Cu(111) bridge site was accepted by minima hopping at a force limit of 0.05 eV/Å, but in the tighter relaxation (0.01 eV/Å) CO slid off the bridge towards the hcp hollow. That run was stopped before it converged. The bridge energy above is the minima hopping value and does not belong to a true minimum.
- PBE places CO in the hollow site on Cu(111), while experiments find it on top. This is a known error of PBE for CO on metals, so the calculated site order should not be read as a prediction.
- At the top sites the two softest CO modes are only 17 and 29 cm⁻¹ on Al(111), and 17 and 28 cm⁻¹ on Cu(111). Modes this soft are sensitive to numerical noise, so the absence of imaginary modes there needs confirming with tighter settings.
