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
| TIP3P water layer with Langevin MD | `water_md.py` | Working (Al, Cu), 100 ps; Cu not fully settled, see known issues |
| Analysis of the water MD: equilibration, O–O distances, orientation, diffusion | `md_analysis.py` | Working (Al, Cu) |
| Animations and plots of the finished runs | `animations.py` | Working (Al, Cu) |

The full scope covers Al, Ni, Cu, Pd, Ag, Pt and Au with C, N and O adsorbates, and CO for the molecular steps.

## Method

- PBE, plane-wave cutoff 550 eV, Fermi-Dirac smearing 0.1 eV
- Bulk k-points 8×8×8; slab k-points 4×4×1
- 2×2 fcc(111) slab, 2 layers, 10 Å vacuum; the vacancy step uses 3 layers with the bottom layer fixed
- Vacancy formation energy: E_vac = E(slab with vacancy) + E(bulk, per atom) − E(clean slab), with both slabs relaxed in the same way
- Minima hopping: CO starts on the top site of a frozen slab; Hookean springs act only if the C–O bond stretches beyond 1.4 Å or C rises more than 3 Å above the surface. The search starts at 1000 K and is limited to 5 steps in the test settings
- Vibrations: each CO minimum is relaxed further to 0.01 eV/Å, then C and O are displaced by ±0.01 Å along x, y and z to build the Hessian by finite differences; the metal stays frozen. An imaginary mode marks a structure that is not a true minimum
- Bands and DOS: one ground state, then fixed-density calculations along Γ–X–W–K–Γ–L for the bands and on a dense grid for the DOS (24×24×24 for the bulk, 8×8×1 for the slab, 0.3 eV smoothing). The d-band centre is the average energy of the d states of one atom between −15 and 5 eV from the Fermi level
- Water layer: classical MD, no DFT. 60 rigid TIP3P molecules on a frozen 6×6×2 slab at 300 K (Langevin thermostat with friction 0.002 fs⁻¹, 2 fs steps, 20 ps equilibration, 100 ps production). The metal–water force is a Lennard-Jones term with the metal parameters of Heinz et al., *J. Phys. Chem. C* 112, 17281 (2008), combined with the TIP3P oxygen values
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

The last two scripts only read finished results, so they run directly, in a few minutes. `animations.py` needs `ffmpeg`.

```bash
python md_analysis.py Cu                # analyse the water on one metal
python md_analysis.py --compare Al Cu   # both metals in the same plots
python animations.py all                # or: water, diffusion, hopping, vibrations
```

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

One 100 ps run per metal, analysed with `md_analysis.py`. The errors come from splitting the run into 5 blocks.

| | Al(111) | Cu(111) |
|---|---|---|
| Mean temperature (K) | 299.5 ± 1.7 | 298.0 ± 1.2 |
| Energy per molecule (eV) | −0.4676 ± 0.0007 | −0.481 ± 0.003, still falling |
| First density peak above the metal (Å) | 2.88 | 2.62 |
| Molecules in the first layer | 28.4 | 23.6 |
| First layer per Å² | 0.112 | 0.114 |
| First O–O peak, position (Å) | 2.784 ± 0.001 | 2.784 ± 0.002 |
| First O–O peak, height | 2.87 ± 0.03 | 2.82 ± 0.02 |
| Mean dipole cos θ, first layer | 0.057 ± 0.002 | 0.067 ± 0.002 |
| Mean dipole cos θ, above it | −0.028 ± 0.004 | −0.019 ± 0.004 |
| Sideways D, first layer (10⁻⁵ cm²/s) | not reported | not reported |
| Sideways D, above it (10⁻⁵ cm²/s) | 3.4 ± 0.4 | 2.6 ± 0.3 |

- **Layers:** heights are those of the O atoms above the top metal layer, in slices of 0.25 Å; the first layer is everything below 4 Å. The Al cell is larger, so compare the values per Å²: the two metals are nearly the same.
- **O–O distances:** g(r) is corrected for the uneven density of the thin film, which is an approximation. Published values for bulk TIP3P water are 2.77 Å ([Izadi et al. 2014](https://arxiv.org/abs/1408.1679)) and a height of 2.62 ([Wade et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6175054/)).
- **Orientation:** cos θ is 1 when the dipole points away from the metal and 0 when there is no preference. All mean values are close to 0.
- **Diffusion:** in the first layer the mean square displacement does not grow linearly with time, so no D is given. These molecules move much less than those above. For bulk TIP3P the published D is 5.19 ([Mahoney and Jorgensen 2001](https://doi.org/10.1063/1.1329346)). It is not directly comparable, because the thermostat slows the molecules here.

![Water density above Cu(111)](figures/water_profile_Cu.png)

![Water density above Al(111)](figures/water_profile_Al.png)

![O-O distances in the water on Al and Cu](figures/md_rdf_Al_Cu.png)

![Sideways motion of the water on Al and Cu](figures/md_msd_Al_Cu.png)

More plots are in `figures/`: `md_equilibration_*` (temperature and energy over time) and `md_orientation_*` (direction of the molecules at every height).

## Animations

Made by `animations.py` from the finished runs. Each GIF also has a sharper MP4 with the same name in `figures/`.

**Water on Cu(111), 100 ps** (also [on Al(111)](figures/anim_water_Al.gif))

![Water on Cu(111)](figures/anim_water_Cu.gif)

**C moving along the NEB path on Cu(111)** (also [on Al(111)](figures/anim_diffusion_Al_C.gif)). Only 5 images are calculated; the motion between them is interpolated.

![C diffusion on Cu(111)](figures/anim_diffusion_Cu_C.gif)

**Minima hopping of CO on Cu(111)** (also [on Al(111)](figures/anim_hopping_Al.gif))

![Minima hopping of CO on Cu(111)](figures/anim_hopping_Cu.gif)

**Vibrations of CO on the top site of Cu(111)** (also [Cu hcp](figures/anim_vibrations_Cu_hcp.gif) and [Al top](figures/anim_vibrations_Al_top.gif)). The movement is exaggerated.

![Vibrations of CO on Cu(111)](figures/anim_vibrations_Cu_top.gif)

## Known issues

- The surface d-band centre comes from the unrelaxed 2-layer slab, and its small shift from the bulk value (0.03 eV) has not been tested against slab thickness.
- The water on Cu(111) is not fully settled: over the 100 ps the energy per molecule falls by about 0.015 eV, while the film moves slightly closer to the metal. The Cu averages are therefore provisional. On Al(111) there is no such drift.
- The water results come from one run per metal, with 60 molecules and a short force cutoff (6.5 Å). The errors describe the scatter within that run, not the difference between independent runs, so the difference in D between Al and Cu should not be interpreted.
- The Langevin thermostat slows diffusion down. In a test on bulk TIP3P water, the analysis gave D = 3.3 × 10⁻⁵ cm²/s with the friction used here and 4.4 with a four times weaker one.
- The values of D include the sliding of the whole water film over the frozen metal, up to 8.5 Å on Al(111) and 2.0 Å on Cu(111). Without this common motion, D above the first layer falls from 3.4 to 2.7 on Al(111) and from 2.6 to 2.1 on Cu(111) (10⁻⁵ cm²/s, errors about 0.3). `md_analysis.py` does not remove it yet.
- The water model has no chemistry: water cannot dissociate or bond to the metal, and the oxide layer that forms on real Al is missing. The metal carries no charges and no image effects, so the orientation of the water is a property of this model, not a real metal–water effect.
- On Al(111), C moves below the surface during the diffusion scan, so the last point is a subsurface site about 0.65 eV lower than the starting fcc site. The Al scan is therefore not a surface diffusion barrier. The Al NEB instead follows the surface → subsurface path (barrier about 0.03 eV with coarse settings: 2-layer slab, 3 images). Along this path the whole top Al layer also slides by 1.62 Å, about the distance between neighbouring hollow sites, so the barrier does not describe C moving alone. The thin slab is a likely cause; this needs a repeat with more layers.
- The subsurface vacancy energies (Al 0.87 eV, Cu 0.54 eV) are test values. In the 2×2 cell one atom in four of the subsurface layer is missing, and the slab has only 3 layers. They still need convergence tests with cell size, slab thickness and k-points, so the Al/Cu ordering should not be interpreted yet.
- The minima hopping searches are short. On Al(111) every hop returned to the top site, and on Cu(111) no fcc minimum was found, so other sites are untested rather than ruled out.
- The Cu(111) bridge site was accepted by minima hopping at a force limit of 0.05 eV/Å, but in the tighter relaxation (0.01 eV/Å) CO slid off the bridge towards the hcp hollow. That run was stopped before it converged. The bridge energy above is the minima hopping value and does not belong to a true minimum.
- PBE places CO in the hollow site on Cu(111), while experiments find it on top. This is a known error of PBE for CO on metals, so the calculated site order should not be read as a prediction.
- At the top sites the two softest CO modes are only 17 and 29 cm⁻¹ on Al(111), and 17 and 28 cm⁻¹ on Cu(111). Modes this soft are sensitive to numerical noise, so the absence of imaginary modes there needs confirming with tighter settings.
