# Norbury vortex-ring azimuthal-instability tests (R1–R4)

Self-contained kit to run any of four single-phase Norbury-ring DNS on a locally
refined (adaptive) mesh and measure the growth of a seeded azimuthal mode
(Widnall/MSTW instability), comparing against Saffman (1978).

This package is **the OpenFOAM case** — run `./Allrun` from this directory.
Heavy inputs (the ~GB `.raw` initial condition) are **generated on this machine**,
so the zip is tiny.

## The four rings

| Ring | α | Γ (mm²/s) | Ω (calib) | seed m | core refine | core cell | maxΔt (s) | T_end=5τ (s) | ~cells |
|------|-----|-----------|-----------|--------|-------------|-----------|-----------|--------------|--------|
| R1 | 0.20 | 5040 | 5019 | 13 | +2 | 0.42 mm | 0.0057 | **2.56** | ~9 M |
| R2 | 0.20 | 8400 | 8365 | 13 | +2 | 0.42 mm | 0.0034 | **1.54** | ~9 M |
| R3 | 0.40 | 5040 | 1260 | 6  | +1 | 0.83 mm | 0.011  | **3.69** | ~5 M |
| R4 | 0.40 | 8400 | 2100 | 6  | +1 | 0.83 mm | 0.0068 | **2.21** | ~5 M |

- Base mesh 168³ (1.67 mm far-field) over the 0.28 m box; a toroidal shell around
  the core is refined `+LVL` levels to **20 cells across the core diameter**.
- Ω is calibrated so each ring hits its target Γ (Γ = Ω·L³·J(α); verified
  α=0.4,Ω=1260 → 5041 mm²/s). W_norbury and the core-shape coefficients are Norbury's.
- Seed = clean radial azimuthal mode `m` at eps = 1 mm (5% R₀ ≥ 1 core cell);
  the seed is fold-fixed so **even m (6) and odd m (13) are both clean**.
- **Longest tests = R1/R2** (α=0.2, finest core, ~9 M cells). Run one of these here
  while R3 runs elsewhere.

## Requirements
- **OpenFOAM 12** (same build family; provides `pimpleFoam`, `blockMesh`,
  `topoSet`, `refineHexMesh`, `decomposePar`, `reconstructPar`, `foamPostProcess`).
  Source its `etc/bashrc` before running (`WM_PROJECT_DIR` must be set).
- **Python 3** with `numpy scipy pandas matplotlib` (for IC generation + analysis).
- Disk: IC `.raw` ~2–7 GB (α=0.2 uses a finer 540×360 meridional grid); run output
  ~10–30 GB. Cores: 8 assumed (override, see below).

## Run
```bash
source /path/to/OpenFOAM-12/etc/bashrc
cd nf_plume_ringtest
./Allrun R1            # or R2/R3/R4 ;  add a core count:  ./Allrun R1 16
```
`Allrun` does: wmake the seeding utility → generate the ring `.raw` → blockMesh →
refine the core shell `LVL`× → set endTime/maxΔt for the ring → seed mode m →
decomposePar → pimpleFoam → reconstructPar. Progress in `log.*`.

**Cores:** pass the physical-core count as arg 2 (it sets `numberOfSubdomains` and
the MPI ranks). DNS is memory-bandwidth-bound — use physical cores, not SMT threads.

## Post-processing (growth rate of the seeded mode)
```bash
foamPostProcess -func Q                 # writes Q into each time dir
foamPostProcess -func maxQOnPlanes      # samples Q on 90 meridional planes
python3 analysis/conv_analyze.py . <m>  # m = 13 for R1/R2, 6 for R3/R4
```
`conv_analyze.py` extracts the core (r,x) by the Q-weighted centroid on each of
180 azimuths, forms the combined displacement envelope √(a_R²+a_X²) per mode, and
reports the growth rate σ and whether the seeded mode grows **steadily** (ω≈0 =
Widnall) or **oscillates** (stable). It also prints σ for the **m=4** Cartesian/box
artefact — expected; single it out and ignore it (it is *below* the unstable band).

## Sanity checks after launch
- `log.readToroidalRaw` should print `Seeding mode m=<..>, eps=0.001` and a
  physical `Ux range` (≈ ±0.1 m/s for Γ=5040, ±0.18 for Γ=8400).
- Optional: `foamPostProcess -func Q -time 0` then the analysis at t=0 should show
  the seed at **~99% mode purity** at ~1 mm amplitude (a clean single mode).
- `checkMesh` must say **Mesh OK** (the 2:1 refinement interface gives non-orth ~25°,
  skewness ~0.33 — both fine).

## Notes / caveats
- **Integration time = 5τ** (2–4 e-folds of clean growth + onset of saturation).
  τ from Saffman: σ_max = σ_strain·P, σ_strain = 3Γ/(16πR²)[ln(8R/a)−17/12]. The
  growth window is roughly [1τ, 4τ]; shorter runs clip it.
- **m=4 is a Cartesian/box artefact** (square domain imposes 4-fold symmetry). It
  does not resolve away with cell refinement; treat it separately. A larger/rounder
  box would weaken it but is not required if you subtract/ignore m=4.
- Restartable: to extend, set `startFrom latestTime` + a larger `endTime` in
  `system/controlDict`, then `runParallel pimpleFoam` (processor dirs are kept).
- For later Lagrangian bubbles: this 0.42–0.83 mm core cell is valid for
  point-particles up to ~0.4 mm (d/Δ<1); 1 mm bubbles exceed the cell — use only
  dilute/one-way coupling and interpret with caution.
