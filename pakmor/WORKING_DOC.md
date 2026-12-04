# Pakmor+2026 reproduction in SPH-EXA — working doc (AI-facing)

Audience: AI agents (and other models) continuing this work across sessions. Not a user-facing document.
Keep it current: update the status table, decisions and open questions whenever something changes.
Paper-facing deviations live in `DEVIATIONS.md` (every adaptation of the paper's setup MUST be logged there).

## 1. Goal

Reproduce the driven subsonic MHD turbulence / small-scale dynamo setup of
Pakmor, Guillet, Bieri, Pfrommer, Springel, Teyssier (2026), arXiv:2607.06660, "A comparison of numerical schemes
for driven subsonic MHD turbulence" (MNRAS), with SPH-EXA's MHD-SPH (`magneto-ve` family), compute the *same*
metrics with the *same* definitions, and write a companion paper filling the particle-method gap the paper names
in its outlook. The user (Nicolas Mueller) is in contact with the authors: exact driving code / RNG / seed and the
raw data behind the figures can be requested. Do not extract data from the PDF when author data can be obtained;
`reference/` holds PDF transcriptions only as placeholders.

## 2. Paper setup (the spec we reproduce)

| item | paper value |
|---|---|
| box | cube L = 1, periodic. Origin not stated (Arepo convention is [0, L]^3) |
| IC | rho = 1, p = 1, v = 0, uniform Cartesian grid |
| seed field | B_z = 1e-4 (Gaussian units, e_mag = B^2/8pi → 4e-10) |
| EOS | gamma = 1.01, pressure reset every step: P_i = c_s^2 rho_i / gamma, c_s = 1 (eq. 2). Athena: isothermal mode |
| resolutions | 32^3, 64^3, 128^3, 256^3 cells (DG has 4^(1/3)x more DoF per cell) |
| end time | t = 100 |
| time step | global, Courant: Arepo 0.4 (no gas velocity in CFL), Athena 0.3, Ramses 0.8, DG 0.6 |
| dissipation | purely numerical, no explicit viscosity/resistivity |
| driving | force density f = rho a (eq. 3): f = sum_k (2/3) Re[A(k,t) e^{ik.x}] |
| | A = sqrt(P(k)) (N - k (k.N)/k^2)  — solenoidal projection (PDF text garbled: "N − 1/k² ik·N") |
| | sqrt(P(k)) = sqrt(P0) max(0, 1 − 4(k−kmid)^2/(kmax−kmin)^2), kmin = 2pi/L, kmax = 6pi/L, kmid = 4pi/L |
| | "sqrt(P0) = 2e-4" → gives M ≈ 0.2 (see open question Q1: likely P0 = 2e-4) |
| | N: 6 real OU processes per mode, X_{n+1} = θ X_n + σ sqrt(1−θ²) N_n, θ = e^{−Δt/τ}, σ² = 1, τ = 1 |
| | OU advanced at fixed Δt = 0.005, decoupled from hydro step; identical realisation in all codes/resolutions |
| | force evaluated at cell centres (DG: quadrature points) |
| outputs | Arepo/DG: on-the-fly analysis every Δt = 0.1, 9 snapshots t = 60..100 every 5; Athena/Ramses: 1000 snapshots |

Note: with the max(0, ·) parabola, modes with |n| = 1 and |n| = 3 (k = kmin, kmax) have zero amplitude. Only
|n|^2 ∈ {2,3,4,5,6,8} contribute: 86 wave vectors in full k-space, 43 in a half space.

## 3. Metrics to reproduce (definitions verbatim from the paper)

All averages ⟨·⟩ are **volume-weighted** over the whole box. Saturated window: t ∈ [80, 100].
In SPH-EXA the particle volume is V_i = xm_i / kx_i (VE formalism), consistent with `localMagneticEnergy`.

- Fig 1: E_mag/E_kin vs t, all resolutions. E_kin = sum ½ m v², E_mag = sum V B²/(8π).
- Fig 2: E_kin(t) for t < 20 (32^3, 256^3); mean Mach M = sqrt(2 E_kin / (M_tot c_s²)), M_tot = 1, c_s = 1, averaged t∈[80,100].
- Fig 3 / Table 1: Γ = ln(1e-2/1e-4) / (t_{1e-2} − t_{1e-4}), first crossing times of E_mag/E_kin (natural log; check:
  Arepo-Powell 32^3: ln100/(20−11.3) = 0.53 ✓). Note Table 1 rounds t1 to integers.
- Fig 4 / Table 1: ⟨E_mag/E_kin⟩ time-averaged over t∈[80,100].
- Fig 5: slices of |B| at t = 100, 256^3, colour range 0..0.5 (Gaussian B).
- Fig 6 (eqs 10–14), saturated, time-averaged 80..100:
  k_∥ = (⟨|(B·∇)B|²⟩/⟨B⁴⟩)^½, k_{B×J} = (⟨|B×J|²⟩/⟨B⁴⟩)^½, k_{B·J} = (⟨|B·J|²⟩/⟨B⁴⟩)^½,
  k_rms = (⟨|∇B|²⟩/⟨B²⟩)^½, k_λ = (⟨|∇u|²⟩/⟨u²⟩)^½, with J = ∇×B (no 4π/c), |∇B|² = Σ_ij (∂_i B_j)².
- Fig 7: volume-weighted histograms of log10 B, log10 J², log10 K (K = |(b̂·∇)b̂|, eq. 15), 256^3, stacked over
  200 equally spaced outputs t∈[80,100]; lower panels: ratio to Ramses-CT.
- Fig 8: 2D volume-weighted histogram B vs K (contours 90/99/99.9%), reference slope B ∝ K^{-1/2}.
- Fig 9: kinetic & magnetic power spectra, saturated, 256^3, averaged over 200 outputs t∈[80,100].
- Fig 10: magnetic spectra at the first crossings E_mag/E_kin = 1e-4 and 1e-2, 256^3; Kazantsev k^{3/2}.
- Fig 11: magnetic spectra at E_mag/E_kin = 1e-2 crossing for 64^3..256^3 (Arepo-Powell vs Ramses-CT).
- Fig 12: saturated kin+mag spectra vs resolution (32^3..256^3).
- Spectra method: remap to a 512^3 uniform grid; FT of sqrt(ρ/2) v (kinetic) and B/sqrt(8π) (magnetic) so that
  the integral of each spectrum is the total energy; angle-integrated ε(k).
- Table 1 also lists core counts / CPU hours (we should record ours: GPU node-hours, see §8).

## 4. Mapping onto SPH-EXA

| paper item | SPH-EXA |
|---|---|
| test case | `--init turbulence-dynamo` → `main/src/init/turbulence_dynamo_init.hpp` (`TurbulenceDynamo`) |
| propagator | `--prop magneto-dynamo-ve` → `main/src/propagator/magneto_dynamo_ve.hpp` (`MagnetoDynamoProp`) |
| driving | `sph/include/sph/hydro_turb/forcing_data.hpp`, `forcing.hpp`, `forcing_gpu.cu` (`ForcingData`, `driveForcing`) |
| Gaussian units | `mu_0 = 4π` (MagnetoData attribute; all MHD kernels use mu_0 consistently) |
| isothermal | `eosChoice = 1` (isothermal), `soundSpeedConst = 1` |
| time step | `MagnetoHydroProp` uses global `computeTimestep` (Courant `Kcour`, `Krho`, `maxDtIncrease`) |
| E_kin, E_mag, Mach | `constants.txt` every iteration via `TimeAndEnergy` (no Mach column for isothermal EOS; M = sqrt(2 E_kin / (M_tot c_s²)), `plot_constants.py --cs 1`) (cols: see scripts/plot_constants.py) |
| B Jacobian | `md.dBxdx..dBzdz`, only computed when the resistivity scheme is SLR-family (`MhdSLR` template) |
| v Jacobian | `md.dvxdx..dvzdz`, always computed (`computeIadFullDivvCurlv`) |
| settings override | `--init turbulence-dynamo:settings.h5` (HDF5 file attributes, highest precedence) |

Existing `turbulence` / `turbulence-magneto` / `magneto-turb-ve` use Federrath-style driving (`TurbulenceData`):
acceleration field, OU advanced with the hydro dt, power (not amplitude) parabola with (kc/k) factor, box
centred on the origin. Not suitable for exact reproduction; left untouched.

## 5. Plan & status

Status: `todo` / `wip` / `done` / `blocked(Qn)`.

| # | task | status |
|---|---|---|
| P0 | working doc, deviations log, Table 1 transcription | done |
| P1 | forcing module (fixed-interval OU, amplitude parabola, solenoidal projection, f/ρ), CPU + GPU | done (GPU untested) |
| P2 | `turbulence-dynamo` init ([0,1]^3, glass, isothermal c_s=1, B_z=1e-4 Gaussian, mu_0=4π) | done |
| P3 | `magneto-dynamo-ve` propagator + factory wiring | done |
| P4 | local CPU smoke test 40^3 (only 30/40/50^3 glass blocks exist locally): M ≈ 0.2? (tests Q1) | done (see log; M ≈ 0.15 at t = 5, still rising) |
| P5 | structure diagnostics (eqs 10–14 wave numbers, K, 1D B/J²/K and 2D K–B histograms) from HDF5 dumps: `pakmor/analysis/structure.py` (chunked, `--save` npz). Run recipe §5 "Output recipe" | done (30^3 test dump: ΣV = 0.9998, ⟨B²⟩ = 1e-8, chunk-size independent, matches a per-particle loop reference) |
| P5b | optional: high-cadence scalars as extra constants.txt columns (see "Possible optimisation") | todo (only if dump cadence is too coarse) |
| P6 | B Jacobian for non-SLR resistivity runs (needs base-class change in magneto_ve.hpp, user has WIP there) | todo |
| P7 | power spectra: SPH interpolation to 512^3 + FFT (post-processing, numba/C++?), shell-binned | todo |
| P8 | analysis scripts: Γ, t0/t1, saturated means (`analysis/timeseries.py` done), plots mirroring Figs 1–12 | wip |
| P9 | glass blocks with power-of-2 sizes (32^3) → exact N = 32^3..256^3 | blocked(Q3) |
| P10 | replace RNG/mode order/normalisation with the authors' exact driving | blocked(Q1,Q2) |
| P11 | production runs (GPU cluster), scheme variants (resistivity schemes etc.) | blocked(Q5) |
| P12 | paper draft | todo |

### Output recipe (all analysis is post-processing of standard dumps)

- `-f x,y,z,h,m,vx,vy,vz,xm,kx,Bx,By,Bz,dBxdx,dBxdy,dBxdz,dBydx,dBydy,dBydz,dBzdx,dBzdy,dBzdz,dvxdx,dvxdy,dvxdz,dvydx,dvydy,dvydz,dvzdx,dvzdy,dvzdz`
  (x, y, z, h, m only needed for spectra and visualisation). `-w 1.0` (time interval) plus `--wextra` for extra times
  (dense sampling in [80, 100], crossing times). Dump + constants.txt are both written at the synced point after
  `computeForces`, so dumped Jacobians are the ones the step used.
- Dumped fields keep their in-memory precision (x, y, z, B: float64; v, xm, kx, Jacobians: float32). Measured size:
  ~150 B/particle for the full list → 128^3 ≈ 0.31 GB, 256^3 ≈ 2.5 GB per dump.
- B Jacobian is only allocated for SLR-family resistivity (P6); `saveFields` silently skips unallocated fields, and
  structure.py raises on missing fields.
- Previously (2026-11-24 .. 12-02) an in-situ observable `DynamoAnalysis` wrote `dynamo_sums.txt`/`dynamo_hist.bin`.
  Removed on user request (non-standard output pattern, harder to upstream; dumps also serve visualisation and allow
  changing bins/definitions after the runs).

### Possible optimisation: scalars in constants.txt

If the dump cadence is too coarse for time series (e.g. wave numbers during kinematic growth), add the volume-weighted
sums (V, B², B⁴, |(B·∇)B|², |B×J|², (B·J)², |∇B|², v², |∇v|²) as extra columns of constants.txt, following the existing
pattern (`TurbulenceMachRMS` appends a Mach column, `TimeEnergyGrowth` for KH). Cheap: O(N) local loop, no extra
neighbour pass; on GPU needs reductions like `gpu_reductions.cu` instead of `toHost`. Histograms stay dump-based.

### P7 design notes (spectra, not implemented)

- Snapshot fields: x, y, z, h, m, xm, kx, vx, vy, vz, Bx, By, Bz (`-f` list; prefix `magneto::` for B in HDF5).
- Gridding: SPH interpolation A(x_g) = Σ_j V_j A_j W(|x_g − x_j|, h_j), V_j = xm_j/kx_j, same kernel as the run
  (sinc, `sincIndex`), periodic. Decide Shepard normalisation (divide by Σ_j V_j W) — log as deviation D12.
  Cost at 256^3 → 512^3: support 2h ≈ 5.8 grid cells → ~800 grid points per particle → ~1.4e10 kernel evaluations
  per output: needs numba or a C++/MPI tool (Python per-point KD-tree queries are too slow).
- Fields: sqrt(ρ/2) v (kinetic) and B/sqrt(8π) (magnetic, Gaussian). rfftn, shells of width 2π/L, normalised so
  Σ_k ε(k) = total energy (Parseval). Check against E_kin, E_mag from constants.txt.
- Kinematic spectra at first crossings 1e-4 / 1e-2: two-pass — read crossing times from constants.txt, restart from
  the closest earlier dump and write extra outputs with `--wextra t0,t1`.
- Saturated spectra: dumps in t ∈ [80, 100]; cadence depends on Q4 (paper: 200 outputs).

### Smoke test log (40^3 glass `40c.h5`, SLR resistivity, 4 OMP threads)

- 2026-11-24 runA (sqrt(P0) = 1.41e-2): early growth E_kin ≈ ½ F_rms² t² gives F_rms ≈ 0.064 (Python estimate 0.071,
  OU decorrelation lowers it) → implementation consistent. linmom ≈ 1e-7 at t = 1 (momentum injection negligible).
- 2026-11-24 runB (literal sqrt(P0) = 2e-4): M ≈ 0.008 at t = 1.5, i.e. stuck at the glass-noise level → literal
  value cannot give M ≈ 0.2. Stopped early.
- Both: initial glass relaxation transient E_kin ≈ 4e-5 at t ≈ 0.05 (see D2).
- runA reached t = 5: M = 0.12 (t=2.2), 0.14 (t=3.8), 0.146 (t=4.8), still rising slowly. 30^3 run (stopped at
  t = 8.4): M = 0.166, E_mag/E_kin = 3e-7 (no visible growth yet). Grid codes reach E_kin ≈ 0.025 (M ≈ 0.2) by t ≈ 3–4;
  SPH grows slower after t ≈ 1. Open: SPH low-res viscosity vs remaining driving normalisation (half/full space,
  prefactor). Do not tune before the authors' driving code is in (Q1/Q2).
- User decision 2026-11-24: local test runs are too slow; all further runs go to the cluster. Local runs stopped.
- 2026-12-04 Euler job 23645776 (30^3, 30c glass, SLR, GPU, t = 100, 15.9k steps): first GPU run of the forcing,
  43 modes, no crash. M ≈ 0.15–0.17 flat from t ≈ 5 (⟨M⟩_80..100 = 0.153, paper ≈ 0.2). No dynamo:
  E_mag grows from 4e-10 to at most ~1e-8 (E_mag/E_kin ≤ 7e-7, t ≈ 25–40), then decays (ratio 1.6e-7 at t ≈ 94),
  never reaches 1e-4 → Γ, t0, t1 = NaN.
  linmom_max = 1.4e-5. Next: 60^3 to tell SPH low-res dissipation (M rises with N) from driving normalisation.
- 2026-12-04 Euler job 23649993 (60^3, same setup, 32k steps, 42 min on 1 RTX 4090, 4.5 GiB dumps): ⟨M⟩ = 0.168
  (Table 1 range 0.17–0.22; Arepo-Powell 0.17/0.18 at 32^3/64^3) → supports P0 = 2e-4 (Q1), residual gap partly
  SPH dissipation (M rises with N). Dynamo grows: E_mag 2.9e-8 (t = 13) → 5.9e-7 (t = 88), Γ ≈ 0.04 (two-point,
  t = 44..88) vs 0.23–0.89 for grid codes at 64^3. Ratio 3.5e-5 at t = 100, never 1e-4 → Γ/t0/t1 NaN; the [80,100]
  "saturated" mean (3.6e-5) is kinematic, not comparable. Extrapolated t0 ≈ 125, t1 ≈ 240. linmom ≤ 1e-5.
  Open (user): 120^3 for Γ(N) (~16x cost, multi-GPU) vs extending 60^3 to t ≈ 300 (needs end-time arg in
  dynamo_job.sh, configurable window in timeseries.py); resistivity choice (Q5) likely dominates Γ.

## 6. Decisions (with reason)

- D-box: box [0, L]^3 (not [−L/2, L/2]^3) so that e^{ik·x} has the same phase as in grid codes. Unverified (Q2).
- D-units: Gaussian units via mu_0 = 4π, so B, J, K, histograms and slices compare 1:1 with the paper.
- D-eos: isothermal p = c_s² ρ with c_s = 1 (γ → 1 limit of the paper's γ = 1.01 + reset). Logged as deviation.
- D-forcing-as-density: a_i = f(x_i)/ρ_i with ρ_i = kx_i m_i / xm_i (VE density), i.e. momentum kick V_i f(x_i).
- D-ou-schedule: OU state index n = number of completed updates; update while (n+1) Δt ≤ t. Force at time t uses
  X_n (piecewise constant between updates). Initial state X_0 ~ N(0, σ²) (stationary). Both unverified (Q2).
- D-modes: integer vectors n, 1 ≤ |n| ≤ 3, half space (n_x > 0, or n_x = 0 & n_y > 0, or n_x = n_y = 0 & n_z > 0),
  zero-amplitude modes dropped. Settings switch `stHalfSpace` (1/0). Unverified (Q2).
- D-names: descriptive names (`turbulence-dynamo`, `magneto-dynamo-ve`, `ForcingData`) instead of "pakmor" so the
  code can be merged into develop. Paper-specific material (docs, run scripts, reference data) lives in `pakmor/`.
- D-separation: do not modify the existing `TurbulenceData` driving or `turbulence*` tests.
- D-analysis-dumps: all structure diagnostics from standard HDF5 dumps (no custom output files). Histogram ranges
  in structure.py `BINS` (B: 1e-7..10, J²: 1e-14..1e8, K: 1e-6..1e7, 0.05/0.1 dex; 2D K 1e-2..1e5 × B 1e-5..10 at
  0.1 dex), under/overflow kept; can be changed after the runs.
- D-gaussian-conversion: analysis converts B, ∇B to Gaussian with sqrt(4π/mu_0), so it is unit-safe for any mu_0.

## 7. Open questions

For the user (U) or the authors (A). Record answers here and update `DEVIATIONS.md`.

- Q1 (A) Driving normalisation. Paper: "sqrt(P0) = 2e-4". Our estimate (scratch script): with σ = 1 and prefactor
  2/3 this gives F_rms ≈ 1e-3 (43 half-space modes) — ~100x too weak for M ≈ 0.2 (need F_rms ~ 0.1 from
  ε ≈ F_rms² τ ≈ 0.01). With P0 = 2e-4 (sqrt(P0) ≈ 1.41e-2) F_rms ≈ 0.07–0.1, consistent. Ask: exact code.
- Q2 (A) Driving details: mode set (half/full space, duplicates on axes as in Federrath's code?), mode ordering,
  RNG + seed + Gaussian method, initial OU state, whether the 2/3 prefactor is applied, box origin, piecewise
  constant force between OU updates, any mean-momentum subtraction. Best: their driving source code or a table of
  OU states (20000 updates × N_modes × 6).
- Q3 (U) Glass blocks: is there a 32^3 (or 16^3/64^3) relaxed glass? Or Cartesian lattice to match the paper's IC?
- Q4 (U) Snapshot budget: full-field dumps ≈ 2.5 GB at 256^3 (see Output recipe). Paper: 200 outputs in [80, 100]
  → 500 GB per 256^3 run; Δt = 1 → 20 outputs (50 GB). Decide cadence (log as deviation if fewer than the paper).
- Q5 (U) Which SPH configurations are "our schemes" (resistivity: SLR / SLRB / SLRC / switch / constant; AV
  switches; --avfloor; cleaning parameters; kernel; ng0)? Analogue of Powell vs Dedner vs CT pairs.
- Q6 (U) Target machine (Alps GH200?) for production; affects GPU-path testing (no nvcc locally).

## 8. Environment notes

- Local: WSL2, 8 cores, 7 GB RAM, no CUDA. CPU build in `build/` (gitignored):
  `cmake .. -DCMAKE_C_FLAGS=-I/usr/include/hdf5/openmpi -DCMAKE_CXX_FLAGS=-I/usr/include/hdf5/openmpi
  -DHDF5_C_COMPILER_EXECUTABLE=/usr/bin/h5pcc -DSPH_EXA_WITH_CUDA=OFF -DSPH_EXA_WITH_HIP=OFF -DBUILD_TESTING=OFF
  -DBUILD_ANALYTICAL=OFF && make -j6 sphexa`
  Local link workaround (H5hut links `hdf5-static`): `mkdir build/hdf5link && ln -s
  /usr/lib/x86_64-linux-gnu/hdf5/openmpi/libhdf5.so build/hdf5link/libhdf5-static.so` and
  `-DCMAKE_EXE_LINKER_FLAGS=-L$PWD/hdf5link`.
- Euler job script: `workspace/dynamo_job.sh [N] [RESTART]` (1 RTX 4090, 30c glass, N multiple of 30, default 60;
  -w 1.0, dumps = conserved fields + Output recipe so they double as restart files; runs timeseries.py/structure.py
  after the run). Pre-run review of commit f2ae5eb3 (2026-12-04): no blockers; GPU forcing types match the first
  `computeForcingGpu` instantiation; GPU path ran fine in job 23645776. plot_constants.py needs `--cs 1` for the
  Mach panel (isothermal → no Mach column in constants.txt; observables factory left untouched on purpose).
- Run: `sphexa --init turbulence-dynamo[:override.h5] --glass 40c.h5 -n 40 --prop magneto-dynamo-ve -s 100.0`.
  Overrides: HDF5 file with root attributes (e.g. `stSqrtP0`). 40^3 on 4 OMP threads: ~1.3 s/step.
- constants.txt is truncated when a run starts (also on restart): run restart segments in separate dirs.
  structure.py takes several dump files; repeated times keep the last occurrence.
- Glass blocks: `~/old-sphexa/build/main/src/sphexa/{30c,40c,50c}.h5` (27k/64k/125k particles, [0,1]).
- Do NOT run Python/analysis/plot scripts locally (broken stack on the WSL mount; user decision 2026-12-04). The user
  runs all scripts on Euler. Only syntax checks are allowed (ast.parse).
- GPU code paths (`*.cu`) cannot be compiled locally: mirror existing kernels exactly, flag as untested.
- User has uncommitted WIP in `magneto_ve.hpp`, `sphexa.cpp`, `magneto_ve/*` (SLRC resistivity). Never revert or
  reformat it; only make minimal, targeted edits and tell the user.

## 9. Conventions

- Follow existing architecture: init class + `SimInitializers` factory, propagator subclass + `PropLib`,
  observables via `Observables` factory, settings via `InitSettings` keys.
- Comments short and sparse, like the human-written ones in the repo. Explanations go into replies or these docs.
- Every deviation from the paper → `DEVIATIONS.md` entry (paper value, our choice, reason, impact, status).
- Commit only when the user asks. Branch: `pakmor`, base `develop`.
