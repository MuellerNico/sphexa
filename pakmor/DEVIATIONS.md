# Deviations from Pakmor et al. (2026) setup

Every place where the SPH-EXA setup or analysis differs from the paper, or where the paper is ambiguous and we had
to choose. Status: `provisional` (pending author/user input), `final`, `resolved` (no longer a deviation).

| id | topic | paper | ours | reason / expected impact | status |
|---|---|---|---|---|---|
| D1 | discretisation | 32^3..256^3 cells (DG: + slopes) | N_part = N_cells, SPH kernel with ~100 neighbours | method itself. Effective resolution of a kernel-smoothed particle set is coarser than its spacing; compare at equal N (= N_dof) and possibly add 512^3 | final |
| D2 | initial positions | uniform Cartesian grid | replicated relaxed glass block | lattices are metastable in SPH; glass is standard. Replication imprints block periodicity (weak). Residual glass noise gives an initial E_kin ≈ 4e-5 (v_rms ≈ 0.01, 40^3 block `40c.h5`) decaying within t ≈ 0.3, ~1e-3 of the saturated E_kin | provisional (Q3) |
| D3 | EOS | γ = 1.01 adiabatic, P reset to c_s² ρ/γ each step, c_s = 1 | isothermal p = c_s² ρ, c_s = 1 | γ → 1 limit of the same intent; pressure 1% higher, effective isothermal sound speed 1 instead of 0.995. Athena also ran an isothermal EOS | provisional |
| D4 | driving force location | cell centres (DG: quadrature points) | particle positions, a_i = f(x_i)/ρ_i, ρ from SPH (VE) | net momentum injection Σ V_i f(x_i) is zero only to discretisation accuracy (exact on a uniform grid). Monitor linmom; optional mean subtraction if needed | provisional |
| D5 | driving normalisation | "sqrt(P0) = 2e-4" | sqrt(P0) = sqrt(2e-4) ≈ 1.41e-2 (hypothesis: typo, P0 = 2e-4) | literal value gives F_rms ~ 1e-3, inconsistent with M ≈ 0.2 | provisional (Q1) |
| D6 | driving details | not fully specified | see working doc D-modes, D-ou-schedule, D-box; own RNG (std::mt19937) | phases must match exactly for a 1:1 comparison; replace with authors' code/table | provisional (Q2) |
| D7 | time stepping | global, C_cfl 0.3–0.8 (code dependent) | global, SPH Courant Kcour = 0.2 (+ Krho limiter) | standard SPH-EXA choice | final |
| D8 | dissipation | implicit (Riemann solvers, limiters) | explicit artificial viscosity + artificial resistivity (+ SLR reconstruction) | both purely numerical; SPH dissipation terms are explicit switches/limiters | final |
| D9 | divergence control | CT / Powell / Dedner | constrained hyperbolic/parabolic cleaning (Tricco & Price) | closest analogue: Dedner | final |
| D10 | analysis gradients | Arepo slope-limited reconstruction (FV), DG polynomials | SPH-EXA IAD gradients (the ones used by the scheme) | same role: each method's own gradient estimate | final |
| D11 | volume weights | cell volumes | V_i = xm_i/kx_i | SPH particle volume, consistent with E_mag | final |
| D12 | spectra remapping | 512^3 grid, linear reconstruction (FV) / DG polynomial | SPH kernel interpolation to 512^3 (details TBD) | method analogue | provisional |
