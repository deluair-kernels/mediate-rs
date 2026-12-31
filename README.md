# mediate-rs

High-speed potential-outcomes causal mediation engine in pure `std` Rust (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero external crate dependencies).

Designed as a zero-dependency replacement for Stata 18-19 `mediate`, `mediate multiple`, `med4way`, `medeff`, and `medsens`.

## Capabilities

- **Single-mediator & Stata 19 dual-mediator pathways (`mediate` / `mediate multiple`)**:
  - Estimates Total Effect (`TE`), Pure Natural Direct Effect (`PNDE` / `NDE`), Total Natural Direct Effect (`TNDE`), Pure Natural Indirect Effect (`PNIE` / `NIE`), Total Natural Indirect Effect (`TNIE`), Controlled Direct Effect (`CDE(m*)`), Proportion Mediated, and ratio-scale effects (`OR_*`, `RR_*`).
  - Supports both **Parallel** (`T -> M1 -> Y`, `T -> M2 -> Y`) and **Sequential** (`T -> M1 -> M2 -> Y`) dual-mediator path decompositions (`PDE`, `NIE_M1_direct`, `NIE_M1_seq_M2`, `NIE_M2_direct`, `NIE_joint`, `CDE`).
- **Full 32 GLM & Survival Outcome-Mediator Pairings** (exceeding Stata's 23+ pairings, with optional `T * M` interaction):
  - **Outcomes (8):** `Linear`, `Logit`, `Probit`, `Poisson`, `Exponential`, `WeibullPh`, `WeibullAft`, `CoxPh` (Breslow/Efron tie handling + Breslow baseline cumulative hazard + RMST / survival probability / log-hazard targets).
  - **Mediators (4):** `Linear`, `Logit`, `Probit`, `Poisson`.
  - Exact closed-form expectations, MGFs, mode-centered Poisson PMF summation, and 31-point / 15-point probabilists' Gauss-Hermite quadrature.
- **VanderWeele (2014) 4-Way Interaction-Mediation Decomposition (`med4way`)**:
  - Decomposes `TE = CDE(m*) + INT_ref(m*) + INT_med(m*) + PIE` alongside attributable proportions and excess relative-risk decomposition (`ER_TE = ER_CDE + ER_INT_ref + ER_INT_med + ER_PIE`), with exact analytical delta-method and parallel bootstrap SEs.
- **Inference Modes (`InfluenceFunction`, `DeltaMethod`, `Bootstrap`) & `medeff`**:
  - Stacked GMM / observation-level influence-function sandwich VCE (unclustered and cluster-robust).
  - Conditional analytical/smooth-Jacobian delta-method VCE.
  - Deterministic parallel pairs and cluster bootstrap (`std::thread::scope`).
  - Imai-Keele-Tingley quasi-Bayesian Monte Carlo simulation (`medeff`).
- **Imai-Keele-Tingley (2010) Sequential Ignorability Sensitivity (`medsens`)**:
  - Sensitivity curve over error correlation `rho = Corr(e_M, e_Y)`, residual (`R^2_M_tilde * R^2_Y_tilde`) and total (`R^2_M* * R^2_Y*`) variance-explained products, confidence bands, and critical `rho*` where indirect effect crosses zero (exact closed-form for Linear-Linear and latent shift + bisection for nonlinear Probit/Logit/Poisson models).

## Workspace Layout

- `crates/mediate-core`: Pure `std` library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
- `crates/mediate-cli`: Zero-dependency `mediate` CLI (`single`, `multiple`, `med4way`, `medsens`, `medeff`, `run`)
- `benchmarks/`: Seeded benchmark generator (`generate_data.py`), parity/scale runner (`run_benchmarks.py` with `--check` and `--out`), and canonical receipt (`results.json`)
- `scripts/verify.sh`: Local CI gate (zero `.github/workflows`, zero-leakage scan, purity scan, `fmt`, `clippy -D warnings`, `cargo test --release`, `ruff`, idempotent `--check` benchmark)

## CLI Usage

```bash
cargo build --release -p mediate-cli
./target/release/mediate single --input request.json --format json
./target/release/mediate multiple --input dual_request.json --format json
./target/release/mediate med4way --input request.json --format csv
./target/release/mediate medsens --input request.json --format json
./target/release/mediate medeff --input request.json --format json
```

## Measured Parity & Scale Benchmark

Evaluated on `Apple M5` (`2026-12-31T01:04:00Z`) on `N = 50,000` observations (`Logit` outcome × `Linear` mediator with `T * M` interaction, `4` covariates, 31-point Gauss-Hermite potential outcomes, and observation-level influence-function VCE). Rust ran across `10` threads (`std::thread::scope` matching `host_logical_cpus = 10`); the NumPy/SciPy Python reference ran single-threaded (`1` thread).

| Engine | Threads | Median Time (ms) | Peak RSS (MiB) | Speedup vs Python |
|---|---:|---:|---:|---:|
| `mediate` (`rust_m5`, release) | 10 | 547.422 | 35.953 | 7.66x |
| Python (`python_m5`, NumPy/SciPy) | 1 | 4195.07 | 232.656 | 1.00x |

### Numerical Parity Summary (`benchmarks/results.json`)

- **Overall `max_abs_diff`:** `1.4857010233182422e-08` (`max_rel_diff`: `1.7789765635148997e-07`)
- **Linear × Linear suite (`single` + `med4way` + `medsens` `rho_critical`, `N = 2,000`):** `2.5202062658991053e-14`
- **Logit × Linear (`N = 2,000`, point estimates + IF standard errors):** `5.740586131453007e-11`
- **Stata 19 Sequential Dual Mediator (`mediate multiple`, `N = 2,000`):** `1.3988810110276972e-14`
- **Weibull PH Survival × Linear Mediator (`N = 1,500`, `SurvivalProb` at `t = 1.0`):** `1.4857010233182422e-08`

## Local Verification

```bash
./scripts/verify.sh
```
