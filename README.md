# mediate-rs

Rust library and CLI for potential-outcomes mediation analysis. Fit a mediator and outcome model, standardize counterfactuals over the observed covariates, and report direct, indirect, total and controlled effects. The numerical core uses only the Rust standard library. The CLI uses the `csv` crate for general CSV input.

## Results on public data

In the 1991 SIPP sample, the mean net financial asset difference between households eligible and ineligible for a 401(k) was **$19,559.34**. The fitted income pathway accounts for **$17,890.51** of that difference. In a separate linear probability model, the home ownership difference was **16.94 percentage points**, with **2.26 points** assigned to the IRA participation pathway.

These are unadjusted associations. Eligibility, income, retirement saving and housing choices can share causes. The fits establish neither temporal ordering nor sequential ignorability.

- **sipp** uses eligibility, income and net financial assets. Income and assets are in units of USD 10,000.
- **binary** uses eligibility, IRA participation and home ownership. Outcomes are in probability units.
- **industry** uses the sign of the previous trading day's return (one for negative), the current return and the next return within each of 49 industry portfolios. Returns are decimals. The overlapping windows make this a computational stress case. Its row-level SEs ignore serial and cross-industry dependence.

[Input sources, dates and checksums](data/MANIFEST.md) · [Raw timings and absolute errors](benchmarks/results.json)

### Effects and robust standard errors

All engines fit `M ~ 1 + T` and `Y ~ 1 + T + M + T*M` for a zero-to-one contrast. TE equals the pure natural direct effect (PNDE) plus the total natural indirect effect (TNIE). The HC0 calculation includes covariance between equations.

| Sample | Rows | TE | PNDE | TNIE | SE of TE | SE of PNDE | SE of TNIE |
|---|---:|---:|---:|---:|---:|---:|---:|
| sipp | 9,915 | 1.955934475 | 0.1668835907 | 1.789050884 | 0.1412778311 | 0.136423341 | 0.1752395747 |
| binary | 9,915 | 0.1694398661 | 0.1468412219 | 0.02259864426 | 0.009555136702 | 0.009825689679 | 0.002370818279 |
| industry | 330,554 | 0.0003921305689 | 0.0003975077471 | -5.377178187e-06 | 5.927308215e-05 | 5.930503115e-05 | 2.319113286e-06 |

### Seven-run medians

Ratios divide each engine’s median by Rust’s median. Errors are the largest absolute differences from Rust across the three estimates or the three standard errors.

| Sample | Engine | Compute ms | Wall ms | Compute ratio | Wall ratio | Max effect error | Max SE error |
|---|---|---:|---:|---:|---:|---:|---:|
| sipp | Rust | 0.022708 | 3.042084 | 1.000× | 1.000× | 0 | 0 |
| sipp | Clang | 0.022000 | 2.990791 | 0.969× | 0.983× | 2.22e-16 | 5.55e-17 |
| sipp | Python | 0.711750 | 43.777792 | 31.344× | 14.391× | 3.5e-14 | 2.28e-15 |
| sipp | R | 9.000000 | 117.375875 | 396.336× | 38.584× | 7.55e-15 | 8.6e-16 |
| sipp | Stata | 833.000000 | 1496.506916 | 36683.107× | 491.935× | 4e-15 | 4.39e-12 |
| binary | Rust | 0.022208 | 2.671042 | 1.000× | 1.000× | 0 | 0 |
| binary | Clang | 0.022000 | 2.396375 | 0.991× | 0.897× | 0 | 0 |
| binary | Python | 0.704250 | 42.617792 | 31.712× | 15.955× | 1.8e-15 | 7.98e-17 |
| binary | R | 9.000000 | 116.461917 | 405.259× | 43.602× | 3.64e-15 | 3.83e-16 |
| binary | Stata | 839.000000 | 1502.131167 | 37779.179× | 562.376× | 3.75e-16 | 4.67e-13 |
| industry | Rust | 0.752500 | 13.976500 | 1.000× | 1.000× | 0 | 0 |
| industry | Clang | 0.743000 | 33.402250 | 0.987× | 2.390× | 8.47e-22 | 1.36e-20 |
| industry | Python | 22.446166 | 120.809500 | 29.829× | 8.644× | 4.39e-16 | 3.46e-19 |
| industry | R | 83.000000 | 213.226250 | 110.299× | 15.256× | 7.47e-16 | 4.13e-18 |
| industry | Stata | 30338.000000 | 31243.407541 | 40316.279× | 2235.424× | 3.25e-18 | 3.05e-15 |

### Native kernel cross-check

A separate 31-round comparison on the industry panel alternates which executable starts first. It uses the same input, compiler flags and timers. These medians are separate from the five-engine comparison.

| Engine | Compute ms | Wall ms | Max absolute error |
|---|---:|---:|---:|
| Rust | 0.704167 | 7.607083 | 0 |
| Clang | 0.734000 | 27.989709 | 1.36e-20 |

### What was timed

The comparison ran on one Apple M4 under macOS 26.7.5 with rustc 1.101.0, Apple Clang 21.0.0, Python 3.12.13 with NumPy 2.6.0, R 4.6.2 and StataNow 19.5 SE. Each round rotates the order of five fresh processes. Wall time includes startup, CSV input, computation and output. The common CSV projection and compilation are outside both clocks.

- Rust `linear` and C use the same three reductions over separate numeric columns. TE is the difference of outcome means. TNIE is the treated-arm outcome slope times the difference of mediator means. The last pass accumulates squared joint influences. The kernels are single-threaded with four independent accumulators. Rust uses release optimization, fat LTO, one codegen unit and native CPU features. Clang uses `-O3 -mcpu=native`.
- Python uses NumPy least squares and R uses `lm`. Both fit the two full equations and form the sandwich. Stata runs `timer on 1` around the actual `mediate (y) (m) (t)` command, including its robust inference. The do-file recasts all three columns to double. The general-purpose engines perform more work than the two specialized kernels.
- Compute starts after parsing. Rust can use eight parser threads on large plain CSVs. R requests eight for `fread`. Python and C read serially. The runner sets BLAS thread limits to one. Treat small timing differences as noise, especially on the household samples. These timings do not measure the general Rust estimator, nonlinear models, survival models or resampling.

## Usage

```sh
cargo build --release --locked
bin=./target/release/mediate
data=data/sipp1991_401k.csv

# Compact interacted linear model with HC0
"$bin" linear -i "$data" --columns e401,pira,hown

# Adjusted logit equations
"$bin" single -i "$data" --columns e401,pira,hown,age,educ \
  --options '{"mediator_family":"logit","outcome_family":"logit","vce":"hc0"}'

# Four-way decomposition at M = 0
"$bin" med4way -i "$data" --columns e401,pira,hown --options '{"vce":"hc0"}'

# Two mediators in sequence
"$bin" multiple -i "$data" --columns e401,pira,db,hown \
  --options '{"pathway":"sequential","vce":"hc3"}'

# Sensitivity to residual correlation
"$bin" medsens -i "$data" --columns e401,pira,hown --options '{"interaction":true}'
```

CSV order is `T,M,Y,X...` or `T,M1,M2,Y,X...`. Add `--weight`, `--event` or `--cluster` followed by a header for the general estimators. Cluster IDs must be exact nonnegative integers below 2^53. The compact `linear` command accepts only the three selected columns, binary treatment and JSON output. The library equivalent is `mediate_core::linear::linear_effects(&t, &m, &y)`.

For JSON input, pass `-i request.json` with `options` and `data` objects. Supply numeric arrays `t`, `m` (or `m1` and `m2`), `y`, optional `event`, `weights`, `clusters` and row-wise `x`. Flat `x` requires `p_x`. Use JSON null for missing entries. The CLI drops incomplete rows across selected columns and reports the count on stderr. Recognized markers include blank fields, NA, N/A, NaN, null, a dot and Stata extended missings. Invalid numbers fail. Library datasets require finite complete inputs.

## Estimation and inference

- Single and dual models support linear, logit, probit and Poisson mediators. Outcomes also include exponential survival, Weibull PH, Weibull AFT and Cox PH. Cox uses Breslow or Efron ties and a Breslow baseline. Choose a survival probability at a horizon, expected time (restricted mean for Cox) or log relative hazard.
- `single` reports six potential outcomes, both natural decompositions, controlled effects, mediated proportions and applicable ratios. `multiple` supports parallel and sequential mediation. `med4way` splits TE into CDE, reference interaction, mediated interaction and pure indirect effect. `medeff` simulates coefficient draws. `medsens` varies residual correlation and reports a critical correlation when identified.
- Set `vce` in the options object. `if` uses stacked influence functions scaled by n/(n−1), or G/(G−1) with clusters. `hc0` is unscaled. `hc1` applies n/(n−p) to each equation's score variance. `hc2` and `hc3` adjust for individual leverage. `crv1` uses G/(G−1). `crv2` and `crv3` apply inverse square root and inverse cluster residual-maker adjustments respectively. Leverage adjustments require all equations to be linear. `hac:5` uses Bartlett weights through lag five in retained row order. Sort observations first.
- `bootstrap` resamples pairs or whole clusters with `bootstrap_reps`, `seed` and `--threads`. It estimates covariance of potential outcomes and propagates it to derived effects. Fewer than 90% successful fits or fewer than two successes fail. `delta` uses conditional block-diagonal model covariance and ignores cluster IDs. Use a cluster method for clustered inference.

## Limits

Linear fits use scaled column-pivoted Householder QR and reject rank deficiency with design indices. They do not silently choose which aliased regressor to drop. Nonlinear fits use iterative optimization, and some links use bounded predictors. General Jacobians can involve numerical differences and quadrature. Cox analytic SEs condition on the fitted baseline and use Breslow score residuals even with Efron ties. Prefer refitting bootstrap for baseline uncertainty. Nonlinear sensitivity curves rely on latent residual models. Dual path interpretations require additional assumptions about mediator dependence.

The local pairing checks establish execution and algebraic identities. Five-engine parity is limited to the displayed specifications. No compatibility claim extends to every Stata or SSC command, option or inferential convention.

## Local verification

```sh
./scripts/verify.sh
/tmp/sota-venv/bin/python benchmarks/run_benchmarks.py --out /tmp/mediate-results.json
```

The first command checks repository hygiene, formatting, Clippy, release tests, independent numerical fixtures, empirical Rust and NumPy estimates, recorded medians, hashes and README tables. The second reruns all five engines on macOS. Set `STATA` and `RSCRIPT` to override executable locations. The verification script uses `PYTHON_BIN` or the scientific environment shown above, with a uv fallback. No hosted Actions workflows are used.
