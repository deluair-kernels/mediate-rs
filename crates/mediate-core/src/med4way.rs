//! VanderWeele (2014) 4-way interaction-mediation decomposition (`med4way`):
//! `TE = CDE(m*) + INT_ref(m*) + INT_med(m*) + PIE`, plus proportions and
//! excess-ratio decomposition, with exact analytical delta-method and parallel bootstrap SEs.

use crate::error::{MediateError, Result};
use crate::linalg::{dot, matvec, quad_form, sandwich_aba_t};
use crate::mediate::{
    eval_single_poms, fit_single_mediator_and_outcome, group_cluster_indices, resample_indices,
    resolve_survival_horizon, resolve_threads, validate_common_config, FastRng,
};
use crate::models::{
    CoxTies, EffectEstimate, MediationDataset, MediatorFamily, OutcomeFamily, SurvivalTarget,
    VceMode,
};
use crate::special::two_sided_z_pvalue;

/// Configuration for VanderWeele (2014) 4-way decomposition (`med4way`).
#[derive(Debug, Clone)]
pub struct Med4WayConfig {
    /// Outcome model family.
    pub outcome_family: OutcomeFamily,
    /// Mediator model family.
    pub mediator_family: MediatorFamily,
    /// Include `T * M` interaction in outcome model (should be `true` for 4-way decomposition).
    pub interaction: bool,
    /// Baseline treatment level `t0`.
    pub t0: f64,
    /// Alternative treatment level `t1`.
    pub t1: f64,
    /// Fixed reference mediator level `m*` for `CDE(m*)` and `INT_ref(m*)`.
    pub m_control: f64,
    /// Survival target scale when `outcome_family.is_survival()`.
    pub survival_target: SurvivalTarget,
    /// Optional horizon for survival probability / Cox RMST.
    pub survival_horizon: Option<f64>,
    /// Cox tie handling.
    pub cox_ties: CoxTies,
    /// Optional fixed covariate profile `x_at` (length `p_x`); if `None`, marginalizes over sample `X` (or uses `mean(X)` for closed-form linear-linear, which is algebraically identical!).
    pub at_covariates: Option<Vec<f64>>,
    /// Variance estimator (`DeltaMethod`, `InfluenceFunction`, `Bootstrap`).
    pub vce_mode: VceMode,
    /// Use robust sandwich VCE when `vce_mode == DeltaMethod`.
    pub robust_se: bool,
    /// Confidence level in `(0, 1)`.
    pub conf_level: f64,
    /// Bootstrap replicates (when `vce_mode == Bootstrap`).
    pub bootstrap_reps: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Worker threads (`0` = auto).
    pub threads: usize,
}

impl Default for Med4WayConfig {
    fn default() -> Self {
        Self {
            outcome_family: OutcomeFamily::Linear,
            mediator_family: MediatorFamily::Linear,
            interaction: true,
            t0: 0.0,
            t1: 1.0,
            m_control: 0.0,
            survival_target: SurvivalTarget::ExpectedTime,
            survival_horizon: None,
            cox_ties: CoxTies::Breslow,
            at_covariates: None,
            vce_mode: VceMode::DeltaMethod,
            robust_se: false,
            conf_level: 0.95,
            bootstrap_reps: 200,
            seed: 2026_1231,
            threads: 0,
        }
    }
}

/// Complete VanderWeele (2014) 4-way decomposition result (`med4way`).
#[derive(Debug, Clone)]
pub struct Med4WayResult {
    /// Number of observations.
    pub n_obs: usize,
    /// Outcome family.
    pub outcome_family: OutcomeFamily,
    /// Mediator family.
    pub mediator_family: MediatorFamily,
    /// Variance mode used.
    pub vce_mode: VceMode,
    /// Primary 4-way additive decomposition (`TE`, `CDE`, `INT_ref`, `INT_med`, `PIE`, `Prop_CDE`, `Prop_INT_ref`, `Prop_INT_med`, `Prop_PIE`, `Prop_Mediated`, `Prop_Interaction`, `Prop_Eliminated`).
    pub decomposition: Vec<EffectEstimate>,
    /// Excess relative-risk decomposition `(R - 1)` when `outcome_family` is positive/binary/count/survival.
    pub excess_ratio_decomposition: Vec<EffectEstimate>,
    /// Exact identity check `|TE - (CDE + INT_ref + INT_med + PIE)|`.
    pub identity_residual: f64,
    /// Number of threads used.
    pub threads_used: usize,
}

#[inline]
fn derive_4way_from_poms(p: &[f64; 6]) -> [f64; 12] {
    // p = [Y00, Y10, Y01, Y11, c1, c0]
    let te = p[3] - p[0];
    let cde = p[4] - p[5];
    let nde = p[1] - p[0];
    let int_ref = nde - cde;
    let tnie = p[3] - p[1];
    let pie = p[2] - p[0];
    let int_med = tnie - pie;

    let denom = if te.abs() > 1e-12 { te } else { f64::NAN };
    let p_cde = cde / denom;
    let p_iref = int_ref / denom;
    let p_imed = int_med / denom;
    let p_pie = pie / denom;
    let p_med = (int_med + pie) / denom;
    let p_int = (int_ref + int_med) / denom;
    let p_elim = (te - cde) / denom;

    [
        te, cde, int_ref, int_med, pie, p_cde, p_iref, p_imed, p_pie, p_med, p_int, p_elim,
    ]
}

/// Evaluates exact analytical VanderWeele (2014) 4-way estimates & analytical Jacobian
/// wrt `[alpha (p_m), beta (p_y)]` for `Linear` outcome × `Linear` mediator at fixed/mean `x_bar`.
#[allow(clippy::too_many_arguments)]
fn linear_linear_exact_4way(
    alpha: &[f64],
    beta: &[f64],
    x_bar: &[f64],
    p_x: usize,
    interaction: bool,
    t0: f64,
    t1: f64,
    m_star: f64,
) -> ([f64; 5], Vec<f64>) {
    let dt = t1 - t0;
    let dt2 = dt * dt;
    let p_m = 2 + p_x;
    let p_y = 3 + usize::from(interaction) + p_x;
    let k_tot = p_m + p_y;

    let th0 = alpha[0];
    let th1 = alpha[1];
    let m0_bar = th0 + th1 * t0 + dot(&alpha[2..], x_bar);

    let b1 = beta[1];
    let b2 = beta[2];
    let b3 = if interaction { beta[3] } else { 0.0 };

    let cde = (b1 + b3 * m_star) * dt;
    let int_ref = b3 * (m0_bar - m_star) * dt;
    let int_med = b3 * th1 * dt2;
    let pie = (b2 + b3 * t0) * th1 * dt;
    let te = cde + int_ref + int_med + pie;

    // Analytical Jacobian (5 x k_tot) for [TE, CDE, INT_ref, INT_med, PIE]
    let mut jac = vec![0.0; 5 * k_tot];

    // Row 1: CDE = (b1 + b3 * m_star) * dt
    jac[k_tot + (p_m + 1)] = dt;
    if interaction {
        jac[k_tot + (p_m + 3)] = m_star * dt;
    }

    // Row 2: INT_ref = b3 * (th0 + th1*t0 + th2'*x_bar - m_star) * dt
    jac[2 * k_tot] = b3 * dt;
    jac[2 * k_tot + 1] = b3 * t0 * dt;
    for j in 0..p_x {
        jac[2 * k_tot + (2 + j)] = b3 * x_bar[j] * dt;
    }
    if interaction {
        jac[2 * k_tot + (p_m + 3)] = (m0_bar - m_star) * dt;
    }

    // Row 3: INT_med = b3 * th1 * dt^2
    jac[3 * k_tot + 1] = b3 * dt2;
    if interaction {
        jac[3 * k_tot + (p_m + 3)] = th1 * dt2;
    }

    // Row 4: PIE = (b2 + b3 * t0) * th1 * dt
    jac[4 * k_tot + 1] = (b2 + b3 * t0) * dt;
    jac[4 * k_tot + (p_m + 2)] = th1 * dt;
    if interaction {
        jac[4 * k_tot + (p_m + 3)] = th1 * t0 * dt;
    }

    // Row 0: TE = sum of rows 1..=4
    for col in 0..k_tot {
        jac[col] =
            jac[k_tot + col] + jac[2 * k_tot + col] + jac[3 * k_tot + col] + jac[4 * k_tot + col];
    }

    ([te, cde, int_ref, int_med, pie], jac)
}

/// Estimates VanderWeele (2014) 4-way interaction-mediation decomposition (`med4way`).
pub fn estimate_med4way(data: &MediationDataset, cfg: &Med4WayConfig) -> Result<Med4WayResult> {
    let n = data.validate(cfg.outcome_family, cfg.mediator_family)?;
    let z_crit = validate_common_config(
        cfg.t0,
        cfg.t1,
        cfg.conf_level,
        cfg.vce_mode,
        cfg.bootstrap_reps,
    )?;
    if let Some(ref xc) = cfg.at_covariates {
        if xc.len() != data.p_x {
            return Err(MediateError::DimensionMismatch(format!(
                "at_covariates length {} does not match p_x = {}",
                xc.len(),
                data.p_x
            )));
        }
        if xc.iter().any(|v| !v.is_finite()) {
            return Err(MediateError::InvalidInput(
                "at_covariates contains non-finite value".to_string(),
            ));
        }
    }
    let threads = resolve_threads(cfg.threads);

    let w_sum: f64 = match data.weights.as_deref() {
        Some(w) => w.iter().sum(),
        None => n as f64,
    };
    let w_norm: Vec<f64> = match data.weights.as_deref() {
        Some(w) => w.iter().map(|&wi| wi / w_sum).collect(),
        None => vec![1.0 / (n as f64); n],
    };

    let linear = cfg.outcome_family == OutcomeFamily::Linear
        && cfg.mediator_family == MediatorFamily::Linear;
    cfg.vce_mode.check(n, data.clusters.as_deref(), linear)?;
    if !cfg.m_control.is_finite() {
        return Err(MediateError::InvalidInput("nonfinite control".into()));
    }
    let (mut med, mut outcome) = fit_single_mediator_and_outcome(
        data,
        cfg.outcome_family,
        cfg.mediator_family,
        cfg.interaction,
        cfg.cox_ties,
    )?;
    crate::vce::adjust_single(cfg.vce_mode, data, cfg.interaction, &mut med, &mut outcome)?;
    let surv_horizon = resolve_survival_horizon(&outcome, &data.y, cfg.survival_horizon)?;
    let cox_ref = match &outcome {
        crate::counterfactual::FittedOutcome::Survival(sf)
            if sf.kind == crate::survival::SurvivalKind::CoxPh =>
        {
            Some(sf)
        }
        _ => None,
    };

    // Fast exact closed-form analytical path for Linear outcome x Linear mediator with DeltaMethod
    if cfg.outcome_family == OutcomeFamily::Linear
        && cfg.mediator_family == MediatorFamily::Linear
        && cfg.vce_mode == VceMode::DeltaMethod
    {
        let x_bar = match cfg.at_covariates {
            Some(ref xc) => xc.clone(),
            None => {
                let mut xb = vec![0.0; data.p_x];
                for (i, &wi) in w_norm.iter().enumerate().take(n) {
                    for (j, slot) in xb.iter_mut().enumerate().take(data.p_x) {
                        *slot += wi * data.x[i * data.p_x + j];
                    }
                }
                xb
            }
        };
        let p_m = med.fit.p;
        let p_y = outcome.k_params();
        let k_tot = p_m + p_y;
        let (est5, jac5) = linear_linear_exact_4way(
            &med.fit.beta,
            outcome.beta(),
            &x_bar,
            data.p_x,
            cfg.interaction,
            cfg.t0,
            cfg.t1,
            cfg.m_control,
        );

        let mut v_th = vec![0.0; k_tot * k_tot];
        let vm = if cfg.robust_se {
            &med.fit.vce_robust
        } else {
            &med.fit.bread_inv
        };
        let sm = if cfg.robust_se { 1.0 } else { med.fit.sigma2 };
        for r in 0..p_m {
            for c in 0..p_m {
                v_th[r * k_tot + c] = sm * vm[r * p_m + c];
            }
        }
        let vy = if cfg.robust_se {
            outcome.vce_robust()
        } else {
            outcome.bread_inv()
        };
        let sy = if cfg.robust_se {
            1.0
        } else if let crate::counterfactual::FittedOutcome::Glm(ref g) = outcome {
            g.sigma2
        } else {
            1.0
        };
        for r in 0..p_y {
            for c in 0..p_y {
                v_th[(p_m + r) * k_tot + (p_m + c)] = sy * vy[r * p_y + c];
            }
        }

        let v5 = sandwich_aba_t(&jac5, 5, k_tot, &v_th)?;

        let te = est5[0];
        let cde = est5[1];
        let int_ref = est5[2];
        let int_med = est5[3];
        let pie = est5[4];
        let denom = if te.abs() > 1e-12 { te } else { f64::NAN };
        let vals12 = [
            te,
            cde,
            int_ref,
            int_med,
            pie,
            cde / denom,
            int_ref / denom,
            int_med / denom,
            pie / denom,
            (int_med + pie) / denom,
            (int_ref + int_med) / denom,
            (te - cde) / denom,
        ];

        // Jacobian of 12 quantities wrt 5 base effects [TE, CDE, INT_ref, INT_med, PIE]
        let mut j_12_5 = vec![0.0; 12 * 5];
        for i in 0..5 {
            j_12_5[i * 5 + i] = 1.0;
        }
        if te.abs() > 1e-12 {
            let it = 1.0 / te;
            let it2 = it * it;
            for idx in 0..4 {
                let row = 5 + idx;
                let comp = est5[1 + idx];
                j_12_5[row * 5] = -comp * it2;
                j_12_5[row * 5 + (1 + idx)] = it;
            }
            // Prop_Mediated = (INT_med + PIE) / TE
            j_12_5[9 * 5] = -(int_med + pie) * it2;
            j_12_5[9 * 5 + 3] = it;
            j_12_5[9 * 5 + 4] = it;
            // Prop_Interaction = (INT_ref + INT_med) / TE
            j_12_5[10 * 5] = -(int_ref + int_med) * it2;
            j_12_5[10 * 5 + 2] = it;
            j_12_5[10 * 5 + 3] = it;
            // Prop_Eliminated = (TE - CDE) / TE = 1 - CDE / TE
            j_12_5[11 * 5] = cde * it2;
            j_12_5[11 * 5 + 1] = -it;
        }
        let v12 = sandwich_aba_t(&j_12_5, 12, 5, &v5)?;
        let names = [
            "TE",
            "CDE",
            "INT_ref",
            "INT_med",
            "PIE",
            "Prop_CDE",
            "Prop_INT_ref",
            "Prop_INT_med",
            "Prop_PIE",
            "Prop_Mediated",
            "Prop_Interaction",
            "Prop_Eliminated",
        ];
        let decomposition = names
            .iter()
            .enumerate()
            .map(|(i, &nm)| {
                if vals12[i].is_nan() {
                    EffectEstimate {
                        name: nm.to_string(),
                        estimate: f64::NAN,
                        std_error: f64::NAN,
                        z_stat: f64::NAN,
                        p_value: f64::NAN,
                        ci_low: f64::NAN,
                        ci_high: f64::NAN,
                    }
                } else {
                    EffectEstimate::from_est_se(
                        nm,
                        vals12[i],
                        v12[i * 12 + i].max(0.0).sqrt(),
                        z_crit,
                    )
                }
            })
            .collect();

        return Ok(Med4WayResult {
            n_obs: n,
            outcome_family: cfg.outcome_family,
            mediator_family: cfg.mediator_family,
            vce_mode: cfg.vce_mode,
            decomposition,
            excess_ratio_decomposition: Vec::new(),
            identity_residual: (te - (cde + int_ref + int_med + pie)).abs(),
            threads_used: threads,
        });
    }

    // General path supporting all 32 outcome-mediator pairings, IF / DeltaMethod / Bootstrap, and excess-ratio
    let has_sig = cfg.mediator_family == MediatorFamily::Linear;
    let p_m = med.fit.p;
    let k_m = p_m + usize::from(has_sig);
    let k_y = outcome.k_params();
    let k_tot = k_m + k_y;

    let mut theta = Vec::with_capacity(k_tot);
    theta.extend_from_slice(&med.fit.beta);
    if has_sig {
        theta.push(med.fit.sigma2.sqrt());
    }
    theta.extend_from_slice(outcome.beta());
    if let Some(aux) = outcome.aux_param() {
        theta.push(aux);
    }

    let need_obs = cfg.vce_mode.uses_scores() && cfg.at_covariates.is_none();
    let (pom_means, obs_poms) = eval_single_poms(
        &data.x,
        n,
        data.p_x,
        &w_norm,
        cfg.outcome_family,
        cfg.mediator_family,
        &theta[..p_m],
        if has_sig { theta[p_m] } else { 0.0 },
        &theta[k_m..k_m + outcome.beta().len()],
        outcome.aux_param().unwrap_or(0.0),
        cox_ref,
        cfg.survival_target,
        surv_horizon,
        cfg.interaction,
        cfg.t0,
        cfg.t1,
        cfg.m_control,
        cfg.at_covariates.as_deref(),
        threads,
        need_obs,
    );

    if pom_means.iter().any(|v| !v.is_finite()) {
        return Err(MediateError::NumericalError(
            "nonfinite potential outcome".into(),
        ));
    }
    let mut j_pom = vec![0.0; 6 * k_tot];
    if linear && cfg.vce_mode != VceMode::Bootstrap {
        crate::mediate::linear_jacobian(
            &mut j_pom,
            data,
            &w_norm,
            cfg.at_covariates.as_deref(),
            &med.fit.beta,
            outcome.beta(),
            cfg.interaction,
            cfg.t0,
            cfg.t1,
            cfg.m_control,
        );
    } else if cfg.vce_mode != VceMode::Bootstrap {
        let mut th_p = theta.clone();
        let mut th_m = theta.clone();
        for col in 0..k_tot {
            let h = 1e-6 * (1.0 + theta[col].abs());
            th_p[col] = theta[col] + h;
            th_m[col] = theta[col] - h;
            if has_sig && col == p_m && th_m[col] <= 1e-9 {
                th_m[col] = (theta[col] * 0.5).max(1e-9);
            }
            let step = th_p[col] - th_m[col];
            let (vp, _) = eval_single_poms(
                &data.x,
                n,
                data.p_x,
                &w_norm,
                cfg.outcome_family,
                cfg.mediator_family,
                &th_p[..p_m],
                if has_sig { th_p[p_m] } else { 0.0 },
                &th_p[k_m..k_m + outcome.beta().len()],
                if outcome.aux_param().is_some() {
                    th_p[k_tot - 1]
                } else {
                    0.0
                },
                cox_ref,
                cfg.survival_target,
                surv_horizon,
                cfg.interaction,
                cfg.t0,
                cfg.t1,
                cfg.m_control,
                cfg.at_covariates.as_deref(),
                threads,
                false,
            );
            let (vm, _) = eval_single_poms(
                &data.x,
                n,
                data.p_x,
                &w_norm,
                cfg.outcome_family,
                cfg.mediator_family,
                &th_m[..p_m],
                if has_sig { th_m[p_m] } else { 0.0 },
                &th_m[k_m..k_m + outcome.beta().len()],
                if outcome.aux_param().is_some() {
                    th_m[k_tot - 1]
                } else {
                    0.0
                },
                cox_ref,
                cfg.survival_target,
                surv_horizon,
                cfg.interaction,
                cfg.t0,
                cfg.t1,
                cfg.m_control,
                cfg.at_covariates.as_deref(),
                threads,
                false,
            );
            for r in 0..6 {
                j_pom[r * k_tot + col] = (vp[r] - vm[r]) / step;
            }
            th_p[col] = theta[col];
            th_m[col] = theta[col];
        }
    }

    crate::vce::finite(&j_pom)?;
    let v_pom = match cfg.vce_mode {
        mode if mode.uses_scores() => {
            let mut if_pom = vec![0.0; n * 6];
            let sig_mle = med.fit.sigma2_mle;
            let sig_std = med.fit.sigma2.sqrt().max(1e-12);
            let inv_w_sum = 1.0 / w_sum;
            let mut if_th = vec![0.; k_tot];
            let sm = mode.score_scale(n, p_m);
            let sy = mode.score_scale(n, k_y);
            for i in 0..n {
                matvec(
                    &med.fit.bread_inv,
                    &med.fit.scores[i * p_m..(i + 1) * p_m],
                    &mut if_th[..p_m],
                    sm,
                );
                matvec(
                    outcome.bread_inv(),
                    &outcome.scores()[i * k_y..(i + 1) * k_y],
                    &mut if_th[k_m..],
                    sy,
                );
                if cfg.mediator_family == MediatorFamily::Linear {
                    let wi = data.weights.as_deref().map_or(1., |w| w[i]);
                    let r = data.m[i] - med.fit.mu[i];
                    let df = n as f64 / (n - p_m) as f64;
                    if_th[p_m] = sm * df * wi * (r * r - sig_mle) * inv_w_sum / (2. * sig_std);
                }
                for r in 0..6 {
                    let empirical = if need_obs {
                        w_norm[i] * (obs_poms[i * 6 + r] - pom_means[r])
                    } else {
                        0.
                    };
                    if_pom[i * 6 + r] = empirical + dot(&j_pom[r * k_tot..(r + 1) * k_tot], &if_th);
                }
            }
            crate::mediate::covariance_from_influence(&if_pom, n, 6, data.clusters.as_deref(), mode)
                .0
        }
        VceMode::DeltaMethod => {
            let mut v_th = vec![0.0; k_tot * k_tot];
            let vm = if cfg.robust_se {
                &med.fit.vce_robust
            } else {
                &med.fit.bread_inv
            };
            let sm = if !cfg.robust_se && cfg.mediator_family == MediatorFamily::Linear {
                med.fit.sigma2
            } else {
                1.0
            };
            for r in 0..p_m {
                for c in 0..p_m {
                    v_th[r * k_tot + c] = sm * vm[r * p_m + c];
                }
            }
            if has_sig {
                v_th[p_m * k_tot + p_m] = med.fit.sigma2 / (2.0 * ((n - p_m) as f64));
            }
            let vy = if cfg.robust_se {
                outcome.vce_robust()
            } else {
                outcome.bread_inv()
            };
            let sy = if !cfg.robust_se && cfg.outcome_family == OutcomeFamily::Linear {
                if let crate::counterfactual::FittedOutcome::Glm(ref g) = outcome {
                    g.sigma2
                } else {
                    1.0
                }
            } else {
                1.0
            };
            for r in 0..k_y {
                for c in 0..k_y {
                    v_th[(k_m + r) * k_tot + (k_m + c)] = sy * vy[r * k_y + c];
                }
            }
            sandwich_aba_t(&j_pom, 6, k_tot, &v_th)?
        }
        _ => {
            let cluster_groups = group_cluster_indices(data.clusters.as_deref());
            let reps = cfg.bootstrap_reps;
            let n_workers = threads.min(reps).max(1);
            let chunk_sz = reps.div_ceil(n_workers);
            let mut rep_poms: Vec<[f64; 6]> = vec![[f64::NAN; 6]; reps];
            std::thread::scope(|scope| {
                let mut rem = rep_poms.as_mut_slice();
                let mut offset = 0usize;
                for _ in 0..n_workers {
                    if rem.is_empty() {
                        break;
                    }
                    let take = chunk_sz.min(rem.len());
                    let (head, tail) = rem.split_at_mut(take);
                    rem = tail;
                    let c_groups = cluster_groups.as_deref();
                    scope.spawn(move || {
                        for (local_i, slot) in head.iter_mut().enumerate() {
                            let rep_idx = offset + local_i;
                            let mut rng = FastRng::from_seed(
                                cfg.seed ^ (rep_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                            );
                            let idxs =
                                resample_indices(n, data.clusters.as_deref(), c_groups, &mut rng);
                            let nb = idxs.len();
                            let mut by = Vec::with_capacity(nb);
                            let mut bm = Vec::with_capacity(nb);
                            let mut bt = Vec::with_capacity(nb);
                            let mut bx = Vec::with_capacity(nb * data.p_x);
                            let mut bev = data.event.as_ref().map(|_| Vec::with_capacity(nb));
                            let mut bw = data.weights.as_ref().map(|_| Vec::with_capacity(nb));
                            for &idx in &idxs {
                                by.push(data.y[idx]);
                                bm.push(data.m[idx]);
                                bt.push(data.t[idx]);
                                bx.extend_from_slice(&data.x[idx * data.p_x..(idx + 1) * data.p_x]);
                                if let (Some(ref mut d), Some(ref s)) = (&mut bev, &data.event) {
                                    d.push(s[idx]);
                                }
                                if let (Some(ref mut d), Some(ref s)) = (&mut bw, &data.weights) {
                                    d.push(s[idx]);
                                }
                            }
                            let bdata = MediationDataset {
                                y: by,
                                event: bev,
                                m: bm,
                                t: bt,
                                x: bx,
                                p_x: data.p_x,
                                weights: bw,
                                clusters: None,
                            };
                            if let Ok((bmed, bout)) = fit_single_mediator_and_outcome(
                                &bdata,
                                cfg.outcome_family,
                                cfg.mediator_family,
                                cfg.interaction,
                                cfg.cox_ties,
                            ) {
                                let bw_sum: f64 = match bdata.weights.as_deref() {
                                    Some(w) => w.iter().sum(),
                                    None => nb as f64,
                                };
                                let bw_norm: Vec<f64> = match bdata.weights.as_deref() {
                                    Some(w) => w.iter().map(|&wi| wi / bw_sum).collect(),
                                    None => vec![1.0 / (nb as f64); nb],
                                };
                                let bcox = match &bout {
                                    crate::counterfactual::FittedOutcome::Survival(sf)
                                        if sf.kind == crate::survival::SurvivalKind::CoxPh =>
                                    {
                                        Some(sf)
                                    }
                                    _ => None,
                                };
                                let (bp, _) = eval_single_poms(
                                    &bdata.x,
                                    nb,
                                    bdata.p_x,
                                    &bw_norm,
                                    cfg.outcome_family,
                                    cfg.mediator_family,
                                    &bmed.fit.beta,
                                    if cfg.mediator_family == MediatorFamily::Linear {
                                        bmed.fit.sigma2.sqrt()
                                    } else {
                                        0.0
                                    },
                                    bout.beta(),
                                    bout.aux_param().unwrap_or(0.0),
                                    bcox,
                                    cfg.survival_target,
                                    surv_horizon,
                                    cfg.interaction,
                                    cfg.t0,
                                    cfg.t1,
                                    cfg.m_control,
                                    cfg.at_covariates.as_deref(),
                                    1,
                                    false,
                                );
                                *slot = bp;
                            }
                        }
                    });
                    offset += take;
                }
            });
            let valid: Vec<[f64; 6]> = rep_poms
                .into_iter()
                .filter(|r| r.iter().all(|v| v.is_finite()))
                .collect();
            if valid.len() < 2 || valid.len() * 10 < reps * 9 {
                return Err(MediateError::ConvergenceFailure(
                    "too few successful bootstrap replicates in med4way".to_string(),
                ));
            }
            let m_rep = valid.len() as f64;
            let mut mean_r = [0.0; 6];
            for r in &valid {
                for j in 0..6 {
                    mean_r[j] += r[j] / m_rep;
                }
            }
            let mut cov = vec![0.0; 36];
            for r in &valid {
                for j in 0..6 {
                    for k in j..6 {
                        cov[j * 6 + k] += (r[j] - mean_r[j]) * (r[k] - mean_r[k]) / (m_rep - 1.0);
                    }
                }
            }
            for j in 0..6 {
                for k in 0..j {
                    cov[j * 6 + k] = cov[k * 6 + j];
                }
            }
            cov
        }
    };

    crate::vce::finite(&v_pom)?;
    // Derive 12 decomposition metrics and Jacobian wrt 6 POMs [Y00, Y10, Y01, Y11, c1, c0]
    let vals12 = derive_4way_from_poms(&pom_means);
    let mut j12 = vec![0.0; 12 * 6];
    // Additive contrasts are linear, proportions use the quotient rule.
    let contrasts = [
        [-1., 0., 0., 1., 0., 0.],
        [0., 0., 0., 0., 1., -1.],
        [-1., 1., 0., 0., -1., 1.],
        [1., -1., -1., 1., 0., 0.],
        [-1., 0., 1., 0., 0., 0.],
    ];
    for (row, contrast) in j12.as_chunks_mut::<6>().0.iter_mut().zip(contrasts) {
        row.copy_from_slice(&contrast);
    }
    if vals12[0].abs() > 1e-12 {
        for (r, (a, b)) in [
            (1, None),
            (2, None),
            (3, None),
            (4, None),
            (3, Some(4)),
            (2, Some(3)),
            (0, None),
        ]
        .into_iter()
        .enumerate()
        {
            for col in 0..6 {
                let extra = if r == 6 {
                    -contrasts[1][col]
                } else {
                    b.map_or(0., |j: usize| contrasts[j][col])
                };
                j12[(5 + r) * 6 + col] =
                    (contrasts[a][col] + extra - vals12[5 + r] * contrasts[0][col]) / vals12[0];
            }
        }
    }
    let v12 = sandwich_aba_t(&j12, 12, 6, &v_pom)?;
    let names = [
        "TE",
        "CDE",
        "INT_ref",
        "INT_med",
        "PIE",
        "Prop_CDE",
        "Prop_INT_ref",
        "Prop_INT_med",
        "Prop_PIE",
        "Prop_Mediated",
        "Prop_Interaction",
        "Prop_Eliminated",
    ];
    let decomposition = names
        .iter()
        .enumerate()
        .map(|(i, &nm)| {
            if vals12[i].is_nan() {
                EffectEstimate {
                    name: nm.to_string(),
                    estimate: f64::NAN,
                    std_error: f64::NAN,
                    z_stat: f64::NAN,
                    p_value: f64::NAN,
                    ci_low: f64::NAN,
                    ci_high: f64::NAN,
                }
            } else {
                EffectEstimate::from_est_se(nm, vals12[i], v12[i * 12 + i].max(0.0).sqrt(), z_crit)
            }
        })
        .collect();

    // Excess Relative Risk decomposition (ER_TE = ER_CDE + ER_INT_ref + ER_INT_med + ER_PIE) when Y00 > 0
    let mut excess_ratio_decomposition = Vec::new();
    let supports_er = cfg.outcome_family.is_binary()
        || cfg.outcome_family == OutcomeFamily::Poisson
        || (cfg.outcome_family.is_survival() && cfg.survival_target != SurvivalTarget::LogHazard);
    if supports_er && pom_means[0] > 1e-12 {
        let er_names = ["ER_TE", "ER_CDE", "ER_INT_ref", "ER_INT_med", "ER_PIE"];
        for (idx, &nm) in er_names.iter().enumerate() {
            let val = vals12[idx] / pom_means[0];
            // Gradient of (vals12[idx] / Y00) wrt POMs = (j12[idx] * Y00 - vals12[idx] * e0) / Y00^2
            let mut g = [0.0; 6];
            for col in 0..6 {
                g[col] = j12[idx * 6 + col] / pom_means[0];
            }
            g[0] -= vals12[idx] / (pom_means[0] * pom_means[0]);
            let se = quad_form(&g, &v_pom, 6)?.max(0.0).sqrt();
            let z = if se > 0.0 { val / se } else { 0.0 };
            let p_val = if se > 0.0 {
                two_sided_z_pvalue(z)
            } else {
                f64::NAN
            };
            excess_ratio_decomposition.push(EffectEstimate {
                name: nm.to_string(),
                estimate: val,
                std_error: se,
                z_stat: z,
                p_value: p_val,
                ci_low: val - z_crit * se,
                ci_high: val + z_crit * se,
            });
        }
    }

    let identity_residual = (vals12[0] - (vals12[1] + vals12[2] + vals12[3] + vals12[4])).abs();

    Ok(Med4WayResult {
        n_obs: n,
        outcome_family: cfg.outcome_family,
        mediator_family: cfg.mediator_family,
        vce_mode: cfg.vce_mode,
        decomposition,
        excess_ratio_decomposition,
        identity_residual,
        threads_used: threads,
    })
}
