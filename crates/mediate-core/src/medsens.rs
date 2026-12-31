//! Imai-Keele-Tingley (2010) sequential ignorability sensitivity analysis (`medsens`):
//! sensitivity across error correlation `rho = Corr(e_M, e_Y)`, variance-explained
//! products `R^2_M * R^2_Y` (residual and total), confidence bands, and critical `rho*`
//! where the indirect effect crosses zero.
//!
//! Supports exact closed-form sensitivity (`Linear x Linear`), exact bivariate probit
//! conditional MLE (`Probit x Probit`), and control-function bias-adjusted re-estimation
//! across all `Linear`, `Probit`, `Logit`, and `Poisson` outcome-mediator pairings.

use crate::counterfactual::eval_single_counterfactual_obs;
use crate::error::{MediateError, Result};
use crate::glm::{fit_glm, GlmKind};
use crate::linalg::{
    cholesky, cholesky_invert_with_factor, cholesky_solve_with_factor, dot, quad_form,
};
use crate::mediate::{
    build_outcome_design, fit_single_mediator_and_outcome, validate_common_config,
};
use crate::models::{
    CoxTies, MediationDataset, MediatorFamily, OutcomeFamily, SurvivalTarget, VceMode,
};
use crate::special::{bivariate_norm_cdf, inv_norm_cdf, logistic, norm_cdf, norm_pdf};

/// Configuration for Imai-Keele-Tingley (2010) sequential ignorability sensitivity (`medsens`).
#[derive(Debug, Clone)]
pub struct MedsensConfig {
    /// Outcome model family (`Linear`, `Probit`, `Logit`, `Poisson`).
    pub outcome_family: OutcomeFamily,
    /// Mediator model family (`Linear`, `Probit`, `Logit`, `Poisson`).
    pub mediator_family: MediatorFamily,
    /// Include `T * M` interaction in outcome model.
    pub interaction: bool,
    /// Baseline treatment level `t0`.
    pub t0: f64,
    /// Alternative treatment level `t1`.
    pub t1: f64,
    /// Step size for `rho` grid in `(0, 0.5]` (default `0.1`).
    pub rho_step: f64,
    /// Maximum absolute correlation `rho_max` in `(0, 0.999)` (default `0.9`).
    pub rho_max: f64,
    /// Use robust VCE for sensitivity confidence bands.
    pub robust_se: bool,
    /// Confidence level in `(0, 1)`.
    pub conf_level: f64,
}

impl Default for MedsensConfig {
    fn default() -> Self {
        Self {
            outcome_family: OutcomeFamily::Linear,
            mediator_family: MediatorFamily::Linear,
            interaction: false,
            t0: 0.0,
            t1: 1.0,
            rho_step: 0.1,
            rho_max: 0.9,
            robust_se: false,
            conf_level: 0.95,
        }
    }
}

/// One grid point on the Imai-Keele-Tingley sensitivity curve.
#[derive(Debug, Clone, PartialEq)]
pub struct MedsensPoint {
    /// Sensitivity correlation `rho = Corr(e_M, e_Y)`.
    pub rho: f64,
    /// Proportion of residual variance explained product `R^2_M_tilde * R^2_Y_tilde = rho^2`.
    pub r2_tilde_product: f64,
    /// Proportion of total variance explained product `R^2_M* * R^2_Y* = rho^2 (1 - R2_M)(1 - R2_Y)`.
    pub r2_star_product: f64,
    /// Control-group ACME (`PNIE`) at `rho`.
    pub nie_control: f64,
    /// Treated-group ACME (`TNIE`) at `rho`.
    pub nie_treated: f64,
    /// Average ACME (`0.5 * (PNIE + TNIE)`) at `rho`.
    pub nie_avg: f64,
    /// Standard error of `nie_avg` at `rho`.
    pub std_error_avg: f64,
    /// Lower confidence bound of `nie_avg` at `rho`.
    pub ci_low_avg: f64,
    /// Upper confidence bound of `nie_avg` at `rho`.
    pub ci_high_avg: f64,
    /// Average ADE (`0.5 * (PNDE + TNDE)`) at `rho`.
    pub nde_avg: f64,
}

/// Complete Imai-Keele-Tingley sensitivity analysis result (`medsens`).
#[derive(Debug, Clone)]
pub struct MedsensResult {
    /// Number of observations.
    pub n_obs: usize,
    /// Baseline average NIE at `rho = 0`.
    pub baseline_nie_avg: f64,
    /// Critical correlation `rho*` where `nie_avg(rho*) = 0` (`NaN` if curve does not cross 0 in `[-rho_max, rho_max]`).
    pub rho_critical: f64,
    /// Critical residual variance-explained product `(rho*)^2`.
    pub r2_tilde_critical: f64,
    /// Critical total variance-explained product `(rho*)^2 (1 - R2_M)(1 - R2_Y)`.
    pub r2_star_critical: f64,
    /// Fitted mediator `R^2` (or pseudo-`R^2`).
    pub r2_mediator: f64,
    /// Fitted outcome `R^2` (or pseudo-`R^2`).
    pub r2_outcome: f64,
    /// Sensitivity curve evaluated across `[-rho_max, +rho_max]`.
    pub curve: Vec<MedsensPoint>,
}

#[inline]
fn poisson_cdf(m_max: isize, lam: f64) -> f64 {
    if m_max < 0 {
        return 0.0;
    }
    crate::special::gamma_q(m_max as f64 + 1., lam)
}

/// Computes latent Gaussian residual expectation `E[Z_M | M_i, T_i, X_i]` and conditional variance
/// `Var(Z_M | M_i, T_i, X_i)` for any supported mediator family.
fn compute_mediator_generalized_residuals(
    data: &MediationDataset,
    family: MediatorFamily,
    alpha_m: &[f64],
    sig_m: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = data.y.len();
    let mut lambda_z = vec![0.0; n];
    let mut var_z = vec![0.0; n];
    let mut eta_m_vec = vec![0.0; n];

    for i in 0..n {
        let xc = &data.x[i * data.p_x..(i + 1) * data.p_x];
        let eta_m = alpha_m[0] + alpha_m[1] * data.t[i] + dot(&alpha_m[2..], xc);
        eta_m_vec[i] = eta_m;
        match family {
            MediatorFamily::Linear => {
                lambda_z[i] = (data.m[i] - eta_m) / sig_m.max(1e-12);
                var_z[i] = 0.0;
            }
            MediatorFamily::Probit | MediatorFamily::Logit => {
                let p = if family == MediatorFamily::Probit {
                    norm_cdf(eta_m.clamp(-10.0, 10.0))
                } else {
                    logistic(eta_m.clamp(-30.0, 30.0))
                }
                .clamp(1e-10, 1.0 - 1e-10);
                let eta_eq = if family == MediatorFamily::Probit {
                    eta_m.clamp(-10.0, 10.0)
                } else {
                    inv_norm_cdf(p)
                };
                let phi = norm_pdf(eta_eq);
                let lam = if data.m[i] > 0.5 {
                    phi / p
                } else {
                    -phi / (1.0 - p)
                };
                lambda_z[i] = lam;
                var_z[i] = (1.0 - lam * (lam + eta_eq)).clamp(0.0, 1.0);
            }
            MediatorFamily::Poisson => {
                let rate = eta_m.clamp(-18.0, 18.0).exp();
                let m_int = data.m[i].round().max(0.0) as isize;
                let f0 = poisson_cdf(m_int - 1, rate).clamp(1e-12, 1.0 - 1e-12);
                let f1 = poisson_cdf(m_int, rate).clamp(1e-12, 1.0 - 1e-12);
                let prob = (f1 - f0).max(1e-12);
                let a = if m_int == 0 {
                    f64::NEG_INFINITY
                } else {
                    inv_norm_cdf(f0)
                };
                let b = if f1 >= 1.0 - 1e-12 {
                    f64::INFINITY
                } else {
                    inv_norm_cdf(f1)
                };
                let phi_a = if a.is_finite() { norm_pdf(a) } else { 0.0 };
                let phi_b = if b.is_finite() { norm_pdf(b) } else { 0.0 };
                let lam = (phi_a - phi_b) / prob;
                let a_phi = if a.is_finite() { a * phi_a } else { 0.0 };
                let b_phi = if b.is_finite() { b * phi_b } else { 0.0 };
                lambda_z[i] = lam;
                var_z[i] = (1.0 + (a_phi - b_phi) / prob - lam * lam).clamp(0.0, 1.0);
            }
        }
    }
    (lambda_z, var_z, eta_m_vec)
}

/// Fits exact Bivariate Probit conditional MLE `P(Y_i = 1 | M_i, T_i, X_i; rho)`
/// returning `(beta_y(rho), bread_inv_y(rho))`.
#[allow(clippy::too_many_arguments)]
fn fit_bivariate_probit_at_rho(
    dy: &[f64],
    n: usize,
    p_y: usize,
    y: &[f64],
    m: &[f64],
    eta_m: &[f64],
    w: &[f64],
    rho: f64,
    beta_init: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut beta = beta_init.to_vec();
    let one_m_r2_sqrt = (1.0 - rho * rho).max(1e-12).sqrt();

    let eval_bp = |b: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let mut ll = 0.0;
        let mut grad = vec![0.0; p_y];
        let mut info = vec![0.0; p_y * p_y];
        for i in 0..n {
            let row = &dy[i * p_y..(i + 1) * p_y];
            let ey = dot(row, b).clamp(-8.0, 8.0);
            let em = eta_m[i].clamp(-8.0, 8.0);
            let pm = norm_cdf(em).clamp(1e-10, 1.0 - 1e-10);
            let biv = bivariate_norm_cdf(ey, em, rho);
            let phi_ey = norm_pdf(ey);
            let cond_cdf = norm_cdf(((em - rho * ey) / one_m_r2_sqrt).clamp(-10.0, 10.0));

            let (p_cond, dp_deta) = if m[i] > 0.5 {
                ((biv / pm).clamp(1e-12, 1.0 - 1e-12), phi_ey * cond_cdf / pm)
            } else {
                let py_marg = norm_cdf(ey);
                let qm = 1.0 - pm;
                (
                    ((py_marg - biv) / qm).clamp(1e-12, 1.0 - 1e-12),
                    phi_ey * (1.0 - cond_cdf) / qm,
                )
            };

            let wi = w[i];
            let yi = y[i];
            ll += wi * (yi * p_cond.ln() + (1.0 - yi) * (1.0 - p_cond).ln());
            let denom = (p_cond * (1.0 - p_cond)).max(1e-12);
            let g_s = wi * ((yi - p_cond) / denom) * dp_deta;
            let fw = (wi * dp_deta * dp_deta / denom).max(1e-12);
            for j in 0..p_y {
                grad[j] += g_s * row[j];
                let fw_rj = fw * row[j];
                for k in j..p_y {
                    info[j * p_y + k] += fw_rj * row[k];
                }
            }
        }
        for j in 0..p_y {
            for k in 0..j {
                info[j * p_y + k] = info[k * p_y + j];
            }
        }
        (ll, grad, info)
    };

    for _ in 0..25 {
        let (ll_cur, grad, mut info) = eval_bp(&beta);
        let max_g = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        if max_g < 1e-8 {
            break;
        }
        let chol = match cholesky(&info, p_y) {
            Ok(c) => c,
            Err(_) => {
                for j in 0..p_y {
                    info[j * p_y + j] += 1e-5;
                }
                cholesky(&info, p_y)?
            }
        };
        let step = cholesky_solve_with_factor(&chol, p_y, &grad)?;
        let mut alpha = 1.0;
        let mut cand = vec![0.0; p_y];
        let mut accepted = false;
        for _ in 0..15 {
            for j in 0..p_y {
                cand[j] = beta[j] + alpha * step[j];
            }
            let (ll_c, _, _) = eval_bp(&cand);
            if ll_c.is_finite() && ll_c >= ll_cur - 1e-11 {
                beta = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let (_, _, mut info) = eval_bp(&beta);
    let chol = match cholesky(&info, p_y) {
        Ok(c) => c,
        Err(_) => {
            for j in 0..p_y {
                info[j * p_y + j] += 1e-5;
            }
            cholesky(&info, p_y)?
        }
    };
    let bread_inv = cholesky_invert_with_factor(&chol, p_y)?;
    Ok((beta, bread_inv))
}

/// Computes Imai-Keele-Tingley (2010) sensitivity analysis (`medsens`).
pub fn estimate_medsens(data: &MediationDataset, cfg: &MedsensConfig) -> Result<MedsensResult> {
    let n = data.validate(cfg.outcome_family, cfg.mediator_family)?;
    let z_crit = validate_common_config(cfg.t0, cfg.t1, cfg.conf_level, VceMode::DeltaMethod, 200)?;
    if !cfg.rho_step.is_finite() || cfg.rho_step <= 0.0 || cfg.rho_step > 0.5 {
        return Err(MediateError::InvalidInput(format!(
            "rho_step must be in (0, 0.5], got {}",
            cfg.rho_step
        )));
    }
    if !cfg.rho_max.is_finite() || cfg.rho_max <= 0.0 || cfg.rho_max >= 0.999 {
        return Err(MediateError::InvalidInput(format!(
            "rho_max must be in (0, 0.999), got {}",
            cfg.rho_max
        )));
    }
    if cfg.outcome_family.is_survival() {
        return Err(MediateError::InvalidInput(
            "medsens supports Linear, Logit, Probit, and Poisson outcome families".to_string(),
        ));
    }

    let (med, outcome) = fit_single_mediator_and_outcome(
        data,
        cfg.outcome_family,
        cfg.mediator_family,
        cfg.interaction,
        CoxTies::Breslow,
    )?;

    let out_glm = match outcome {
        crate::counterfactual::FittedOutcome::Glm(ref g) => g,
        _ => {
            return Err(MediateError::InvalidInput(
                "medsens requires GLM outcome".to_string(),
            ))
        }
    };

    let r2_m = med.fit.r2;
    let r2_y = out_glm.r2;
    let unexpl_prod = (1.0 - r2_m).max(0.0) * (1.0 - r2_y).max(0.0);

    // Build symmetric rho grid around 0.0 with floating-point tolerance
    if cfg.rho_max / cfg.rho_step > 1_000_000. {
        return Err(MediateError::InvalidInput(
            "rho grid exceeds one million steps per side".into(),
        ));
    }
    let steps = (cfg.rho_max / cfg.rho_step + 1e-9).floor() as isize;
    let mut rhos = Vec::with_capacity((2 * steps + 1) as usize);
    for k in -steps..=steps {
        let r = ((k as f64) * cfg.rho_step).clamp(-cfg.rho_max, cfg.rho_max);
        rhos.push(if r.abs() < 1e-12 { 0.0 } else { r });
    }

    if steps == 0 || rhos[0] > -cfg.rho_max + 1e-12 {
        rhos.insert(0, -cfg.rho_max);
        rhos.push(cfg.rho_max);
    }
    let w_sum: f64 = match data.weights.as_deref() {
        Some(w) => w.iter().sum(),
        None => n as f64,
    };
    let w_norm: Vec<f64> = match data.weights.as_deref() {
        Some(w) => w.iter().map(|&wi| wi / w_sum).collect(),
        None => vec![1.0 / (n as f64); n],
    };

    // Exact closed-form Imai-Keele-Yamamoto (2010) sensitivity for Linear outcome x Linear mediator
    if cfg.outcome_family == OutcomeFamily::Linear && cfg.mediator_family == MediatorFamily::Linear
    {
        let alpha1 = med.fit.beta[1];
        let sig_m = med.fit.sigma2.sqrt();
        let sig_y_ols = out_glm.sigma2.sqrt();
        let b1 = out_glm.beta[1];
        let b2 = out_glm.beta[2];
        let b3 = if cfg.interaction {
            out_glm.beta[3]
        } else {
            0.0
        };
        let dt = cfg.t1 - cfg.t0;

        let p_m = med.fit.p;
        let p_y = out_glm.p;
        let var_alpha1 = if cfg.robust_se {
            med.fit.vce_robust[p_m + 1]
        } else {
            med.fit.sigma2 * med.fit.bread_inv[p_m + 1]
        };
        let vy = if cfg.robust_se {
            &out_glm.vce_robust
        } else {
            &out_glm.bread_inv
        };
        let sy = if cfg.robust_se { 1.0 } else { out_glm.sigma2 };
        let var_b2 = sy * vy[2 * p_y + 2];
        let (var_b3, cov_b2_b3) = if cfg.interaction {
            (sy * vy[3 * p_y + 3], sy * vy[2 * p_y + 3])
        } else {
            (0.0, 0.0)
        };
        let t_avg = 0.5 * (cfg.t0 + cfg.t1);
        let var_b2_avg = var_b2 + t_avg * t_avg * var_b3 + 2.0 * t_avg * cov_b2_b3;

        let mut x_bar = vec![0.0; data.p_x];
        for (i, &wi) in w_norm.iter().enumerate().take(n) {
            for (j, slot) in x_bar.iter_mut().enumerate().take(data.p_x) {
                *slot += wi * data.x[i * data.p_x + j];
            }
        }
        let m_t0 = med.fit.beta[0] + alpha1 * cfg.t0 + dot(&med.fit.beta[2..], &x_bar);
        let m_t1 = med.fit.beta[0] + alpha1 * cfg.t1 + dot(&med.fit.beta[2..], &x_bar);
        let m_avg = 0.5 * (m_t0 + m_t1);

        let eval_at_rho = |rho: f64| -> MedsensPoint {
            let one_minus_r2 = (1.0 - rho * rho).max(1e-12);
            let bias = rho * sig_y_ols / (sig_m * one_minus_r2.sqrt());
            let b2_rho = b2 - bias;
            let nie_ctrl = alpha1 * (b2_rho + b3 * cfg.t0) * dt;
            let nie_trt = alpha1 * (b2_rho + b3 * cfg.t1) * dt;
            let nie_avg = 0.5 * (nie_ctrl + nie_trt);
            let te_obs = (b1 + b3 * m_avg) * dt + alpha1 * (b2 + b3 * t_avg) * dt;
            let nde_avg = te_obs - nie_avg;

            let g_alpha1 = (b2_rho + b3 * t_avg) * dt;
            let g_b2_avg = alpha1 * dt;
            let var_nie = g_alpha1 * g_alpha1 * var_alpha1 + g_b2_avg * g_b2_avg * var_b2_avg;
            let se_avg = var_nie.max(0.0).sqrt();

            MedsensPoint {
                rho,
                r2_tilde_product: rho * rho,
                r2_star_product: rho * rho * unexpl_prod,
                nie_control: nie_ctrl,
                nie_treated: nie_trt,
                nie_avg,
                std_error_avg: se_avg,
                ci_low_avg: nie_avg - z_crit * se_avg,
                ci_high_avg: nie_avg + z_crit * se_avg,
                nde_avg,
            }
        };

        let curve: Vec<MedsensPoint> = rhos.into_iter().map(eval_at_rho).collect();
        let b2_avg_ols = b2 + b3 * t_avg;
        let baseline_nie_avg = alpha1 * b2_avg_ols * dt;
        let c = (b2_avg_ols * sig_m) / sig_y_ols.max(1e-15);
        let root = c / c.hypot(1.);
        let rho_critical = if alpha1 == 0. || root.abs() > cfg.rho_max {
            f64::NAN
        } else {
            root
        };
        let r2_tilde_critical = rho_critical * rho_critical;
        let r2_star_critical = r2_tilde_critical * unexpl_prod;

        return Ok(MedsensResult {
            n_obs: n,
            baseline_nie_avg,
            rho_critical,
            r2_tilde_critical,
            r2_star_critical,
            r2_mediator: r2_m,
            r2_outcome: r2_y,
            curve,
        });
    }

    // General identifying control-function / bivariate-probit estimation at each rho
    let sig_m = if cfg.mediator_family == MediatorFamily::Linear {
        med.fit.sigma2.sqrt()
    } else {
        1.0
    };
    let (lambda_z, var_z, eta_m_vec) =
        compute_mediator_generalized_residuals(data, cfg.mediator_family, &med.fit.beta, sig_m);
    let mean_var_z: f64 = w_norm
        .iter()
        .zip(var_z.iter())
        .map(|(&wi, &vi)| wi * vi)
        .sum();
    let dy = build_outcome_design(&data.t, &data.m, &data.x, n, data.p_x, cfg.interaction);
    let p_m = med.fit.p;
    let p_y = out_glm.p;
    let k_tot = p_m + p_y;
    let unit_w = vec![1.0; n];
    let w_slice = data.weights.as_deref().unwrap_or(&unit_w);

    let fit_outcome_at_rho = |rho: f64| -> Result<(Vec<f64>, Vec<f64>)> {
        if rho.abs() < 1e-12 {
            let vy = if cfg.robust_se {
                out_glm.vce_robust.clone()
            } else if cfg.outcome_family == OutcomeFamily::Linear {
                out_glm
                    .bread_inv
                    .iter()
                    .map(|&v| v * out_glm.sigma2)
                    .collect()
            } else {
                out_glm.bread_inv.clone()
            };
            return Ok((out_glm.beta.clone(), vy));
        }

        let one_m_r2_sqrt = (1.0 - rho * rho).max(1e-12).sqrt();
        match (cfg.outcome_family, cfg.mediator_family) {
            (OutcomeFamily::Linear, _) => {
                // Fixed-point control-function OLS:
                // E[Y | T, M, X] = X_y' beta(rho) + rho * sigma_Y(rho) * E[Z_M | M, T, X]
                let denom_var = (1.0 - rho * rho * (1.0 - mean_var_z)).max(1e-8).sqrt();
                let mut sig_y = out_glm.sigma2.sqrt() / denom_var;
                let mut last_fit = out_glm.clone();
                for _ in 0..8 {
                    let y_adj: Vec<f64> = data
                        .y
                        .iter()
                        .zip(lambda_z.iter())
                        .map(|(&yi, &lzi)| yi - rho * sig_y * lzi)
                        .collect();
                    last_fit = fit_glm(
                        GlmKind::Linear,
                        &dy,
                        n,
                        p_y,
                        &y_adj,
                        data.weights.as_deref(),
                        None,
                    )?;
                    let next_sig = last_fit.sigma2.sqrt() / denom_var;
                    let converged = (next_sig - sig_y).abs() < 1e-12;
                    sig_y = next_sig;
                    if converged {
                        break;
                    }
                }
                let vy = if cfg.robust_se {
                    last_fit.vce_robust
                } else {
                    last_fit
                        .bread_inv
                        .iter()
                        .map(|&v| v * last_fit.sigma2)
                        .collect()
                };
                Ok((last_fit.beta, vy))
            }
            (OutcomeFamily::Probit, MediatorFamily::Probit) => fit_bivariate_probit_at_rho(
                &dy,
                n,
                p_y,
                &data.y,
                &data.m,
                &eta_m_vec,
                w_slice,
                rho,
                &out_glm.beta,
            ),
            (OutcomeFamily::Probit, _) => {
                let offset: Vec<f64> = lambda_z
                    .iter()
                    .map(|&lz| (rho / one_m_r2_sqrt) * lz)
                    .collect();
                let fit = fit_glm(
                    GlmKind::Probit,
                    &dy,
                    n,
                    p_y,
                    &data.y,
                    data.weights.as_deref(),
                    Some(&offset),
                )?;
                let beta: Vec<f64> = fit.beta.iter().map(|&g| g * one_m_r2_sqrt).collect();
                let scale_v = 1.0 - rho * rho;
                let vy_src = if cfg.robust_se {
                    &fit.vce_robust
                } else {
                    &fit.bread_inv
                };
                let vy = vy_src.iter().map(|&v| v * scale_v).collect();
                Ok((beta, vy))
            }
            (OutcomeFamily::Logit, _) => {
                let scale_l = std::f64::consts::PI / 3.0_f64.sqrt();
                let offset: Vec<f64> = lambda_z
                    .iter()
                    .map(|&lz| (rho * scale_l / one_m_r2_sqrt) * lz)
                    .collect();
                let fit = fit_glm(
                    GlmKind::Logit,
                    &dy,
                    n,
                    p_y,
                    &data.y,
                    data.weights.as_deref(),
                    Some(&offset),
                )?;
                let beta: Vec<f64> = fit.beta.iter().map(|&g| g * one_m_r2_sqrt).collect();
                let scale_v = 1.0 - rho * rho;
                let vy_src = if cfg.robust_se {
                    &fit.vce_robust
                } else {
                    &fit.bread_inv
                };
                let vy = vy_src.iter().map(|&v| v * scale_v).collect();
                Ok((beta, vy))
            }
            (OutcomeFamily::Poisson, _) => {
                let offset: Vec<f64> = lambda_z.iter().map(|&lz| rho * lz).collect();
                let fit = fit_glm(
                    GlmKind::Poisson,
                    &dy,
                    n,
                    p_y,
                    &data.y,
                    data.weights.as_deref(),
                    Some(&offset),
                )?;
                let vy = if cfg.robust_se {
                    fit.vce_robust
                } else {
                    fit.bread_inv
                };
                Ok((fit.beta, vy))
            }
            _ => Err(MediateError::InvalidInput(
                "unsupported outcome family in medsens".to_string(),
            )),
        }
    };

    let eval_effects_for_params = |alpha_m: &[f64], beta_y: &[f64]| -> (f64, f64, f64, f64) {
        let mut y00 = 0.0;
        let mut y10 = 0.0;
        let mut y01 = 0.0;
        let mut y11 = 0.0;
        for (i, &wi) in w_norm.iter().enumerate().take(n) {
            let xc = &data.x[i * data.p_x..(i + 1) * data.p_x];
            y00 += wi
                * eval_single_counterfactual_obs(
                    cfg.outcome_family,
                    cfg.mediator_family,
                    alpha_m,
                    sig_m,
                    beta_y,
                    0.0,
                    None,
                    SurvivalTarget::ExpectedTime,
                    1.0,
                    cfg.interaction,
                    cfg.t0,
                    cfg.t0,
                    xc,
                );
            y10 += wi
                * eval_single_counterfactual_obs(
                    cfg.outcome_family,
                    cfg.mediator_family,
                    alpha_m,
                    sig_m,
                    beta_y,
                    0.0,
                    None,
                    SurvivalTarget::ExpectedTime,
                    1.0,
                    cfg.interaction,
                    cfg.t1,
                    cfg.t0,
                    xc,
                );
            y01 += wi
                * eval_single_counterfactual_obs(
                    cfg.outcome_family,
                    cfg.mediator_family,
                    alpha_m,
                    sig_m,
                    beta_y,
                    0.0,
                    None,
                    SurvivalTarget::ExpectedTime,
                    1.0,
                    cfg.interaction,
                    cfg.t0,
                    cfg.t1,
                    xc,
                );
            y11 += wi
                * eval_single_counterfactual_obs(
                    cfg.outcome_family,
                    cfg.mediator_family,
                    alpha_m,
                    sig_m,
                    beta_y,
                    0.0,
                    None,
                    SurvivalTarget::ExpectedTime,
                    1.0,
                    cfg.interaction,
                    cfg.t1,
                    cfg.t1,
                    xc,
                );
        }
        let nie_ctrl = y01 - y00;
        let nie_trt = y11 - y10;
        let nie_avg = 0.5 * (nie_ctrl + nie_trt);
        let nde_avg = 0.5 * ((y10 - y00) + (y11 - y01));
        (nie_ctrl, nie_trt, nie_avg, nde_avg)
    };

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

    let mut curve = Vec::with_capacity(rhos.len());
    for &rho in &rhos {
        let (beta_rho, vy_rho) = fit_outcome_at_rho(rho)?;
        let (nc, nt, na, nda) = eval_effects_for_params(&med.fit.beta, &beta_rho);

        let mut v_th = vec![0.0; k_tot * k_tot];
        for r in 0..p_m {
            for c in 0..p_m {
                v_th[r * k_tot + c] = sm * vm[r * p_m + c];
            }
        }
        for r in 0..p_y {
            for c in 0..p_y {
                v_th[(p_m + r) * k_tot + (p_m + c)] = vy_rho[r * p_y + c];
            }
        }

        let mut grad = vec![0.0; k_tot];
        let mut ap = med.fit.beta.clone();
        let mut am = med.fit.beta.clone();
        for j in 0..p_m {
            let h = 1e-5 * (1.0 + ap[j].abs());
            ap[j] += h;
            am[j] -= h;
            let (_, _, vp, _) = eval_effects_for_params(&ap, &beta_rho);
            let (_, _, vm_, _) = eval_effects_for_params(&am, &beta_rho);
            grad[j] = (vp - vm_) / (2.0 * h);
            ap[j] = med.fit.beta[j];
            am[j] = med.fit.beta[j];
        }
        let mut bp = beta_rho.clone();
        let mut bm = beta_rho.clone();
        for j in 0..p_y {
            let h = 1e-5 * (1.0 + bp[j].abs());
            bp[j] += h;
            bm[j] -= h;
            let (_, _, vp, _) = eval_effects_for_params(&med.fit.beta, &bp);
            let (_, _, vm_, _) = eval_effects_for_params(&med.fit.beta, &bm);
            grad[p_m + j] = (vp - vm_) / (2.0 * h);
            bp[j] = beta_rho[j];
            bm[j] = beta_rho[j];
        }
        let se_avg = quad_form(&grad, &v_th, k_tot)?.max(0.0).sqrt();

        curve.push(MedsensPoint {
            rho,
            r2_tilde_product: rho * rho,
            r2_star_product: rho * rho * unexpl_prod,
            nie_control: nc,
            nie_treated: nt,
            nie_avg: na,
            std_error_avg: se_avg,
            ci_low_avg: na - z_crit * se_avg,
            ci_high_avg: na + z_crit * se_avg,
            nde_avg: nda,
        });
    }

    let (_, _, baseline_nie_avg, _) = eval_effects_for_params(&med.fit.beta, &out_glm.beta);

    // Find critical rho* via sign change + bisection
    let mut rho_critical = f64::NAN;
    for w in curve.windows(2) {
        let a = &w[0];
        let b = &w[1];
        if a.nie_avg.abs() < 1e-12 {
            rho_critical = a.rho;
            break;
        }
        if a.nie_avg * b.nie_avg < 0.0 {
            let mut lo = a.rho;
            let mut hi = b.rho;
            let mut f_lo = a.nie_avg;
            for _ in 0..28 {
                let mid = 0.5 * (lo + hi);
                let (b_mid, _) = fit_outcome_at_rho(mid)?;
                let (_, _, f_mid, _) = eval_effects_for_params(&med.fit.beta, &b_mid);
                if f_mid.abs() < 1e-10 {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if f_lo * f_mid <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                    f_lo = f_mid;
                }
            }
            rho_critical = 0.5 * (lo + hi);
            break;
        }
    }
    if !rho_critical.is_finite() {
        if let Some(last) = curve.last().filter(|p| p.nie_avg.abs() < 1e-12) {
            rho_critical = last.rho;
        }
    }
    let r2_tilde_critical = if rho_critical.is_finite() {
        rho_critical * rho_critical
    } else {
        f64::NAN
    };
    let r2_star_critical = if r2_tilde_critical.is_finite() {
        r2_tilde_critical * unexpl_prod
    } else {
        f64::NAN
    };

    Ok(MedsensResult {
        n_obs: n,
        baseline_nie_avg,
        rho_critical,
        r2_tilde_critical,
        r2_star_critical,
        r2_mediator: r2_m,
        r2_outcome: r2_y,
        curve,
    })
}
