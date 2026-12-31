//! Pure-`std` Generalized Linear Model (GLM) estimators (`Linear`, `Logit`, `Probit`, `Poisson`)
//! with analytical scores, Fisher/Hessian information, and sandwich covariance.

use crate::error::{MediateError, Result};
use crate::linalg::{
    cholesky, cholesky_invert_with_factor, cholesky_solve_with_factor, dot, sandwich_aba_t,
    weighted_qr,
};
use crate::special::{logistic, norm_cdf, norm_pdf};

/// GLM family for regression fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GlmKind {
    Linear,
    Logit,
    Probit,
    Poisson,
}

/// Fitted GLM model including parameter estimates, inverse Fisher/Hessian bread,
/// robust sandwich covariance, observation-level scores, and residual statistics.
#[derive(Debug, Clone)]
pub(crate) struct GlmFit {
    /// Fitted regression coefficients (`p` elements, intercept at index `0`).
    pub beta: Vec<f64>,
    /// Inverse Hessian / Fisher information `H^{-1}` (`p x p` row-major).
    pub bread_inv: Vec<f64>,
    /// Robust HC1/sandwich covariance `H^{-1} (sum psi_i psi_i^T) H^{-1}` (`p x p`).
    pub vce_robust: Vec<f64>,
    /// Observation-level score vectors `psi_i` (`n * p` row-major).
    pub scores: Vec<f64>,
    /// Fitted conditional mean `mu_i` (`n`).
    pub mu: Vec<f64>,
    /// Weighted sum of squared residuals divided by `(n - p)` (for Linear; 0 otherwise).
    pub sigma2: f64,
    /// MLE residual variance `sum(w_i r_i^2) / sum(w_i)` (for Linear; 0 otherwise).
    pub sigma2_mle: f64,
    /// Total weighted R^2 (for Linear) or McFadden pseudo-R^2.
    pub r2: f64,
    /// Number of regression parameters.
    pub p: usize,
}

/// Computes `ln(Phi(z))` without underflow for large negative `z`.
#[inline]
fn log_norm_cdf(z: f64) -> f64 {
    if z > -6.0 {
        norm_cdf(z).max(1e-300).ln()
    } else {
        // Asymptotic expansion: ln(phi(z)/(-z)) + ln(1 - 1/z^2 + 3/z^4)
        let z2 = z * z;
        let series = (1.0 - 1.0 / z2 + 3.0 / (z2 * z2)).max(1e-12);
        -0.5 * z2 - 0.5 * (2.0 * std::f64::consts::PI).ln() - (-z).ln() + series.ln()
    }
}

/// Computes inverse Mills ratio `phi(z) / Phi(z)` safely for large negative `z`.
#[inline]
fn inv_mills_pos(z: f64) -> f64 {
    if z > -6.0 {
        let p = norm_cdf(z);
        if p > 1e-300 {
            norm_pdf(z) / p
        } else {
            -z + 1.0 / (-z)
        }
    } else {
        let inv_z = 1.0 / (-z);
        let inv_z2 = inv_z * inv_z;
        // phi(z)/Phi(z) ~ -z + 1/(-z) - 2/(-z)^3
        -z + inv_z * (1.0 - 2.0 * inv_z2)
    }
}

/// Fits a GLM (`Linear`, `Logit`, `Probit`, `Poisson`) on design matrix `X` (`n x p`, intercept in col 0).
pub(crate) fn fit_glm(
    kind: GlmKind,
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
) -> Result<GlmFit> {
    if n <= p {
        return Err(MediateError::InvalidInput(format!(
            "insufficient observations (n={n}) for {p} regression parameters"
        )));
    }
    if x.len() != n * p || y.len() != n {
        return Err(MediateError::DimensionMismatch(
            "fit_glm design matrix or response length mismatch".to_string(),
        ));
    }
    let unit_w: Vec<f64>;
    let w = match weights {
        Some(ws) => {
            if ws.len() != n {
                return Err(MediateError::DimensionMismatch(
                    "weights length mismatch in fit_glm".to_string(),
                ));
            }
            ws
        }
        None => {
            unit_w = vec![1.0; n];
            &unit_w
        }
    };
    let zero_off: Vec<f64>;
    let off = match offset {
        Some(o) => {
            if o.len() != n {
                return Err(MediateError::DimensionMismatch(
                    "offset length mismatch in fit_glm".to_string(),
                ));
            }
            o
        }
        None => {
            zero_off = vec![0.0; n];
            &zero_off
        }
    };

    match kind {
        GlmKind::Linear => fit_linear(x, n, p, y, w, off),
        GlmKind::Logit | GlmKind::Probit | GlmKind::Poisson => {
            fit_nonlinear_glm(kind, x, n, p, y, w, off)
        }
    }
}

fn fit_linear(x: &[f64], n: usize, p: usize, y: &[f64], w: &[f64], off: &[f64]) -> Result<GlmFit> {
    let y_adj: Vec<f64> = y.iter().zip(off.iter()).map(|(&yi, &oi)| yi - oi).collect();
    let (beta, xtx_inv) = weighted_qr(x, p, w, &y_adj)?;

    let mut mu = vec![0.0; n];
    let mut rss_w = 0.0;
    let mut w_sum = 0.0;
    let mut y_w_sum = 0.0;
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        let e = dot(row, &beta) + off[i];
        mu[i] = e;
        let r = y[i] - e;
        rss_w += w[i] * r * r;
        w_sum += w[i];
        y_w_sum += w[i] * y[i];
    }

    let y_mean = y_w_sum / w_sum;
    let mut tss_w = 0.0;
    for i in 0..n {
        let d = y[i] - y_mean;
        tss_w += w[i] * d * d;
    }
    let r2 = if tss_w > 0.0 {
        (1.0 - rss_w / tss_w).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let sigma2_mle = rss_w / w_sum;
    // Match Stata/R OLS df correction for unit weights: RSS / (n - p), scaled cleanly for weights
    let df_scale = (n as f64) / ((n - p) as f64);
    let sigma2 = sigma2_mle * df_scale;

    // For OLS: bread_inv for score psi_i = w_i * r_i * x_i is (X^T W X)^{-1}.
    // Classical VCE is sigma2 * (X^T W X)^{-1}; robust sandwich is H^{-1} (sum psi_i psi_i^T) H^{-1}.
    let mut scores = vec![0.0; n * p];
    let mut meat = vec![0.0; p * p];
    for i in 0..n {
        let r = y[i] - mu[i];
        let row = &x[i * p..(i + 1) * p];
        let s_row = &mut scores[i * p..(i + 1) * p];
        let wr = w[i] * r;
        for j in 0..p {
            let sj = wr * row[j];
            s_row[j] = sj;
            for k in j..p {
                meat[j * p + k] += sj * (wr * row[k]);
            }
        }
    }
    for j in 0..p {
        for k in 0..j {
            meat[j * p + k] = meat[k * p + j];
        }
    }
    let hc_scale = (n as f64) / ((n - p) as f64);
    for m in &mut meat {
        *m *= hc_scale;
    }
    let vce_robust = sandwich_aba_t(&xtx_inv, p, p, &meat)?;
    Ok(GlmFit {
        beta,
        bread_inv: xtx_inv,
        vce_robust,
        scores,
        mu,
        sigma2,
        sigma2_mle,
        r2,
        p,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_glm_state(
    kind: GlmKind,
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    w: &[f64],
    off: &[f64],
    beta: &[f64],
) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut log_lik = 0.0;
    let mut correction = 0.;
    let mut eta = vec![0.0; n];
    let mut mu = vec![0.0; n];
    let mut grad = vec![0.0; p];
    let mut info = vec![0.0; p * p];

    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        let e_raw = dot(row, beta) + off[i];
        let wi = w[i];
        let yi = y[i];

        let (mui, score_scalar, fish_w, ll_i) = match kind {
            GlmKind::Logit => {
                let e = e_raw.clamp(-35.0, 35.0);
                let pi = logistic(e);
                let ll = if e >= 0.0 {
                    yi * e - e - (1.0 + (-e).exp()).ln()
                } else {
                    yi * e - (1.0 + e.exp()).ln()
                };
                (pi, yi - pi, (pi * (1.0 - pi)).max(1e-12), ll)
            }
            GlmKind::Probit => {
                let e = e_raw.clamp(-12.0, 12.0);
                let pi = norm_cdf(e);
                let phi = norm_pdf(e);
                let ll = yi * log_norm_cdf(e) + (1.0 - yi) * log_norm_cdf(-e);
                let score_s = if yi > 0.5 {
                    inv_mills_pos(e)
                } else {
                    -inv_mills_pos(-e)
                };
                let denom = (pi * (1.0 - pi)).max(1e-14);
                let fw = (phi * phi / denom).max(1e-12);
                (pi, score_s, fw, ll)
            }
            GlmKind::Poisson => {
                let e = e_raw.clamp(-25.0, 25.0);
                let mui = e.exp();
                let lgamma_y1 = if yi <= 1.0 {
                    0.0
                } else {
                    crate::special::ln_gamma(yi + 1.0)
                };
                let ll = yi * e - mui - lgamma_y1;
                (mui, yi - mui, mui.max(1e-12), ll)
            }
            GlmKind::Linear => (e_raw, yi - e_raw, 1.0, 0.0),
        };

        eta[i] = e_raw;
        mu[i] = mui;
        let d = wi * ll_i - correction;
        let next = log_lik + d;
        correction = (next - log_lik) - d;
        log_lik = next;

        let g_s = wi * score_scalar;
        let h_w = wi * fish_w;
        for j in 0..p {
            grad[j] += g_s * row[j];
            let hw_rj = h_w * row[j];
            for k in j..p {
                info[j * p + k] += hw_rj * row[k];
            }
        }
    }
    for j in 0..p {
        for k in 0..j {
            info[j * p + k] = info[k * p + j];
        }
    }
    (log_lik, eta, mu, grad, info)
}

#[allow(clippy::too_many_arguments)]
fn eval_glm_ll_only(
    kind: GlmKind,
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    w: &[f64],
    off: &[f64],
    beta: &[f64],
) -> f64 {
    let mut ll = 0.0;
    let mut correction = 0.;
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        let e_raw = dot(row, beta) + off[i];
        let wi = w[i];
        let yi = y[i];
        let lli = match kind {
            GlmKind::Logit => {
                let e = e_raw.clamp(-35.0, 35.0);
                if e >= 0.0 {
                    yi * e - e - (1.0 + (-e).exp()).ln()
                } else {
                    yi * e - (1.0 + e.exp()).ln()
                }
            }
            GlmKind::Probit => {
                let e = e_raw.clamp(-12.0, 12.0);
                yi * log_norm_cdf(e) + (1.0 - yi) * log_norm_cdf(-e)
            }
            GlmKind::Poisson => {
                let e = e_raw.clamp(-25.0, 25.0);
                let lgamma_y1 = if yi <= 1.0 {
                    0.0
                } else {
                    crate::special::ln_gamma(yi + 1.0)
                };
                yi * e - e.exp() - lgamma_y1
            }
            GlmKind::Linear => 0.0,
        };
        let d = wi * lli - correction;
        let next = ll + d;
        correction = (next - ll) - d;
        ll = next;
    }
    ll
}

fn fit_nonlinear_glm(
    kind: GlmKind,
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    w: &[f64],
    off: &[f64],
) -> Result<GlmFit> {
    let mut w_sum = 0.0;
    let mut wy_sum = 0.0;
    for i in 0..n {
        w_sum += w[i];
        wy_sum += w[i] * y[i];
    }
    let y_bar = wy_sum / w_sum;

    if y_bar <= 0. || (kind != GlmKind::Poisson && y_bar >= 1.) {
        return Err(MediateError::InvalidInput(
            "response has no interior mean".into(),
        ));
    }
    let mut beta = vec![0.0; p];
    beta[0] = match kind {
        GlmKind::Logit => {
            let p0 = y_bar.clamp(1e-4, 1.0 - 1e-4);
            (p0 / (1.0 - p0)).ln()
        }
        GlmKind::Probit => {
            let p0 = y_bar.clamp(1e-4, 1.0 - 1e-4);
            crate::special::inv_norm_cdf(p0)
        }
        GlmKind::Poisson => y_bar.max(1e-3).ln(),
        GlmKind::Linear => y_bar,
    };

    // Null log-likelihood for pseudo-R2
    let ll_null = eval_glm_ll_only(kind, x, n, p, y, w, off, &beta);

    let max_iter = 80;
    let mut converged = false;
    for _iter in 0..max_iter {
        let (ll_cur, _eta, _mu, grad, info) = eval_glm_state(kind, x, n, p, y, w, off, &beta);
        let max_g = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        if max_g < 1e-9 {
            converged = true;
            break;
        }
        let chol = cholesky(&info, p)?;
        let step = cholesky_solve_with_factor(&chol, p, &grad)?;
        let max_step = step.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);
        if max_step < 1e-11 {
            converged = true;
            break;
        }

        // Backtracking line search ensuring monotone ascent in log-likelihood
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut cand = vec![0.0; p];
        for _ls in 0..25 {
            for j in 0..p {
                cand[j] = beta[j] + alpha * step[j];
            }
            let ll_cand = eval_glm_ll_only(kind, x, n, p, y, w, off, &cand);
            if ll_cand.is_finite() && ll_cand >= ll_cur - 8. * f64::EPSILON * (1. + ll_cur.abs()) {
                beta = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            // Check if already close to stationary point
            if max_g < 1e-6 {
                converged = true;
                break;
            }
            return Err(MediateError::ConvergenceFailure(format!(
                "{kind:?} GLM line search failed to improve log-likelihood (max_grad={max_g:.3e})"
            )));
        }
    }

    let (log_lik, eta, mu, grad, info) = eval_glm_state(kind, x, n, p, y, w, off, &beta);
    if matches!(kind, GlmKind::Logit | GlmKind::Probit)
        && eta.iter().zip(y).all(|(e, v)| e * (v - 0.5) > 0.)
    {
        return Err(MediateError::ConvergenceFailure(
            "complete separation in binary GLM".into(),
        ));
    }
    let final_g = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
    if !converged && final_g > 1e-5 {
        return Err(MediateError::ConvergenceFailure(format!(
            "{kind:?} GLM did not converge within {max_iter} iterations (max_grad={final_g:.3e})"
        )));
    }

    let chol = cholesky(&info, p)?;
    let bread_inv = cholesky_invert_with_factor(&chol, p)?;

    // Build observation scores and sandwich covariance
    let mut scores = vec![0.0; n * p];
    let mut meat = vec![0.0; p * p];
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        let e = eta[i];
        let wi = w[i];
        let yi = y[i];
        let score_s = match kind {
            GlmKind::Logit => yi - mu[i],
            GlmKind::Probit => {
                let ec = e.clamp(-12.0, 12.0);
                if yi > 0.5 {
                    inv_mills_pos(ec)
                } else {
                    -inv_mills_pos(-ec)
                }
            }
            GlmKind::Poisson => yi - mu[i],
            GlmKind::Linear => yi - mu[i],
        };
        let ws = wi * score_s;
        let s_row = &mut scores[i * p..(i + 1) * p];
        for j in 0..p {
            let sj = ws * row[j];
            s_row[j] = sj;
            for k in j..p {
                meat[j * p + k] += sj * (ws * row[k]);
            }
        }
    }
    for j in 0..p {
        for k in 0..j {
            meat[j * p + k] = meat[k * p + j];
        }
    }
    let hc_scale = (n as f64) / ((n - p) as f64);
    for m in &mut meat {
        *m *= hc_scale;
    }
    let vce_robust = sandwich_aba_t(&bread_inv, p, p, &meat)?;
    let r2 = if ll_null < 0.0 {
        (1.0 - log_lik / ll_null).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(GlmFit {
        beta,
        bread_inv,
        vce_robust,
        scores,
        mu,
        sigma2: 0.0,
        sigma2_mle: 0.0,
        r2,
        p,
    })
}
