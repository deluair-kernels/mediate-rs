//! Pure-`std` parametric and semi-parametric survival regression models
//! (`Exponential`, `WeibullPh`, `WeibullAft`, `CoxPh`) with Breslow/Efron tie handling,
//! Breslow baseline cumulative hazard, and Lin-Wei observation influence scores.

use crate::error::{MediateError, Result};
use crate::linalg::{
    cholesky, cholesky_invert_with_factor, cholesky_solve_with_factor, dot, sandwich_aba_t,
};
use crate::models::CoxTies;

/// Survival model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SurvivalKind {
    Exponential,
    WeibullPh,
    WeibullAft,
    CoxPh,
}

/// Fitted survival regression model.
#[derive(Debug, Clone)]
pub(crate) struct SurvivalFit {
    /// Survival model family.
    pub kind: SurvivalKind,
    /// Linear predictor coefficients `beta`.
    pub beta: Vec<f64>,
    /// Log shape `gamma = ln(p)` (WeibullPh) or log scale `ln(sigma)` (WeibullAft); `0.0` otherwise.
    pub aux_param: f64,
    /// Inverse observed/expected Hessian `H^{-1}` over `[beta, (aux_param)]` (`k_params x k_params`).
    pub bread_inv: Vec<f64>,
    /// Robust sandwich VCE `H^{-1} (sum psi_i psi_i^T) H^{-1}` (`k_params x k_params`).
    pub vce_robust: Vec<f64>,
    /// Observation-level score matrix (`n * k_params` row-major, in original observation order).
    pub scores: Vec<f64>,
    /// Total parameter count (`beta.len()` + 1 if Weibull, else `beta.len()`).
    pub k_params: usize,
    /// Sorted unique event times for CoxPh Breslow baseline hazard `H0(t)`.
    pub cox_baseline_times: Vec<f64>,
    /// Cumulative baseline hazard `H0(t)` at each `cox_baseline_times` entry.
    pub cox_baseline_cumhaz: Vec<f64>,
    /// Maximum observed survival time (used as default RMST horizon).
    pub max_time: f64,
}

/// Fits a survival regression model (`Exponential`, `WeibullPh`, `WeibullAft`, `CoxPh`).
/// `x` is `n x p_full` with intercept in column `0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_survival(
    kind: SurvivalKind,
    x: &[f64],
    n: usize,
    p_full: usize,
    time: &[f64],
    event: &[f64],
    weights: Option<&[f64]>,
    cox_ties: CoxTies,
) -> Result<SurvivalFit> {
    if n <= p_full {
        return Err(MediateError::InvalidInput(format!(
            "insufficient observations (n={n}) for survival model with {p_full} columns"
        )));
    }
    if x.len() != n * p_full || time.len() != n || event.len() != n {
        return Err(MediateError::DimensionMismatch(
            "fit_survival array length mismatch".to_string(),
        ));
    }
    let unit_w: Vec<f64>;
    let w = match weights {
        Some(ws) => {
            if ws.len() != n {
                return Err(MediateError::DimensionMismatch(
                    "weights length mismatch in fit_survival".to_string(),
                ));
            }
            ws
        }
        None => {
            unit_w = vec![1.0; n];
            &unit_w
        }
    };

    match kind {
        SurvivalKind::Exponential => fit_exponential(x, n, p_full, time, event, w),
        SurvivalKind::WeibullPh => fit_weibull_ph(x, n, p_full, time, event, w),
        SurvivalKind::WeibullAft => fit_weibull_aft(x, n, p_full, time, event, w),
        SurvivalKind::CoxPh => fit_cox_ph(x, n, p_full, time, event, w, cox_ties),
    }
}

fn fit_exponential(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    event: &[f64],
    w: &[f64],
) -> Result<SurvivalFit> {
    let mut tot_ev = 0.0;
    let mut tot_t = 0.0;
    let mut max_time = 0.0_f64;
    for i in 0..n {
        tot_ev += w[i] * event[i];
        tot_t += w[i] * time[i];
        max_time = max_time.max(time[i]);
    }
    let mut beta = vec![0.0; p];
    beta[0] = (tot_ev / tot_t.max(1e-12)).max(1e-8).ln();

    let eval_state = |b: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut hess = vec![0.0; p * p];
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let e = dot(row, b).clamp(-25.0, 25.0);
            let lam = e.exp();
            let u = time[i] * lam;
            let wi = w[i];
            let di = event[i];
            ll += wi * (di * e - u);
            let gs = wi * (di - u);
            let hw = (wi * u).max(1e-14);
            for j in 0..p {
                grad[j] += gs * row[j];
                let hrj = hw * row[j];
                for k in j..p {
                    hess[j * p + k] += hrj * row[k];
                }
            }
        }
        for j in 0..p {
            for k in 0..j {
                hess[j * p + k] = hess[k * p + j];
            }
        }
        (ll, grad, hess)
    };

    for _ in 0..80 {
        let (ll_cur, grad, hess) = eval_state(&beta);
        let max_g = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        if max_g < 1e-9 {
            break;
        }
        let chol = cholesky(&hess, p)?;
        let step = cholesky_solve_with_factor(&chol, p, &grad)?;
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut cand = vec![0.0; p];
        for _ in 0..25 {
            for j in 0..p {
                cand[j] = beta[j] + alpha * step[j];
            }
            let (ll_c, _, _) = eval_state(&cand);
            if ll_c.is_finite() && ll_c >= ll_cur - 1e-12 {
                beta = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            if max_g < 1e-6 {
                break;
            }
            return Err(MediateError::ConvergenceFailure(
                "exponential survival MLE line search failed".to_string(),
            ));
        }
    }

    let (ll, grad, hess) = eval_state(&beta);
    if !ll.is_finite() || grad.iter().any(|v| !v.is_finite() || v.abs() > 1e-5) {
        return Err(MediateError::ConvergenceFailure(
            "survival optimizer stopped away from a stationary point".into(),
        ));
    }
    let chol = cholesky(&hess, p)?;
    let bread_inv = cholesky_invert_with_factor(&chol, p)?;

    let mut scores = vec![0.0; n * p];
    let mut meat = vec![0.0; p * p];
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        let e = dot(row, &beta).clamp(-25.0, 25.0);
        let gs = w[i] * (event[i] - time[i] * e.exp());
        let s_row = &mut scores[i * p..(i + 1) * p];
        for j in 0..p {
            let sj = gs * row[j];
            s_row[j] = sj;
            for k in j..p {
                meat[j * p + k] += sj * (gs * row[k]);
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

    Ok(SurvivalFit {
        kind: SurvivalKind::Exponential,
        beta,
        aux_param: 0.0,
        bread_inv,
        vce_robust,
        scores,
        k_params: p,
        cox_baseline_times: Vec::new(),
        cox_baseline_cumhaz: Vec::new(),
        max_time,
    })
}

fn fit_weibull_ph(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    event: &[f64],
    w: &[f64],
) -> Result<SurvivalFit> {
    // Initialize from exponential fit
    let exp_init = fit_exponential(x, n, p, time, event, w)?;
    let k_tot = p + 1; // [beta (0..p), gamma=ln(p_shape) (p)]
    let mut theta = vec![0.0; k_tot];
    theta[..p].copy_from_slice(&exp_init.beta);
    theta[p] = 0.0; // shape p = 1.0

    let log_t: Vec<f64> = time.iter().map(|&t| t.ln()).collect();
    let max_time = time.iter().copied().fold(0.0_f64, f64::max);

    let eval_state = |th: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let b = &th[..p];
        let gamma = th[p].clamp(-4.0, 4.0);
        let p_shape = gamma.exp();
        let mut ll = 0.0;
        let mut grad = vec![0.0; k_tot];
        let mut hess = vec![0.0; k_tot * k_tot];

        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let lti = log_t[i];
            let xb = dot(row, b);
            let z = (p_shape * lti + xb).clamp(-30.0, 30.0);
            let u = z.exp();
            let wi = w[i];
            let di = event[i];
            let plt = p_shape * lti;

            ll += wi * (di * (gamma + (p_shape - 1.0) * lti + xb) - u);

            let gb = wi * (di - u);
            let gg = wi * (di * (1.0 + plt) - u * plt);
            for j in 0..p {
                grad[j] += gb * row[j];
            }
            grad[p] += gg;

            // Expected / Fisher-stabilized negative Hessian (using E[di]=u for gamma-gamma or exact)
            // Exact negative Hessian:
            // H_bb = sum wi * u * x x^T
            // H_bg = sum wi * u * plt * x
            // H_gg = sum wi * (u * plt * (1 + plt) - di * plt)
            // Note for positive definiteness far from optimum, use Fisher term u * (plt^2 + 1e-6) or damped exact:
            let h_bb_w = wi * u;
            let h_bg_w = wi * u * plt;
            let h_gg_exact = wi * (u * plt * (1.0 + plt) - di * plt);
            let h_gg_w = if h_gg_exact > 0.0 {
                h_gg_exact
            } else {
                wi * (u * plt * plt + di * 0.25)
            };

            for j in 0..p {
                let hbw_rj = h_bb_w * row[j];
                for k in j..p {
                    hess[j * k_tot + k] += hbw_rj * row[k];
                }
                hess[j * k_tot + p] += h_bg_w * row[j];
            }
            hess[p * k_tot + p] += h_gg_w;
        }
        for j in 0..k_tot {
            for k in 0..j {
                hess[j * k_tot + k] = hess[k * k_tot + j];
            }
        }
        (ll, grad, hess)
    };

    for _ in 0..100 {
        let (ll_cur, grad, mut hess) = eval_state(&theta);
        let max_g = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        if max_g < 1e-9 {
            break;
        }
        let chol = match cholesky(&hess, k_tot) {
            Ok(c) => c,
            Err(_) => {
                for j in 0..k_tot {
                    hess[j * k_tot + j] += 1e-4;
                }
                cholesky(&hess, k_tot)?
            }
        };
        let step = cholesky_solve_with_factor(&chol, k_tot, &grad)?;
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut cand = vec![0.0; k_tot];
        for _ in 0..25 {
            for j in 0..k_tot {
                cand[j] = theta[j] + alpha * step[j];
            }
            cand[p] = cand[p].clamp(-4.0, 4.0);
            let (ll_c, _, _) = eval_state(&cand);
            if ll_c.is_finite() && ll_c >= ll_cur - 1e-12 {
                theta = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            if max_g < 1e-6 {
                break;
            }
            return Err(MediateError::ConvergenceFailure(
                "Weibull PH MLE line search failed".to_string(),
            ));
        }
    }

    let (ll, grad, hess) = eval_state(&theta);
    if !ll.is_finite() || grad.iter().any(|v| !v.is_finite() || v.abs() > 1e-5) {
        return Err(MediateError::ConvergenceFailure(
            "survival optimizer stopped away from a stationary point".into(),
        ));
    }
    let chol = cholesky(&hess, k_tot)?;
    let bread_inv = cholesky_invert_with_factor(&chol, k_tot)?;

    let b = &theta[..p];
    let gamma = theta[p];
    let p_shape = gamma.exp();
    let mut scores = vec![0.0; n * k_tot];
    let mut meat = vec![0.0; k_tot * k_tot];
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        let lti = log_t[i];
        let xb = dot(row, b);
        let u = (p_shape * lti + xb).clamp(-30.0, 30.0).exp();
        let wi = w[i];
        let di = event[i];
        let plt = p_shape * lti;
        let gb = wi * (di - u);
        let gg = wi * (di * (1.0 + plt) - u * plt);
        let s_row = &mut scores[i * k_tot..(i + 1) * k_tot];
        for j in 0..p {
            s_row[j] = gb * row[j];
        }
        s_row[p] = gg;
        for j in 0..k_tot {
            for k in j..k_tot {
                meat[j * k_tot + k] += s_row[j] * s_row[k];
            }
        }
    }
    for j in 0..k_tot {
        for k in 0..j {
            meat[j * k_tot + k] = meat[k * k_tot + j];
        }
    }
    let hc_scale = (n as f64) / ((n - p) as f64);
    for m in &mut meat {
        *m *= hc_scale;
    }
    let vce_robust = sandwich_aba_t(&bread_inv, k_tot, k_tot, &meat)?;

    Ok(SurvivalFit {
        kind: SurvivalKind::WeibullPh,
        beta: theta[..p].to_vec(),
        aux_param: gamma,
        bread_inv,
        vce_robust,
        scores,
        k_params: k_tot,
        cox_baseline_times: Vec::new(),
        cox_baseline_cumhaz: Vec::new(),
        max_time,
    })
}

fn fit_weibull_aft(
    x: &[f64],
    n: usize,
    p: usize,
    time: &[f64],
    event: &[f64],
    w: &[f64],
) -> Result<SurvivalFit> {
    // Fit PH first for guaranteed warm-start, then map to exact AFT parameterization and polish!
    let ph = fit_weibull_ph(x, n, p, time, event, w)?;
    let p_shape = ph.aux_param.exp();
    let k_tot = p + 1;
    let mut theta = vec![0.0; k_tot];
    for (slot, &b_ph) in theta.iter_mut().take(p).zip(ph.beta.iter()) {
        *slot = -b_ph / p_shape;
    }
    theta[p] = -ph.aux_param; // log(sigma) = -gamma

    let log_t: Vec<f64> = time.iter().map(|&t| t.ln()).collect();
    let max_time = time.iter().copied().fold(0.0_f64, f64::max);

    let eval_state = |th: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let b = &th[..p];
        let log_sig = th[p].clamp(-4.0, 4.0);
        let sigma = log_sig.exp();
        let inv_sig = 1.0 / sigma;
        let inv_sig2 = inv_sig * inv_sig;

        let mut ll = 0.0;
        let mut grad = vec![0.0; k_tot];
        let mut hess = vec![0.0; k_tot * k_tot];

        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            let lti = log_t[i];
            let xb = dot(row, b);
            let zi = ((lti - xb) * inv_sig).clamp(-30.0, 30.0);
            let ez = zi.exp();
            let wi = w[i];
            let di = event[i];

            ll += wi * (di * (zi - log_sig - lti) - ez);

            let gb = wi * (ez - di) * inv_sig;
            let gs = wi * ((ez - di) * zi - di);
            for j in 0..p {
                grad[j] += gb * row[j];
            }
            grad[p] += gs;

            let h_bb_w = wi * ez * inv_sig2;
            let h_bs_w = wi * ((ez * zi + (ez - di)) * inv_sig);
            let h_ss_exact = wi * (ez * zi * (zi + 1.0) - di * zi);
            let h_ss_w = if h_ss_exact > 0.0 {
                h_ss_exact
            } else {
                wi * (ez * zi * zi + di * 0.25)
            };

            for j in 0..p {
                let hbw_rj = h_bb_w * row[j];
                for k in j..p {
                    hess[j * k_tot + k] += hbw_rj * row[k];
                }
                hess[j * k_tot + p] += h_bs_w * row[j];
            }
            hess[p * k_tot + p] += h_ss_w;
        }
        for j in 0..k_tot {
            for k in 0..j {
                hess[j * k_tot + k] = hess[k * k_tot + j];
            }
        }
        (ll, grad, hess)
    };

    for _ in 0..40 {
        let (ll_cur, grad, mut hess) = eval_state(&theta);
        let max_g = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        if max_g < 1e-10 {
            break;
        }
        let chol = match cholesky(&hess, k_tot) {
            Ok(c) => c,
            Err(_) => {
                for j in 0..k_tot {
                    hess[j * k_tot + j] += 1e-4;
                }
                cholesky(&hess, k_tot)?
            }
        };
        let step = cholesky_solve_with_factor(&chol, k_tot, &grad)?;
        let mut alpha = 1.0;
        let mut cand = vec![0.0; k_tot];
        let mut accepted = false;
        for _ in 0..20 {
            for j in 0..k_tot {
                cand[j] = theta[j] + alpha * step[j];
            }
            cand[p] = cand[p].clamp(-4.0, 4.0);
            let (ll_c, _, _) = eval_state(&cand);
            if ll_c.is_finite() && ll_c >= ll_cur - 1e-12 {
                theta = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let (ll, grad, hess) = eval_state(&theta);
    if !ll.is_finite() || grad.iter().any(|v| !v.is_finite() || v.abs() > 1e-5) {
        return Err(MediateError::ConvergenceFailure(
            "survival optimizer stopped away from a stationary point".into(),
        ));
    }
    let chol = cholesky(&hess, k_tot)?;
    let bread_inv = cholesky_invert_with_factor(&chol, k_tot)?;

    let b = &theta[..p];
    let log_sig = theta[p];
    let sigma = log_sig.exp();
    let inv_sig = 1.0 / sigma;
    let mut scores = vec![0.0; n * k_tot];
    let mut meat = vec![0.0; k_tot * k_tot];
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        let lti = log_t[i];
        let xb = dot(row, b);
        let zi = ((lti - xb) * inv_sig).clamp(-30.0, 30.0);
        let ez = zi.exp();
        let wi = w[i];
        let di = event[i];
        let gb = wi * (ez - di) * inv_sig;
        let gs = wi * ((ez - di) * zi - di);
        let s_row = &mut scores[i * k_tot..(i + 1) * k_tot];
        for j in 0..p {
            s_row[j] = gb * row[j];
        }
        s_row[p] = gs;
        for j in 0..k_tot {
            for k in j..k_tot {
                meat[j * k_tot + k] += s_row[j] * s_row[k];
            }
        }
    }
    for j in 0..k_tot {
        for k in 0..j {
            meat[j * k_tot + k] = meat[k * k_tot + j];
        }
    }
    let hc_scale = (n as f64) / ((n - p) as f64);
    for m in &mut meat {
        *m *= hc_scale;
    }
    let vce_robust = sandwich_aba_t(&bread_inv, k_tot, k_tot, &meat)?;

    Ok(SurvivalFit {
        kind: SurvivalKind::WeibullAft,
        beta: theta[..p].to_vec(),
        aux_param: log_sig,
        bread_inv,
        vce_robust,
        scores,
        k_params: k_tot,
        cox_baseline_times: Vec::new(),
        cox_baseline_cumhaz: Vec::new(),
        max_time,
    })
}

fn fit_cox_ph(
    x_full: &[f64],
    n: usize,
    p_full: usize,
    time: &[f64],
    event: &[f64],
    w: &[f64],
    ties: CoxTies,
) -> Result<SurvivalFit> {
    if p_full < 2 {
        return Err(MediateError::InvalidInput(
            "Cox PH model requires at least one non-intercept predictor".to_string(),
        ));
    }
    let p = p_full - 1; // Drop intercept column 0
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        time[a]
            .total_cmp(&time[b])
            .then_with(|| event[b].total_cmp(&event[a]))
    });
    let max_time = time[order[n - 1]];

    // Identify tie-blocks by unique time values
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut start = 0;
    while start < n {
        let t_val = time[order[start]];
        let mut end = start + 1;
        while end < n && (time[order[end]] - t_val).abs() <= 1e-14 {
            end += 1;
        }
        blocks.push((start, end));
        start = end;
    }

    let mut beta = vec![0.0; p];

    let eval_partial = |b: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut info = vec![0.0; p * p];

        let mut s0 = 0.0;
        let mut s1 = vec![0.0; p];
        let mut s2 = vec![0.0; p * p];

        let mut d1 = vec![0.0; p];
        let mut d2 = vec![0.0; p * p];
        let mut event_indices = Vec::new();
        for &(b_start, b_end) in blocks.iter().rev() {
            let mut d0 = 0.0;
            d1.fill(0.);
            d2.fill(0.);
            event_indices.clear();

            for &idx in order.iter().take(b_end).skip(b_start) {
                let row = &x_full[idx * p_full + 1..(idx + 1) * p_full];
                let eta = dot(row, b).clamp(-25.0, 25.0);
                let w_exp = w[idx] * eta.exp();

                s0 += w_exp;
                for j in 0..p {
                    s1[j] += w_exp * row[j];
                    let w_rj = w_exp * row[j];
                    for k in j..p {
                        s2[j * p + k] += w_rj * row[k];
                    }
                }

                if event[idx] > 0.5 {
                    event_indices.push((idx, eta));
                    d0 += w_exp;
                    for j in 0..p {
                        d1[j] += w_exp * row[j];
                        let w_rj = w_exp * row[j];
                        for k in j..p {
                            d2[j * p + k] += w_rj * row[k];
                        }
                    }
                }
            }

            let m_ev = event_indices.len();
            if m_ev == 0 {
                continue;
            }

            match ties {
                CoxTies::Breslow => {
                    let s0_safe = s0.max(1e-30);
                    let d_weight: f64 = event_indices.iter().map(|&(idx, _)| w[idx]).sum();
                    for &(idx, eta) in &event_indices {
                        let row = &x_full[idx * p_full + 1..(idx + 1) * p_full];
                        let wi = w[idx];
                        ll += wi * (eta - s0_safe.ln());
                        for j in 0..p {
                            let xbar = s1[j] / s0_safe;
                            grad[j] += wi * (row[j] - xbar);
                        }
                    }
                    for j in 0..p {
                        let xbar_j = s1[j] / s0_safe;
                        for k in j..p {
                            let xbar_k = s1[k] / s0_safe;
                            info[j * p + k] +=
                                d_weight * (s2[j * p + k] / s0_safe - xbar_j * xbar_k);
                        }
                    }
                }
                CoxTies::Efron => {
                    let avg_w: f64 =
                        event_indices.iter().map(|&(idx, _)| w[idx]).sum::<f64>() / (m_ev as f64);
                    for &(idx, eta) in &event_indices {
                        let row = &x_full[idx * p_full + 1..(idx + 1) * p_full];
                        ll += w[idx] * eta;
                        for j in 0..p {
                            grad[j] += w[idx] * row[j];
                        }
                    }
                    for l in 0..m_ev {
                        let frac = (l as f64) / (m_ev as f64);
                        let e_s0 = (s0 - frac * d0).max(1e-30);
                        ll -= avg_w * e_s0.ln();
                        for j in 0..p {
                            let e_s1j = s1[j] - frac * d1[j];
                            let xbar_j = e_s1j / e_s0;
                            grad[j] -= avg_w * xbar_j;
                            for k in j..p {
                                let e_s1k = s1[k] - frac * d1[k];
                                let e_s2jk = s2[j * p + k] - frac * d2[j * p + k];
                                let xbar_k = e_s1k / e_s0;
                                info[j * p + k] += avg_w * (e_s2jk / e_s0 - xbar_j * xbar_k);
                            }
                        }
                    }
                }
            }
        }
        for j in 0..p {
            for k in 0..j {
                info[j * p + k] = info[k * p + j];
            }
        }
        (ll, grad, info)
    };

    for _ in 0..60 {
        let (ll_cur, grad, mut info) = eval_partial(&beta);
        let max_g = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        if max_g < 1e-9 {
            break;
        }
        let chol = match cholesky(&info, p) {
            Ok(c) => c,
            Err(_) => {
                for j in 0..p {
                    info[j * p + j] += 1e-6;
                }
                cholesky(&info, p)?
            }
        };
        let step = cholesky_solve_with_factor(&chol, p, &grad)?;
        let mut alpha = 1.0;
        let mut cand = vec![0.0; p];
        let mut accepted = false;
        for _ in 0..25 {
            for j in 0..p {
                cand[j] = beta[j] + alpha * step[j];
            }
            let (ll_c, _, _) = eval_partial(&cand);
            if ll_c.is_finite() && ll_c >= ll_cur - 1e-12 {
                beta = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            if max_g < 1e-6 {
                break;
            }
            return Err(MediateError::ConvergenceFailure(
                "Cox PH partial likelihood failed to converge".to_string(),
            ));
        }
    }

    let (ll, grad, info) = eval_partial(&beta);
    if !ll.is_finite() || grad.iter().any(|v| !v.is_finite() || v.abs() > 1e-5) {
        return Err(MediateError::ConvergenceFailure(
            "survival optimizer stopped away from a stationary point".into(),
        ));
    }
    let chol = cholesky(&info, p)?;
    let bread_inv = cholesky_invert_with_factor(&chol, p)?;

    // Compute Breslow baseline hazard H0(t) and Lin-Wei observation score residuals psi_i
    let mut block_s0 = vec![0.0; blocks.len()];
    let mut block_xbar = vec![0.0; blocks.len() * p];
    let mut block_d = vec![0.0; blocks.len()];
    let mut block_time = vec![0.0; blocks.len()];

    let mut s0 = 0.0;
    let mut s1 = vec![0.0; p];
    for b_idx in (0..blocks.len()).rev() {
        let (b_start, b_end) = blocks[b_idx];
        block_time[b_idx] = time[order[b_start]];
        let mut d_w = 0.0;
        for &idx in order.iter().take(b_end).skip(b_start) {
            let row = &x_full[idx * p_full + 1..(idx + 1) * p_full];
            let eta = dot(row, &beta).clamp(-25.0, 25.0);
            let w_exp = w[idx] * eta.exp();
            s0 += w_exp;
            for j in 0..p {
                s1[j] += w_exp * row[j];
            }
            if event[idx] > 0.5 {
                d_w += w[idx];
            }
        }
        block_s0[b_idx] = s0.max(1e-30);
        block_d[b_idx] = d_w;
        for j in 0..p {
            block_xbar[b_idx * p + j] = s1[j] / block_s0[b_idx];
        }
    }

    let mut cox_baseline_times = Vec::new();
    let mut cox_baseline_cumhaz = Vec::new();
    let mut cum_h0 = 0.0;
    let mut cum_hx = vec![0.0; p];
    let mut scores = vec![0.0; n * p];

    for b_idx in 0..blocks.len() {
        let dh = block_d[b_idx] / block_s0[b_idx];
        if block_d[b_idx] > 0.0 {
            cum_h0 += dh;
            for j in 0..p {
                cum_hx[j] += dh * block_xbar[b_idx * p + j];
            }
            cox_baseline_times.push(block_time[b_idx]);
            cox_baseline_cumhaz.push(cum_h0);
        }
        let (b_start, b_end) = blocks[b_idx];
        for &idx in order.iter().take(b_end).skip(b_start) {
            let row = &x_full[idx * p_full + 1..(idx + 1) * p_full];
            let eta = dot(row, &beta).clamp(-25.0, 25.0);
            let w_exp = w[idx] * eta.exp();
            let di = event[idx];
            let s_row = &mut scores[idx * p..(idx + 1) * p];
            for j in 0..p {
                let term1 = if di > 0.5 {
                    w[idx] * (row[j] - block_xbar[b_idx * p + j])
                } else {
                    0.0
                };
                let term2 = w_exp * (row[j] * cum_h0 - cum_hx[j]);
                s_row[j] = term1 - term2;
            }
        }
    }

    let mut meat = vec![0.0; p * p];
    for i in 0..n {
        let s_row = &scores[i * p..(i + 1) * p];
        for j in 0..p {
            for k in j..p {
                meat[j * p + k] += s_row[j] * s_row[k];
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

    Ok(SurvivalFit {
        kind: SurvivalKind::CoxPh,
        beta,
        aux_param: 0.0,
        bread_inv,
        vce_robust,
        scores,
        k_params: p,
        cox_baseline_times,
        cox_baseline_cumhaz,
        max_time,
    })
}
