//! Exact potential-outcomes counterfactual evaluation across all 32 GLM/survival
//! outcome-mediator pairings and dual-mediator (parallel & sequential) pathways.

use std::sync::OnceLock;

use crate::glm::{GlmFit, GlmKind};
use crate::linalg::dot;
use crate::models::{MediatorFamily, OutcomeFamily, SurvivalTarget};
use crate::special::{gauss_hermite_probabilists, ln_gamma, logistic, norm_cdf};
use crate::survival::{SurvivalFit, SurvivalKind};

static GH31: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
static GH15: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();

#[inline]
pub(crate) fn gh31() -> &'static (Vec<f64>, Vec<f64>) {
    GH31.get_or_init(|| gauss_hermite_probabilists(31))
}

#[inline]
pub(crate) fn gh15() -> &'static (Vec<f64>, Vec<f64>) {
    GH15.get_or_init(|| gauss_hermite_probabilists(15))
}

/// Fitted mediator model wrapper (GLM + parameter slice for counterfactual evaluation).
#[derive(Debug, Clone)]
pub(crate) struct FittedMediator {
    pub fit: GlmFit,
}

/// Fitted outcome model wrapper (GLM or Survival).
#[derive(Debug, Clone)]
pub(crate) enum FittedOutcome {
    Glm(GlmFit),
    Survival(SurvivalFit),
}

impl FittedOutcome {
    pub fn beta(&self) -> &[f64] {
        match self {
            Self::Glm(g) => &g.beta,
            Self::Survival(s) => &s.beta,
        }
    }

    pub fn k_params(&self) -> usize {
        match self {
            Self::Glm(g) => g.p,
            Self::Survival(s) => s.k_params,
        }
    }

    pub fn bread_inv(&self) -> &[f64] {
        match self {
            Self::Glm(g) => &g.bread_inv,
            Self::Survival(s) => &s.bread_inv,
        }
    }

    pub fn vce_robust(&self) -> &[f64] {
        match self {
            Self::Glm(g) => &g.vce_robust,
            Self::Survival(s) => &s.vce_robust,
        }
    }

    pub fn scores(&self) -> &[f64] {
        match self {
            Self::Glm(g) => &g.scores,
            Self::Survival(s) => &s.scores,
        }
    }

    pub fn aux_param(&self) -> Option<f64> {
        match self {
            Self::Survival(s)
                if matches!(s.kind, SurvivalKind::WeibullPh | SurvivalKind::WeibullAft) =>
            {
                Some(s.aux_param)
            }
            _ => None,
        }
    }
}

/// Evaluates conditional outcome expectation `E[Y | T=t, M=m, X=x_row]` for given parameter vector.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_outcome_point(
    outcome_family: OutcomeFamily,
    beta_y: &[f64],
    aux_y: f64,
    cox_fit: Option<&SurvivalFit>,
    surv_target: SurvivalTarget,
    surv_horizon: f64,
    interaction: bool,
    t: f64,
    m: f64,
    x_cov: &[f64],
) -> f64 {
    let mut eta = match outcome_family {
        OutcomeFamily::CoxPh => {
            // No intercept in CoxPh beta_y: [T, M, (T*M), X...]
            let mut e = beta_y[0] * t + beta_y[1] * m;
            let cov_off = if interaction {
                e += beta_y[2] * t * m;
                3
            } else {
                2
            };
            e + dot(&beta_y[cov_off..], x_cov)
        }
        _ => {
            // Intercept at 0: [1, T, M, (T*M), X...]
            let mut e = beta_y[0] + beta_y[1] * t + beta_y[2] * m;
            let cov_off = if interaction {
                e += beta_y[3] * t * m;
                4
            } else {
                3
            };
            e + dot(&beta_y[cov_off..], x_cov)
        }
    };

    match outcome_family {
        OutcomeFamily::Linear => eta,
        OutcomeFamily::Logit => logistic(eta.clamp(-35.0, 35.0)),
        OutcomeFamily::Probit => norm_cdf(eta.clamp(-12.0, 12.0)),
        OutcomeFamily::Poisson => eta.clamp(-25.0, 25.0).exp(),
        OutcomeFamily::Exponential => {
            eta = eta.clamp(-25.0, 25.0);
            match surv_target {
                SurvivalTarget::ExpectedTime => (-eta).exp(),
                SurvivalTarget::SurvivalProb => (-surv_horizon * eta.exp()).exp(),
                SurvivalTarget::LogHazard => eta,
            }
        }
        OutcomeFamily::WeibullPh => {
            eta = eta.clamp(-25.0, 25.0);
            let p = aux_y.clamp(-4.0, 4.0).exp();
            match surv_target {
                SurvivalTarget::ExpectedTime => ln_gamma(1.0 + 1.0 / p).exp() * (-eta / p).exp(),
                SurvivalTarget::SurvivalProb => (-(surv_horizon.powf(p) * eta.exp())).exp(),
                SurvivalTarget::LogHazard => eta,
            }
        }
        OutcomeFamily::WeibullAft => {
            eta = eta.clamp(-25.0, 25.0);
            let sigma = aux_y.clamp(-4.0, 4.0).exp();
            match surv_target {
                SurvivalTarget::ExpectedTime => ln_gamma(1.0 + sigma).exp() * eta.exp(),
                SurvivalTarget::SurvivalProb => {
                    if surv_horizon <= 0.0 {
                        1.0
                    } else {
                        let z = ((surv_horizon.ln() - eta) / sigma).clamp(-30.0, 30.0);
                        (-z.exp()).exp()
                    }
                }
                SurvivalTarget::LogHazard => eta,
            }
        }
        OutcomeFamily::CoxPh => {
            eta = eta.clamp(-25.0, 25.0);
            match surv_target {
                SurvivalTarget::LogHazard => eta,
                SurvivalTarget::SurvivalProb => {
                    if let Some(cf) = cox_fit {
                        let h0 = if cf.cox_baseline_times.is_empty()
                            || surv_horizon < cf.cox_baseline_times[0]
                        {
                            0.0
                        } else {
                            let idx = cf
                                .cox_baseline_times
                                .partition_point(|&tk| tk <= surv_horizon);
                            if idx == 0 {
                                0.0
                            } else {
                                cf.cox_baseline_cumhaz[idx - 1]
                            }
                        };
                        (-h0 * eta.exp()).exp()
                    } else {
                        (-eta.exp()).exp()
                    }
                }
                SurvivalTarget::ExpectedTime => {
                    if let Some(cf) = cox_fit {
                        let hr = eta.exp();
                        let mut area = 0.0;
                        let mut prev_t = 0.0;
                        let mut prev_s = 1.0;
                        for (&tk, &hk) in cf
                            .cox_baseline_times
                            .iter()
                            .zip(cf.cox_baseline_cumhaz.iter())
                        {
                            if tk >= surv_horizon {
                                area += prev_s * (surv_horizon - prev_t);
                                return area;
                            }
                            area += prev_s * (tk - prev_t);
                            prev_t = tk;
                            prev_s = (-hk * hr).exp();
                        }
                        area + prev_s * (surv_horizon - prev_t)
                    } else {
                        (-eta).exp()
                    }
                }
            }
        }
    }
}

/// Evaluates conditional mediator linear predictor `eta_M(t', x_cov)` and conditional expectation.
#[inline]
pub(crate) fn eval_mediator_mean(
    family: MediatorFamily,
    alpha_m: &[f64],
    t_prime: f64,
    x_cov: &[f64],
) -> (f64, f64) {
    let eta = alpha_m[0] + alpha_m[1] * t_prime + dot(&alpha_m[2..], x_cov);
    let mu = match family {
        MediatorFamily::Linear => eta,
        MediatorFamily::Logit => logistic(eta.clamp(-35.0, 35.0)),
        MediatorFamily::Probit => norm_cdf(eta.clamp(-12.0, 12.0)),
        MediatorFamily::Poisson => eta.clamp(-20.0, 20.0).exp(),
    };
    (eta, mu)
}

/// Mode-centered Poisson PMF summation of `E[f(M)]` for `M ~ Poisson(lambda)` up to tail `< 1e-15`.
#[inline]
pub(crate) fn integrate_poisson<F>(lambda: f64, mut f: F) -> f64
where
    F: FnMut(f64) -> f64,
{
    if lambda <= 1e-12 {
        return f(0.0);
    }
    if lambda > 250.0 {
        // High-rate Poisson accurately approximated by Normal(lambda, lambda)
        let (nodes, weights) = gh31();
        let sd = lambda.sqrt();
        let mut acc = 0.0;
        for (&z, &w) in nodes.iter().zip(weights.iter()) {
            let m = (lambda + sd * z).max(0.0);
            acc += w * f(m);
        }
        return acc;
    }
    let m0 = lambda.floor() as usize;
    let log_p0 = (m0 as f64) * lambda.ln() - lambda - ln_gamma((m0 + 1) as f64);
    let p0 = log_p0.exp();
    let mut sum_w = p0;
    let mut sum_wf = p0 * f(m0 as f64);

    // Step left from m0 - 1 down to 0
    let mut p_left = p0;
    let mut m_left = m0;
    while m_left > 0 && p_left > 1e-15 {
        p_left *= (m_left as f64) / lambda;
        m_left -= 1;
        sum_w += p_left;
        sum_wf += p_left * f(m_left as f64);
    }

    // Step right from m0 + 1 upwards
    let mut p_right = p0;
    let mut m_right = m0;
    for _ in 0..1000 {
        if p_right <= 1e-15 {
            break;
        }
        m_right += 1;
        p_right *= lambda / (m_right as f64);
        sum_w += p_right;
        sum_wf += p_right * f(m_right as f64);
    }

    sum_wf / sum_w.max(1e-300)
}

/// Evaluates `E[Y(t, M(t')) | X = x_cov]` for any of the 32 outcome-mediator pairings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_single_counterfactual_obs(
    outcome_family: OutcomeFamily,
    mediator_family: MediatorFamily,
    alpha_m: &[f64],
    sigma_m: f64,
    beta_y: &[f64],
    aux_y: f64,
    cox_fit: Option<&SurvivalFit>,
    surv_target: SurvivalTarget,
    surv_horizon: f64,
    interaction: bool,
    t: f64,
    t_prime: f64,
    x_cov: &[f64],
) -> f64 {
    let (_eta_m, mu_m) = eval_mediator_mean(mediator_family, alpha_m, t_prime, x_cov);

    // Closed-form exact fast paths where possible
    if outcome_family == OutcomeFamily::Linear {
        return eval_outcome_point(
            outcome_family,
            beta_y,
            aux_y,
            cox_fit,
            surv_target,
            surv_horizon,
            interaction,
            t,
            mu_m,
            x_cov,
        );
    }

    match mediator_family {
        MediatorFamily::Logit | MediatorFamily::Probit => {
            let p1 = mu_m;
            let p0 = 1.0 - p1;
            let y1 = eval_outcome_point(
                outcome_family,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction,
                t,
                1.0,
                x_cov,
            );
            let y0 = eval_outcome_point(
                outcome_family,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction,
                t,
                0.0,
                x_cov,
            );
            p1 * y1 + p0 * y0
        }
        MediatorFamily::Linear => {
            // Exact MGF fast path for log-linear outcomes with Linear mediator
            if outcome_family == OutcomeFamily::Poisson
                || (matches!(
                    outcome_family,
                    OutcomeFamily::Exponential
                        | OutcomeFamily::WeibullPh
                        | OutcomeFamily::WeibullAft
                ) && surv_target == SurvivalTarget::ExpectedTime)
            {
                let gamma_m = if interaction {
                    beta_y[2] + beta_y[3] * t
                } else {
                    beta_y[2]
                };
                let scale_m = match outcome_family {
                    OutcomeFamily::Poisson => gamma_m,
                    OutcomeFamily::Exponential => -gamma_m,
                    OutcomeFamily::WeibullPh => -gamma_m / aux_y.clamp(-4.0, 4.0).exp(),
                    OutcomeFamily::WeibullAft => gamma_m,
                    _ => gamma_m,
                };
                let base_y = eval_outcome_point(
                    outcome_family,
                    beta_y,
                    aux_y,
                    cox_fit,
                    surv_target,
                    surv_horizon,
                    interaction,
                    t,
                    mu_m,
                    x_cov,
                );
                let mgf_shift = (0.5 * scale_m * scale_m * sigma_m * sigma_m)
                    .min(20.0)
                    .exp();
                return base_y * mgf_shift;
            }
            // High-accuracy 31-point Gauss-Hermite integration over M ~ N(mu_m, sigma_m^2)
            let (nodes, weights) = gh31();
            let mut acc = 0.0;
            for (&z, &w) in nodes.iter().zip(weights.iter()) {
                let m_val = mu_m + sigma_m * z;
                acc += w * eval_outcome_point(
                    outcome_family,
                    beta_y,
                    aux_y,
                    cox_fit,
                    surv_target,
                    surv_horizon,
                    interaction,
                    t,
                    m_val,
                    x_cov,
                );
            }
            acc
        }
        MediatorFamily::Poisson => integrate_poisson(mu_m, |m_val| {
            eval_outcome_point(
                outcome_family,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction,
                t,
                m_val,
                x_cov,
            )
        }),
    }
}

/// Evaluates `E[Y(t, m_fixed) | X = x_cov]` for Controlled Direct Effect `CDE(m*)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_cde_obs(
    outcome_family: OutcomeFamily,
    beta_y: &[f64],
    aux_y: f64,
    cox_fit: Option<&SurvivalFit>,
    surv_target: SurvivalTarget,
    surv_horizon: f64,
    interaction: bool,
    t: f64,
    m_fixed: f64,
    x_cov: &[f64],
) -> f64 {
    eval_outcome_point(
        outcome_family,
        beta_y,
        aux_y,
        cox_fit,
        surv_target,
        surv_horizon,
        interaction,
        t,
        m_fixed,
        x_cov,
    )
}

/// Evaluates conditional outcome `E[Y | T=t, M1=m1, M2=m2, X=x_cov]` for dual-mediator models.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_dual_outcome_point(
    outcome_family: OutcomeFamily,
    beta_y: &[f64],
    aux_y: f64,
    cox_fit: Option<&SurvivalFit>,
    surv_target: SurvivalTarget,
    surv_horizon: f64,
    interaction_tm: bool,
    interaction_m1m2: bool,
    t: f64,
    m1: f64,
    m2: f64,
    x_cov: &[f64],
) -> f64 {
    let mut idx = 0;
    let mut eta = if outcome_family == OutcomeFamily::CoxPh {
        0.0
    } else {
        let c = beta_y[0];
        idx = 1;
        c
    };
    eta += beta_y[idx] * t + beta_y[idx + 1] * m1 + beta_y[idx + 2] * m2;
    idx += 3;
    if interaction_tm {
        eta += beta_y[idx] * t * m1 + beta_y[idx + 1] * t * m2;
        idx += 2;
    }
    if interaction_m1m2 {
        eta += beta_y[idx] * m1 * m2;
        idx += 1;
    }
    eta += dot(&beta_y[idx..], x_cov);

    match outcome_family {
        OutcomeFamily::Linear => eta,
        OutcomeFamily::Logit => logistic(eta.clamp(-35.0, 35.0)),
        OutcomeFamily::Probit => norm_cdf(eta.clamp(-12.0, 12.0)),
        OutcomeFamily::Poisson => eta.clamp(-25.0, 25.0).exp(),
        OutcomeFamily::Exponential => {
            let e = eta.clamp(-25.0, 25.0);
            match surv_target {
                SurvivalTarget::ExpectedTime => (-e).exp(),
                SurvivalTarget::SurvivalProb => (-surv_horizon * e.exp()).exp(),
                SurvivalTarget::LogHazard => e,
            }
        }
        OutcomeFamily::WeibullPh => {
            let e = eta.clamp(-25.0, 25.0);
            let p = aux_y.clamp(-4.0, 4.0).exp();
            match surv_target {
                SurvivalTarget::ExpectedTime => ln_gamma(1.0 + 1.0 / p).exp() * (-e / p).exp(),
                SurvivalTarget::SurvivalProb => (-(surv_horizon.powf(p) * e.exp())).exp(),
                SurvivalTarget::LogHazard => e,
            }
        }
        OutcomeFamily::WeibullAft => {
            let e = eta.clamp(-25.0, 25.0);
            let sigma = aux_y.clamp(-4.0, 4.0).exp();
            match surv_target {
                SurvivalTarget::ExpectedTime => ln_gamma(1.0 + sigma).exp() * e.exp(),
                SurvivalTarget::SurvivalProb => {
                    if surv_horizon <= 0.0 {
                        1.0
                    } else {
                        let z = ((surv_horizon.ln() - e) / sigma).clamp(-30.0, 30.0);
                        (-z.exp()).exp()
                    }
                }
                SurvivalTarget::LogHazard => e,
            }
        }
        OutcomeFamily::CoxPh => {
            let e = eta.clamp(-25.0, 25.0);
            match surv_target {
                SurvivalTarget::LogHazard => e,
                SurvivalTarget::SurvivalProb => {
                    if let Some(cf) = cox_fit {
                        let h0 = if cf.cox_baseline_times.is_empty()
                            || surv_horizon < cf.cox_baseline_times[0]
                        {
                            0.0
                        } else {
                            let p_idx = cf
                                .cox_baseline_times
                                .partition_point(|&tk| tk <= surv_horizon);
                            if p_idx == 0 {
                                0.0
                            } else {
                                cf.cox_baseline_cumhaz[p_idx - 1]
                            }
                        };
                        (-h0 * e.exp()).exp()
                    } else {
                        (-e.exp()).exp()
                    }
                }
                SurvivalTarget::ExpectedTime => {
                    if let Some(cf) = cox_fit {
                        let hr = e.exp();
                        let mut area = 0.0;
                        let mut prev_t = 0.0;
                        let mut prev_s = 1.0;
                        for (&tk, &hk) in cf
                            .cox_baseline_times
                            .iter()
                            .zip(cf.cox_baseline_cumhaz.iter())
                        {
                            if tk >= surv_horizon {
                                area += prev_s * (surv_horizon - prev_t);
                                return area;
                            }
                            area += prev_s * (tk - prev_t);
                            prev_t = tk;
                            prev_s = (-hk * hr).exp();
                        }
                        area + prev_s * (surv_horizon - prev_t)
                    } else {
                        (-e).exp()
                    }
                }
            }
        }
    }
}

/// Evaluates dual-mediator parallel potential outcome `E[Y(t, M1(t1), M2(t2)) | X = x_cov]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_dual_parallel_obs(
    outcome_family: OutcomeFamily,
    m1_family: MediatorFamily,
    m2_family: MediatorFamily,
    alpha1: &[f64],
    sigma1: f64,
    alpha2: &[f64],
    sigma2: f64,
    beta_y: &[f64],
    aux_y: f64,
    cox_fit: Option<&SurvivalFit>,
    surv_target: SurvivalTarget,
    surv_horizon: f64,
    interaction_tm: bool,
    interaction_m1m2: bool,
    t: f64,
    t1: f64,
    t2: f64,
    x_cov: &[f64],
) -> f64 {
    let (_, mu1) = eval_mediator_mean(m1_family, alpha1, t1, x_cov);
    let (_, mu2) = eval_mediator_mean(m2_family, alpha2, t2, x_cov);

    // Exact closed-form for Linear outcome (since M1 _|_ M2 | T, X -> E[M1 M2] = E[M1] E[M2])
    if outcome_family == OutcomeFamily::Linear {
        return eval_dual_outcome_point(
            outcome_family,
            beta_y,
            aux_y,
            cox_fit,
            surv_target,
            surv_horizon,
            interaction_tm,
            interaction_m1m2,
            t,
            mu1,
            mu2,
            x_cov,
        );
    }

    // Helper for integrating M2 given fixed m1
    let eval_given_m1 = |m1_val: f64| -> f64 {
        match m2_family {
            MediatorFamily::Logit | MediatorFamily::Probit => {
                let y1 = eval_dual_outcome_point(
                    outcome_family,
                    beta_y,
                    aux_y,
                    cox_fit,
                    surv_target,
                    surv_horizon,
                    interaction_tm,
                    interaction_m1m2,
                    t,
                    m1_val,
                    1.0,
                    x_cov,
                );
                let y0 = eval_dual_outcome_point(
                    outcome_family,
                    beta_y,
                    aux_y,
                    cox_fit,
                    surv_target,
                    surv_horizon,
                    interaction_tm,
                    interaction_m1m2,
                    t,
                    m1_val,
                    0.0,
                    x_cov,
                );
                mu2 * y1 + (1.0 - mu2) * y0
            }
            MediatorFamily::Linear => {
                let (nodes, weights) = gh15();
                let mut acc = 0.0;
                for (&z, &w) in nodes.iter().zip(weights.iter()) {
                    let m2_val = mu2 + sigma2 * z;
                    acc += w * eval_dual_outcome_point(
                        outcome_family,
                        beta_y,
                        aux_y,
                        cox_fit,
                        surv_target,
                        surv_horizon,
                        interaction_tm,
                        interaction_m1m2,
                        t,
                        m1_val,
                        m2_val,
                        x_cov,
                    );
                }
                acc
            }
            MediatorFamily::Poisson => integrate_poisson(mu2, |m2_val| {
                eval_dual_outcome_point(
                    outcome_family,
                    beta_y,
                    aux_y,
                    cox_fit,
                    surv_target,
                    surv_horizon,
                    interaction_tm,
                    interaction_m1m2,
                    t,
                    m1_val,
                    m2_val,
                    x_cov,
                )
            }),
        }
    };

    match m1_family {
        MediatorFamily::Logit | MediatorFamily::Probit => {
            mu1 * eval_given_m1(1.0) + (1.0 - mu1) * eval_given_m1(0.0)
        }
        MediatorFamily::Linear => {
            let (nodes, weights) = gh15();
            let mut acc = 0.0;
            for (&z, &w) in nodes.iter().zip(weights.iter()) {
                acc += w * eval_given_m1(mu1 + sigma1 * z);
            }
            acc
        }
        MediatorFamily::Poisson => integrate_poisson(mu1, eval_given_m1),
    }
}

/// Evaluates dual-mediator sequential potential outcome `E[Y(t, M1(t1), M2(t2, M1(t3))) | X = x_cov]`
/// where `M2` model has design `[1, T, M1, (T*M1 if interaction_tm1), X...]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_dual_sequential_obs(
    outcome_family: OutcomeFamily,
    m1_family: MediatorFamily,
    m2_family: MediatorFamily,
    alpha1: &[f64],
    sigma1: f64,
    alpha2: &[f64],
    sigma2: f64,
    interaction_m2_tm1: bool,
    beta_y: &[f64],
    aux_y: f64,
    cox_fit: Option<&SurvivalFit>,
    surv_target: SurvivalTarget,
    surv_horizon: f64,
    interaction_tm: bool,
    interaction_m1m2: bool,
    t: f64,
    t1: f64,
    t2: f64,
    t3_for_m2: f64,
    coupled_m1: bool,
    x_cov: &[f64],
) -> f64 {
    let (_, mu1_t1) = eval_mediator_mean(m1_family, alpha1, t1, x_cov);

    let eval_m2_mean_given_m1 = |m1_val: f64| -> f64 {
        let mut eta2 = alpha2[0] + alpha2[1] * t2 + alpha2[2] * m1_val;
        let off = if interaction_m2_tm1 {
            eta2 += alpha2[3] * t2 * m1_val;
            4
        } else {
            3
        };
        eta2 += dot(&alpha2[off..], x_cov);
        match m2_family {
            MediatorFamily::Linear => eta2,
            MediatorFamily::Logit => logistic(eta2.clamp(-35.0, 35.0)),
            MediatorFamily::Probit => norm_cdf(eta2.clamp(-12.0, 12.0)),
            MediatorFamily::Poisson => eta2.clamp(-20.0, 20.0).exp(),
        }
    };

    let integrate_m2_and_y = |m1_for_y: f64, m1_for_m2: f64| -> f64 {
        let mu2 = eval_m2_mean_given_m1(m1_for_m2);
        if outcome_family == OutcomeFamily::Linear {
            return eval_dual_outcome_point(
                outcome_family,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction_tm,
                interaction_m1m2,
                t,
                m1_for_y,
                mu2,
                x_cov,
            );
        }
        match m2_family {
            MediatorFamily::Logit | MediatorFamily::Probit => {
                let y1 = eval_dual_outcome_point(
                    outcome_family,
                    beta_y,
                    aux_y,
                    cox_fit,
                    surv_target,
                    surv_horizon,
                    interaction_tm,
                    interaction_m1m2,
                    t,
                    m1_for_y,
                    1.0,
                    x_cov,
                );
                let y0 = eval_dual_outcome_point(
                    outcome_family,
                    beta_y,
                    aux_y,
                    cox_fit,
                    surv_target,
                    surv_horizon,
                    interaction_tm,
                    interaction_m1m2,
                    t,
                    m1_for_y,
                    0.0,
                    x_cov,
                );
                mu2 * y1 + (1.0 - mu2) * y0
            }
            MediatorFamily::Linear => {
                let (nodes, weights) = gh15();
                let mut acc = 0.0;
                for (&z, &w) in nodes.iter().zip(weights.iter()) {
                    acc += w * eval_dual_outcome_point(
                        outcome_family,
                        beta_y,
                        aux_y,
                        cox_fit,
                        surv_target,
                        surv_horizon,
                        interaction_tm,
                        interaction_m1m2,
                        t,
                        m1_for_y,
                        mu2 + sigma2 * z,
                        x_cov,
                    );
                }
                acc
            }
            MediatorFamily::Poisson => integrate_poisson(mu2, |m2_val| {
                eval_dual_outcome_point(
                    outcome_family,
                    beta_y,
                    aux_y,
                    cox_fit,
                    surv_target,
                    surv_horizon,
                    interaction_tm,
                    interaction_m1m2,
                    t,
                    m1_for_y,
                    m2_val,
                    x_cov,
                )
            }),
        }
    };

    // Fast path when Linear outcome, Linear M2, and no M1*M2 nonlinearity:
    if outcome_family == OutcomeFamily::Linear
        && m2_family == MediatorFamily::Linear
        && !interaction_m1m2
    {
        let (_, mu1_t3) = if coupled_m1 {
            (0.0, mu1_t1)
        } else {
            eval_mediator_mean(m1_family, alpha1, t3_for_m2, x_cov)
        };
        let mu2 = eval_m2_mean_given_m1(mu1_t3);
        return eval_dual_outcome_point(
            outcome_family,
            beta_y,
            aux_y,
            cox_fit,
            surv_target,
            surv_horizon,
            interaction_tm,
            interaction_m1m2,
            t,
            mu1_t1,
            mu2,
            x_cov,
        );
    }

    if coupled_m1 {
        // M1 drawn once from M1(t1) and fed to both M2(t2, M1) and Y(t, M1, M2)
        match m1_family {
            MediatorFamily::Logit | MediatorFamily::Probit => {
                mu1_t1 * integrate_m2_and_y(1.0, 1.0)
                    + (1.0 - mu1_t1) * integrate_m2_and_y(0.0, 0.0)
            }
            MediatorFamily::Linear => {
                let (nodes, weights) = gh15();
                let mut acc = 0.0;
                for (&z, &w) in nodes.iter().zip(weights.iter()) {
                    let m1_val = mu1_t1 + sigma1 * z;
                    acc += w * integrate_m2_and_y(m1_val, m1_val);
                }
                acc
            }
            MediatorFamily::Poisson => {
                integrate_poisson(mu1_t1, |m1_val| integrate_m2_and_y(m1_val, m1_val))
            }
        }
    } else {
        // Interventional: M1_Y ~ M1(t1) independent of M1_M2 ~ M1(t3_for_m2)
        let (_, mu1_t3) = eval_mediator_mean(m1_family, alpha1, t3_for_m2, x_cov);
        let eval_given_m1_y = |m1_y: f64| -> f64 {
            match m1_family {
                MediatorFamily::Logit | MediatorFamily::Probit => {
                    mu1_t3 * integrate_m2_and_y(m1_y, 1.0)
                        + (1.0 - mu1_t3) * integrate_m2_and_y(m1_y, 0.0)
                }
                MediatorFamily::Linear => {
                    let (nodes, weights) = gh15();
                    let mut acc = 0.0;
                    for (&z, &w) in nodes.iter().zip(weights.iter()) {
                        acc += w * integrate_m2_and_y(m1_y, mu1_t3 + sigma1 * z);
                    }
                    acc
                }
                MediatorFamily::Poisson => {
                    integrate_poisson(mu1_t3, |m1_m2| integrate_m2_and_y(m1_y, m1_m2))
                }
            }
        };
        match m1_family {
            MediatorFamily::Logit | MediatorFamily::Probit => {
                mu1_t1 * eval_given_m1_y(1.0) + (1.0 - mu1_t1) * eval_given_m1_y(0.0)
            }
            MediatorFamily::Linear => {
                let (nodes, weights) = gh15();
                let mut acc = 0.0;
                for (&z, &w) in nodes.iter().zip(weights.iter()) {
                    acc += w * eval_given_m1_y(mu1_t1 + sigma1 * z);
                }
                acc
            }
            MediatorFamily::Poisson => integrate_poisson(mu1_t1, eval_given_m1_y),
        }
    }
}

/// Converts a `MediatorFamily` into its underlying `GlmKind`.
#[inline]
pub(crate) fn mediator_to_glm(f: MediatorFamily) -> GlmKind {
    match f {
        MediatorFamily::Linear => GlmKind::Linear,
        MediatorFamily::Logit => GlmKind::Logit,
        MediatorFamily::Probit => GlmKind::Probit,
        MediatorFamily::Poisson => GlmKind::Poisson,
    }
}

/// Converts an `OutcomeFamily` into either `GlmKind` or `SurvivalKind`.
#[inline]
pub(crate) fn outcome_kind(f: OutcomeFamily) -> std::result::Result<GlmKind, SurvivalKind> {
    match f {
        OutcomeFamily::Linear => Ok(GlmKind::Linear),
        OutcomeFamily::Logit => Ok(GlmKind::Logit),
        OutcomeFamily::Probit => Ok(GlmKind::Probit),
        OutcomeFamily::Poisson => Ok(GlmKind::Poisson),
        OutcomeFamily::Exponential => Err(SurvivalKind::Exponential),
        OutcomeFamily::WeibullPh => Err(SurvivalKind::WeibullPh),
        OutcomeFamily::WeibullAft => Err(SurvivalKind::WeibullAft),
        OutcomeFamily::CoxPh => Err(SurvivalKind::CoxPh),
    }
}
