//! Single-mediator (`mediate`), Stata 19 dual-mediator (`mediate multiple`, parallel &
//! sequential pathways), and Imai-Keele-Tingley quasi-Bayesian simulation (`medeff`)
//! with Influence-Function, Delta-Method, and Parallel Cluster/Pairs Bootstrap inference.

use std::collections::BTreeMap;

use crate::counterfactual::{
    eval_cde_obs, eval_dual_outcome_point, eval_dual_parallel_obs, eval_dual_sequential_obs,
    eval_single_counterfactual_obs, mediator_to_glm, outcome_kind, FittedMediator, FittedOutcome,
};
use crate::error::{MediateError, Result};
use crate::glm::fit_glm;
use crate::linalg::{cholesky, dot, matvec, sandwich_aba_t};
use crate::models::{
    CoxTies, EffectEstimate, MediationDataset, MediatorFamily, MultipleMediationDataset,
    MultiplePathway, OutcomeFamily, SurvivalTarget, VceMode,
};
use crate::special::inv_norm_cdf;
use crate::survival::fit_survival;

/// Deterministic fast PRNG (`SplitMix64` mixer + `Xoshiro256++`) for reproducible parallel bootstrap & MC.
#[derive(Debug, Clone)]
pub(crate) struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    pub fn from_seed(seed: u64) -> Self {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_sm = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        ((self.next_u64() as u128 * bound as u128) >> 64) as usize
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Configuration for single-mediator causal mediation (`mediate`).
#[derive(Debug, Clone)]
pub struct MediateConfig {
    /// Outcome model family.
    pub outcome_family: OutcomeFamily,
    /// Mediator model family.
    pub mediator_family: MediatorFamily,
    /// Include treatment-mediator interaction `T * M` in the outcome model.
    pub interaction: bool,
    /// Baseline (control) treatment level `t0`.
    pub t0: f64,
    /// Alternative (treated) treatment level `t1`.
    pub t1: f64,
    /// Reference mediator value `m*` for Controlled Direct Effect `CDE(m*)`.
    pub m_control: f64,
    /// Scale for survival outcomes (`ExpectedTime`, `SurvivalProb`, `LogHazard`).
    pub survival_target: SurvivalTarget,
    /// Optional horizon `t_horizon` for survival probability or Cox RMST.
    pub survival_horizon: Option<f64>,
    /// Tie-handling method for Cox PH.
    pub cox_ties: CoxTies,
    /// Optional covariate profile `x_at` (length `p_x`) for conditional evaluation instead of population averaging.
    pub at_covariates: Option<Vec<f64>>,
    /// Variance estimator (`InfluenceFunction`, `DeltaMethod`, `Bootstrap`).
    pub vce_mode: VceMode,
    /// Use robust sandwich covariance for `DeltaMethod` (ignored for `InfluenceFunction`, which is always robust).
    pub robust_se: bool,
    /// Confidence level in `(0, 1)` (default `0.95`).
    pub conf_level: f64,
    /// Number of bootstrap replicates (when `vce_mode == VceMode::Bootstrap`).
    pub bootstrap_reps: usize,
    /// Deterministic PRNG seed for bootstrap.
    pub seed: u64,
    /// Worker thread count (`0` = `std::thread::available_parallelism()`).
    pub threads: usize,
}

impl Default for MediateConfig {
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
            vce_mode: VceMode::InfluenceFunction,
            robust_se: true,
            conf_level: 0.95,
            bootstrap_reps: 200,
            seed: 2026_1231,
            threads: 0,
        }
    }
}

/// Complete single-mediator result (`mediate`).
#[derive(Debug, Clone)]
pub struct MediateResult {
    /// Number of observations.
    pub n_obs: usize,
    /// Number of clusters (if clustered).
    pub n_clusters: Option<usize>,
    /// Outcome model family.
    pub outcome_family: OutcomeFamily,
    /// Mediator model family.
    pub mediator_family: MediatorFamily,
    /// Variance estimator used.
    pub vce_mode: VceMode,
    /// Potential outcome means: `[Y00, Y10, Y01, Y11, Y_cde1, Y_cde0]`.
    pub potential_outcomes: Vec<EffectEstimate>,
    /// Primary additive causal mediation effects (`TE`, `NDE`/`PNDE`, `TNDE`, `NIE`/`PNIE`, `TNIE`, `CDE`, `PropMediated_PNIE`, `PropMediated_TNIE`, `PropMediated_Avg`).
    pub effects: Vec<EffectEstimate>,
    /// Ratio-scale effects (`OR_TE`, `OR_NDE`, `OR_NIE`, `RR_TE`, `RR_NDE`, `RR_NIE`) when applicable.
    pub ratio_effects: Vec<EffectEstimate>,
    /// Fitted mediator regression coefficients.
    pub mediator_beta: Vec<f64>,
    /// Fitted mediator residual variance `sigma_M^2` (for Linear mediator).
    pub mediator_sigma2: f64,
    /// Fitted mediator R^2 / pseudo-R^2.
    pub mediator_r2: f64,
    /// Fitted outcome regression coefficients.
    pub outcome_beta: Vec<f64>,
    /// Fitted outcome auxiliary parameter (`gamma` or `ln(sigma)` for Weibull).
    pub outcome_aux: Option<f64>,
    /// Number of threads used.
    pub threads_used: usize,
}

/// Configuration for Stata 19 `mediate multiple` dual-mediator estimation.
#[derive(Debug, Clone)]
pub struct MultipleMediateConfig {
    /// Pathway topology (`Parallel` or `Sequential`).
    pub pathway: MultiplePathway,
    /// Outcome model family.
    pub outcome_family: OutcomeFamily,
    /// First mediator model family.
    pub m1_family: MediatorFamily,
    /// Second mediator model family.
    pub m2_family: MediatorFamily,
    /// Include `T*M1` and `T*M2` interactions in the outcome model.
    pub interaction_tm: bool,
    /// Include `M1*M2` interaction in the outcome model.
    pub interaction_m1m2: bool,
    /// For sequential pathway: include `T*M1` interaction in the `M2` model.
    pub interaction_m2_tm1: bool,
    /// Baseline treatment `t0`.
    pub t0: f64,
    /// Alternative treatment `t1`.
    pub t1: f64,
    /// Fixed `m1*` for CDE.
    pub m1_control: f64,
    /// Fixed `m2*` for CDE.
    pub m2_control: f64,
    /// Scale for survival outcomes.
    pub survival_target: SurvivalTarget,
    /// Optional horizon for survival probability / Cox RMST.
    pub survival_horizon: Option<f64>,
    /// Cox tie handling.
    pub cox_ties: CoxTies,
    /// Variance estimator mode.
    pub vce_mode: VceMode,
    /// Use robust VCE for `DeltaMethod`.
    pub robust_se: bool,
    /// Confidence level.
    pub conf_level: f64,
    /// Bootstrap replicates.
    pub bootstrap_reps: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Worker threads (`0` = auto).
    pub threads: usize,
}

impl Default for MultipleMediateConfig {
    fn default() -> Self {
        Self {
            pathway: MultiplePathway::Parallel,
            outcome_family: OutcomeFamily::Linear,
            m1_family: MediatorFamily::Linear,
            m2_family: MediatorFamily::Linear,
            interaction_tm: true,
            interaction_m1m2: false,
            interaction_m2_tm1: false,
            t0: 0.0,
            t1: 1.0,
            m1_control: 0.0,
            m2_control: 0.0,
            survival_target: SurvivalTarget::ExpectedTime,
            survival_horizon: None,
            cox_ties: CoxTies::Breslow,
            vce_mode: VceMode::InfluenceFunction,
            robust_se: true,
            conf_level: 0.95,
            bootstrap_reps: 200,
            seed: 2026_1231,
            threads: 0,
        }
    }
}

/// Complete dual-mediator (`mediate multiple`) result.
#[derive(Debug, Clone)]
pub struct MultipleMediateResult {
    /// Number of observations.
    pub n_obs: usize,
    /// Pathway topology (`Parallel` or `Sequential`).
    pub pathway: MultiplePathway,
    /// Variance estimator used.
    pub vce_mode: VceMode,
    /// Potential outcome means.
    pub potential_outcomes: Vec<EffectEstimate>,
    /// Decomposed pathway effects (`TE`, `NDE`, `NIE_M1`, `NIE_M2`, `NIE_joint`, `CDE`, `PropMediated_*`, etc.).
    pub effects: Vec<EffectEstimate>,
    /// Mediator 1 regression coefficients.
    pub m1_beta: Vec<f64>,
    /// Mediator 2 regression coefficients.
    pub m2_beta: Vec<f64>,
    /// Outcome regression coefficients.
    pub outcome_beta: Vec<f64>,
    /// Number of threads used.
    pub threads_used: usize,
}

/// Configuration for Imai-Keele-Tingley quasi-Bayesian simulation (`medeff`).
#[derive(Debug, Clone)]
pub struct MedeffConfig {
    /// Single-mediator structural model configuration.
    pub base: MediateConfig,
    /// Number of quasi-Bayesian Monte Carlo parameter draws (default `1000`).
    pub sims: usize,
}

impl Default for MedeffConfig {
    fn default() -> Self {
        Self {
            base: MediateConfig::default(),
            sims: 1000,
        }
    }
}

/// Result of Imai-Keele-Tingley quasi-Bayesian simulation (`medeff`).
#[derive(Debug, Clone)]
pub struct MedeffResult {
    /// Number of observations.
    pub n_obs: usize,
    /// Number of Monte Carlo draws.
    pub sims: usize,
    /// Simulation estimates (`ACME_control`, `ACME_treated`, `ACME_avg`, `ADE_control`, `ADE_treated`, `ADE_avg`, `TE`, `PropMediated_avg`).
    pub effects: Vec<EffectEstimate>,
    /// Number of threads used.
    pub threads_used: usize,
}

pub(crate) fn resolve_threads(requested: usize) -> usize {
    if requested > 0 {
        requested
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

pub(crate) fn validate_common_config(
    t0: f64,
    t1: f64,
    conf_level: f64,
    vce_mode: VceMode,
    bootstrap_reps: usize,
) -> Result<f64> {
    if !t0.is_finite() || !t1.is_finite() || (t1 - t0).abs() <= 1e-15 {
        return Err(MediateError::InvalidInput(
            "treatment levels t0 and t1 must be finite and distinct".to_string(),
        ));
    }
    if !conf_level.is_finite() || conf_level <= 0.0 || conf_level >= 1.0 {
        return Err(MediateError::InvalidInput(format!(
            "conf_level must be in (0, 1), got {conf_level}"
        )));
    }
    if vce_mode == VceMode::Bootstrap && bootstrap_reps < 2 {
        return Err(MediateError::InvalidInput(
            "bootstrap_reps must be >= 2 when vce_mode is Bootstrap".to_string(),
        ));
    }
    Ok(inv_norm_cdf(0.5 + 0.5 * conf_level))
}

pub(crate) fn build_mediator_design(t: &[f64], x: &[f64], n: usize, p_x: usize) -> Vec<f64> {
    let p_m = 2 + p_x;
    let mut dm = vec![0.0; n * p_m];
    for i in 0..n {
        let dst = &mut dm[i * p_m..(i + 1) * p_m];
        dst[0] = 1.0;
        dst[1] = t[i];
        if p_x > 0 {
            dst[2..].copy_from_slice(&x[i * p_x..(i + 1) * p_x]);
        }
    }
    dm
}

pub(crate) fn build_outcome_design(
    t: &[f64],
    m: &[f64],
    x: &[f64],
    n: usize,
    p_x: usize,
    interaction: bool,
) -> Vec<f64> {
    let p_y = 3 + usize::from(interaction) + p_x;
    let mut dy = vec![0.0; n * p_y];
    for i in 0..n {
        let dst = &mut dy[i * p_y..(i + 1) * p_y];
        dst[0] = 1.0;
        dst[1] = t[i];
        dst[2] = m[i];
        let cov_off = if interaction {
            dst[3] = t[i] * m[i];
            4
        } else {
            3
        };
        if p_x > 0 {
            dst[cov_off..].copy_from_slice(&x[i * p_x..(i + 1) * p_x]);
        }
    }
    dy
}

pub(crate) fn fit_single_mediator_and_outcome(
    data: &MediationDataset,
    outcome_family: OutcomeFamily,
    mediator_family: MediatorFamily,
    interaction: bool,
    cox_ties: CoxTies,
) -> Result<(FittedMediator, FittedOutcome)> {
    let n = data.y.len();
    let dm = build_mediator_design(&data.t, &data.x, n, data.p_x);
    let p_m = 2 + data.p_x;
    let med_fit = fit_glm(
        mediator_to_glm(mediator_family),
        &dm,
        n,
        p_m,
        &data.m,
        data.weights.as_deref(),
        None,
    )?;

    let dy = build_outcome_design(&data.t, &data.m, &data.x, n, data.p_x, interaction);
    let p_y = 3 + usize::from(interaction) + data.p_x;
    let out_fit = match outcome_kind(outcome_family) {
        Ok(gk) => FittedOutcome::Glm(fit_glm(
            gk,
            &dy,
            n,
            p_y,
            &data.y,
            data.weights.as_deref(),
            None,
        )?),
        Err(sk) => {
            let unit_ev: Vec<f64>;
            let ev = match data.event.as_deref() {
                Some(e) => e,
                None => {
                    unit_ev = vec![1.0; n];
                    &unit_ev
                }
            };
            FittedOutcome::Survival(fit_survival(
                sk,
                &dy,
                n,
                p_y,
                &data.y,
                ev,
                data.weights.as_deref(),
                cox_ties,
            )?)
        }
    };

    Ok((FittedMediator { fit: med_fit }, out_fit))
}

pub(crate) fn resolve_survival_horizon(
    outcome: &FittedOutcome,
    data_y: &[f64],
    requested: Option<f64>,
) -> Result<f64> {
    match requested {
        Some(h) => {
            if !h.is_finite() || h <= 0.0 {
                return Err(MediateError::InvalidInput(format!(
                    "survival_horizon must be finite and > 0, got {h}"
                )));
            }
            Ok(h)
        }
        None => match outcome {
            FittedOutcome::Survival(sf) => Ok(sf.max_time),
            _ => {
                let max_t = data_y.iter().copied().fold(0.0_f64, f64::max);
                Ok(if max_t > 0.0 { max_t } else { 1.0 })
            }
        },
    }
}

/// Evaluates the 6 single-mediator POMs `[Y00, Y10, Y01, Y11, Y_cde1, Y_cde0]`
/// per observation (`n * 6`) and weighted population means (`[6]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_single_poms(
    x: &[f64],
    n: usize,
    p_x: usize,
    w_norm: &[f64],
    outcome_family: OutcomeFamily,
    mediator_family: MediatorFamily,
    alpha_m: &[f64],
    sigma_m: f64,
    beta_y: &[f64],
    aux_y: f64,
    cox_fit: Option<&crate::survival::SurvivalFit>,
    surv_target: SurvivalTarget,
    surv_horizon: f64,
    interaction: bool,
    t0: f64,
    t1: f64,
    m_control: f64,
    at_cov: Option<&[f64]>,
    threads: usize,
    need_obs_matrix: bool,
) -> ([f64; 6], Vec<f64>) {
    if let Some(xc) = at_cov {
        let mut means = [0.0; 6];
        means[0] = eval_single_counterfactual_obs(
            outcome_family,
            mediator_family,
            alpha_m,
            sigma_m,
            beta_y,
            aux_y,
            cox_fit,
            surv_target,
            surv_horizon,
            interaction,
            t0,
            t0,
            xc,
        );
        means[1] = eval_single_counterfactual_obs(
            outcome_family,
            mediator_family,
            alpha_m,
            sigma_m,
            beta_y,
            aux_y,
            cox_fit,
            surv_target,
            surv_horizon,
            interaction,
            t1,
            t0,
            xc,
        );
        means[2] = eval_single_counterfactual_obs(
            outcome_family,
            mediator_family,
            alpha_m,
            sigma_m,
            beta_y,
            aux_y,
            cox_fit,
            surv_target,
            surv_horizon,
            interaction,
            t0,
            t1,
            xc,
        );
        means[3] = eval_single_counterfactual_obs(
            outcome_family,
            mediator_family,
            alpha_m,
            sigma_m,
            beta_y,
            aux_y,
            cox_fit,
            surv_target,
            surv_horizon,
            interaction,
            t1,
            t1,
            xc,
        );
        means[4] = eval_cde_obs(
            outcome_family,
            beta_y,
            aux_y,
            cox_fit,
            surv_target,
            surv_horizon,
            interaction,
            t1,
            m_control,
            xc,
        );
        means[5] = eval_cde_obs(
            outcome_family,
            beta_y,
            aux_y,
            cox_fit,
            surv_target,
            surv_horizon,
            interaction,
            t0,
            m_control,
            xc,
        );
        return (means, Vec::new());
    }

    let mut obs_vals = if need_obs_matrix {
        vec![0.0; n * 6]
    } else {
        Vec::new()
    };

    let compute_range = |start: usize, end: usize, mut out_slice: Option<&mut [f64]>| -> [f64; 6] {
        let mut sums = [0.0; 6];
        for i in start..end {
            let xc = &x[i * p_x..(i + 1) * p_x];
            let y00 = eval_single_counterfactual_obs(
                outcome_family,
                mediator_family,
                alpha_m,
                sigma_m,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction,
                t0,
                t0,
                xc,
            );
            let y10 = eval_single_counterfactual_obs(
                outcome_family,
                mediator_family,
                alpha_m,
                sigma_m,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction,
                t1,
                t0,
                xc,
            );
            let y01 = eval_single_counterfactual_obs(
                outcome_family,
                mediator_family,
                alpha_m,
                sigma_m,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction,
                t0,
                t1,
                xc,
            );
            let y11 = eval_single_counterfactual_obs(
                outcome_family,
                mediator_family,
                alpha_m,
                sigma_m,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction,
                t1,
                t1,
                xc,
            );
            let c1 = eval_cde_obs(
                outcome_family,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction,
                t1,
                m_control,
                xc,
            );
            let c0 = eval_cde_obs(
                outcome_family,
                beta_y,
                aux_y,
                cox_fit,
                surv_target,
                surv_horizon,
                interaction,
                t0,
                m_control,
                xc,
            );
            let wi = w_norm[i];
            sums[0] += wi * y00;
            sums[1] += wi * y10;
            sums[2] += wi * y01;
            sums[3] += wi * y11;
            sums[4] += wi * c1;
            sums[5] += wi * c0;
            if let Some(ref mut buf) = out_slice {
                let loc = (i - start) * 6;
                buf[loc] = y00;
                buf[loc + 1] = y10;
                buf[loc + 2] = y01;
                buf[loc + 3] = y11;
                buf[loc + 4] = c1;
                buf[loc + 5] = c0;
            }
        }
        sums
    };

    if threads > 1 && n >= 2048 {
        let n_chunks = threads.min(n / 512).max(1);
        let chunk_obs = n.div_ceil(n_chunks);
        let mut partial_sums = vec![[0.0; 6]; n_chunks];
        if need_obs_matrix {
            std::thread::scope(|scope| {
                let mut rem = obs_vals.as_mut_slice();
                let mut start = 0;
                for (c_idx, psum) in partial_sums.iter_mut().enumerate() {
                    let end = if c_idx + 1 == n_chunks {
                        n
                    } else {
                        (start + chunk_obs).min(n)
                    };
                    let len = (end - start) * 6;
                    let (head, tail) = rem.split_at_mut(len);
                    rem = tail;
                    scope.spawn(move || {
                        *psum = compute_range(start, end, Some(head));
                    });
                    start = end;
                }
            });
        } else {
            std::thread::scope(|scope| {
                let mut start = 0;
                for (c_idx, psum) in partial_sums.iter_mut().enumerate() {
                    let end = if c_idx + 1 == n_chunks {
                        n
                    } else {
                        (start + chunk_obs).min(n)
                    };
                    scope.spawn(move || {
                        *psum = compute_range(start, end, None);
                    });
                    start = end;
                }
            });
        }
        let mut totals = [0.0; 6];
        for ps in partial_sums {
            for k in 0..6 {
                totals[k] += ps[k];
            }
        }
        (totals, obs_vals)
    } else {
        let totals = compute_range(
            0,
            n,
            if need_obs_matrix {
                Some(obs_vals.as_mut_slice())
            } else {
                None
            },
        );
        (totals, obs_vals)
    }
}

/// Computes derived scalar effects vector (length 9) from 6 POMs `[Y00, Y10, Y01, Y11, c1, c0]`.
#[inline]
fn derive_single_effects(p: &[f64; 6]) -> [f64; 9] {
    let te = p[3] - p[0];
    let pnde = p[1] - p[0];
    let tnde = p[3] - p[2];
    let pnie = p[2] - p[0];
    let tnie = p[3] - p[1];
    let cde = p[4] - p[5];
    let denom = if te.abs() > 1e-12 { te } else { f64::NAN };
    let pm_pnie = pnie / denom;
    let pm_tnie = tnie / denom;
    let pm_avg = 0.5 * (pnie + tnie) / denom;
    [te, pnde, tnde, pnie, tnie, cde, pm_pnie, pm_tnie, pm_avg]
}

/// Computes cluster-summed or observation-level sandwich covariance from an influence matrix `if_mat` (`n * m`).
pub(crate) fn covariance_from_influence(
    if_mat: &[f64],
    n: usize,
    m: usize,
    clusters: Option<&[u64]>,
    mode: VceMode,
) -> (Vec<f64>, Option<usize>) {
    match clusters {
        Some(cl) => {
            let mut groups: BTreeMap<u64, Vec<f64>> = BTreeMap::new();
            for i in 0..n {
                let entry = groups.entry(cl[i]).or_insert_with(|| vec![0.0; m]);
                let row = &if_mat[i * m..(i + 1) * m];
                for j in 0..m {
                    entry[j] += row[j];
                }
            }
            let g = groups.len();
            let scale = if g > 1 && matches!(mode, VceMode::InfluenceFunction | VceMode::Crv1) {
                (g as f64) / ((g - 1) as f64)
            } else {
                1.0
            };
            let mut cov = vec![0.0; m * m];
            for g_vec in groups.values() {
                for j in 0..m {
                    for k in j..m {
                        cov[j * m + k] += scale * g_vec[j] * g_vec[k];
                    }
                }
            }
            for j in 0..m {
                for k in 0..j {
                    cov[j * m + k] = cov[k * m + j];
                }
            }
            (cov, Some(g))
        }
        None => {
            let scale = if n > 1 && mode == VceMode::InfluenceFunction {
                (n as f64) / ((n - 1) as f64)
            } else {
                1.0
            };
            let mut cov = vec![0.0; m * m];
            for i in 0..n {
                let row = &if_mat[i * m..(i + 1) * m];
                for j in 0..m {
                    for k in j..m {
                        cov[j * m + k] += scale * row[j] * row[k];
                    }
                }
            }
            if let VceMode::Hac(lags) = mode {
                for lag in 1..=lags {
                    let w = 1. - lag as f64 / (lags + 1) as f64;
                    for (a, b) in if_mat.chunks_exact(m).skip(lag).zip(if_mat.chunks_exact(m)) {
                        for j in 0..m {
                            for k in j..m {
                                cov[j * m + k] += w * (a[j] * b[k] + a[k] * b[j]);
                            }
                        }
                    }
                }
            }
            for j in 0..m {
                for k in 0..j {
                    cov[j * m + k] = cov[k * m + j];
                }
            }
            (cov, None)
        }
    }
}

/// Resamples indices for pairs or cluster bootstrap using deterministic `FastRng`.
pub(crate) fn resample_indices(
    n: usize,
    clusters: Option<&[u64]>,
    cluster_map: Option<&[Vec<usize>]>,
    rng: &mut FastRng,
) -> Vec<usize> {
    if let (Some(_), Some(c_lists)) = (clusters, cluster_map) {
        let g = c_lists.len();
        let mut idx = Vec::with_capacity(n);
        for _ in 0..g {
            let pick = rng.next_usize(g);
            idx.extend_from_slice(&c_lists[pick]);
        }
        idx
    } else {
        let mut idx = Vec::with_capacity(n);
        for _ in 0..n {
            idx.push(rng.next_usize(n));
        }
        idx
    }
}

pub(crate) fn group_cluster_indices(clusters: Option<&[u64]>) -> Option<Vec<Vec<usize>>> {
    clusters.map(|cl| {
        let mut map: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (i, &c) in cl.iter().enumerate() {
            map.entry(c).or_default().push(i);
        }
        map.into_values().collect()
    })
}

/// Estimates single-mediator causal effects (`mediate`) across any of the 32 outcome-mediator pairings.
pub fn estimate_mediate(data: &MediationDataset, cfg: &MediateConfig) -> Result<MediateResult> {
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
        FittedOutcome::Survival(sf) if sf.kind == crate::survival::SurvivalKind::CoxPh => Some(sf),
        _ => None,
    };

    let has_sigma_param = cfg.mediator_family == MediatorFamily::Linear;
    let p_m = med.fit.p;
    let k_m = p_m + usize::from(has_sigma_param);
    let k_y = outcome.k_params();
    let k_tot = k_m + k_y;

    let mut theta = Vec::with_capacity(k_tot);
    theta.extend_from_slice(&med.fit.beta);
    if has_sigma_param {
        theta.push(med.fit.sigma2.sqrt());
    }
    theta.extend_from_slice(outcome.beta());
    if let Some(aux) = outcome.aux_param() {
        theta.push(aux);
    }

    let need_obs = cfg.vce_mode.uses_scores() && cfg.at_covariates.is_none();
    let alpha0 = &theta[..p_m];
    let sigma0 = if has_sigma_param { theta[p_m] } else { 0.0 };
    let beta0 = &theta[k_m..k_m + outcome.beta().len()];
    let aux0 = outcome.aux_param().unwrap_or(0.0);

    let (pom_means, obs_poms) = eval_single_poms(
        &data.x,
        n,
        data.p_x,
        &w_norm,
        cfg.outcome_family,
        cfg.mediator_family,
        alpha0,
        sigma0,
        beta0,
        aux0,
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

    // Build Jacobian J_pom (6 x k_tot) wrt theta via central differences on smooth counterfactual expectation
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
        let mut th_plus = theta.clone();
        let mut th_minus = theta.clone();
        for col in 0..k_tot {
            let h = 1e-6 * (1.0 + theta[col].abs());
            th_plus[col] = theta[col] + h;
            th_minus[col] = theta[col] - h;
            if has_sigma_param && col == p_m && th_minus[col] <= 1e-9 {
                th_minus[col] = (theta[col] * 0.5).max(1e-9);
            }
            let step = th_plus[col] - th_minus[col];

            let (p_plus, _) = eval_single_poms(
                &data.x,
                n,
                data.p_x,
                &w_norm,
                cfg.outcome_family,
                cfg.mediator_family,
                &th_plus[..p_m],
                if has_sigma_param { th_plus[p_m] } else { 0.0 },
                &th_plus[k_m..k_m + outcome.beta().len()],
                if outcome.aux_param().is_some() {
                    th_plus[k_tot - 1]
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
            let (p_minus, _) = eval_single_poms(
                &data.x,
                n,
                data.p_x,
                &w_norm,
                cfg.outcome_family,
                cfg.mediator_family,
                &th_minus[..p_m],
                if has_sigma_param { th_minus[p_m] } else { 0.0 },
                &th_minus[k_m..k_m + outcome.beta().len()],
                if outcome.aux_param().is_some() {
                    th_minus[k_tot - 1]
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
                j_pom[r * k_tot + col] = (p_plus[r] - p_minus[r]) / step;
            }
            th_plus[col] = theta[col];
            th_minus[col] = theta[col];
        }
    }

    // Compute 6x6 covariance of POMs
    crate::vce::finite(&j_pom)?;
    let (v_pom, n_clusters) = match cfg.vce_mode {
        mode if mode.uses_scores() => {
            // Compute observation-level parameter influence IF_i(theta) = H^{-1} psi_i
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
            covariance_from_influence(&if_pom, n, 6, data.clusters.as_deref(), mode)
        }
        VceMode::DeltaMethod => {
            // Conditional delta-method V_theta = block_diag(V_M, [V_sig], V_Y)
            let mut v_th = vec![0.0; k_tot * k_tot];
            let v_m = if cfg.robust_se {
                &med.fit.vce_robust
            } else {
                // Classical VCE for Linear is sigma2 * bread_inv
                &med.fit.bread_inv
            };
            let m_scale = if !cfg.robust_se && cfg.mediator_family == MediatorFamily::Linear {
                med.fit.sigma2
            } else {
                1.0
            };
            for r in 0..p_m {
                for c in 0..p_m {
                    v_th[r * k_tot + c] = m_scale * v_m[r * p_m + c];
                }
            }
            if has_sigma_param {
                let sig_std = med.fit.sigma2.sqrt().max(1e-12);
                // Var(hat(sigma)) ~ sigma^2 / (2 * (n - p))
                v_th[p_m * k_tot + p_m] = (sig_std * sig_std) / (2.0 * ((n - p_m) as f64));
            }
            let v_y = if cfg.robust_se {
                outcome.vce_robust()
            } else {
                outcome.bread_inv()
            };
            let y_scale = if !cfg.robust_se && cfg.outcome_family == OutcomeFamily::Linear {
                if let FittedOutcome::Glm(ref g) = outcome {
                    g.sigma2
                } else {
                    1.0
                }
            } else {
                1.0
            };
            for r in 0..k_y {
                for c in 0..k_y {
                    v_th[(k_m + r) * k_tot + (k_m + c)] = y_scale * v_y[r * k_y + c];
                }
            }
            (sandwich_aba_t(&j_pom, 6, k_tot, &v_th)?, None)
        }
        _ => {
            let cluster_groups = group_cluster_indices(data.clusters.as_deref());
            let n_clusters_opt = cluster_groups.as_ref().map(|g| g.len());
            let reps = cfg.bootstrap_reps;
            let n_workers = threads.min(reps).max(1);
            let mut rep_poms: Vec<[f64; 6]> = vec![[f64::NAN; 6]; reps];
            let chunk_size = reps.div_ceil(n_workers);

            std::thread::scope(|scope| {
                let mut rem = rep_poms.as_mut_slice();
                let mut offset = 0usize;
                for _ in 0..n_workers {
                    if rem.is_empty() {
                        break;
                    }
                    let take = chunk_size.min(rem.len());
                    let (head, tail) = rem.split_at_mut(take);
                    rem = tail;
                    let c_groups = cluster_groups.as_deref();
                    scope.spawn(move || {
                        for (local_i, slot) in head.iter_mut().enumerate() {
                            let rep_idx = offset + local_i;
                            let rep_seed =
                                cfg.seed ^ (rep_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                            let mut rng = FastRng::from_seed(rep_seed);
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
                                if let (Some(ref mut dst), Some(ref src)) = (&mut bev, &data.event)
                                {
                                    dst.push(src[idx]);
                                }
                                if let (Some(ref mut dst), Some(ref src)) = (&mut bw, &data.weights)
                                {
                                    dst.push(src[idx]);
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
                                    FittedOutcome::Survival(sf)
                                        if sf.kind == crate::survival::SurvivalKind::CoxPh =>
                                    {
                                        Some(sf)
                                    }
                                    _ => None,
                                };
                                let b_sig = if cfg.mediator_family == MediatorFamily::Linear {
                                    bmed.fit.sigma2.sqrt()
                                } else {
                                    0.0
                                };
                                let (bp, _) = eval_single_poms(
                                    &bdata.x,
                                    nb,
                                    bdata.p_x,
                                    &bw_norm,
                                    cfg.outcome_family,
                                    cfg.mediator_family,
                                    &bmed.fit.beta,
                                    b_sig,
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
                return Err(MediateError::ConvergenceFailure(format!(
                    "only {} of {reps} bootstrap fits succeeded",
                    valid.len()
                )));
            }
            let r_cnt = valid.len() as f64;
            let mut mean_r = [0.0; 6];
            for r in &valid {
                for j in 0..6 {
                    mean_r[j] += r[j] / r_cnt;
                }
            }
            let mut cov = vec![0.0; 36];
            for r in &valid {
                for j in 0..6 {
                    for k in j..6 {
                        cov[j * 6 + k] += (r[j] - mean_r[j]) * (r[k] - mean_r[k]) / (r_cnt - 1.0);
                    }
                }
            }
            for j in 0..6 {
                for k in 0..j {
                    cov[j * 6 + k] = cov[k * 6 + j];
                }
            }
            (cov, n_clusters_opt)
        }
    };

    crate::vce::finite(&v_pom)?;
    // Derive effects & their covariance via delta method on V_pom (6 x 6)
    let eff_vals = derive_single_effects(&pom_means);
    let te = eff_vals[0];
    let pnde = eff_vals[1];
    let tnde = eff_vals[2];
    let pnie = eff_vals[3];
    let tnie = eff_vals[4];

    // Jacobian of 9 effects wrt 6 POMs [Y00, Y10, Y01, Y11, c1, c0]
    let mut j_eff = vec![0.0; 9 * 6];
    // 0: TE = Y11 - Y00
    j_eff[3] = 1.0;
    j_eff[0] = -1.0;
    // 1: PNDE = Y10 - Y00
    j_eff[6 + 1] = 1.0;
    j_eff[6] = -1.0;
    // 2: TNDE = Y11 - Y01
    j_eff[2 * 6 + 3] = 1.0;
    j_eff[2 * 6 + 2] = -1.0;
    // 3: PNIE = Y01 - Y00
    j_eff[3 * 6 + 2] = 1.0;
    j_eff[3 * 6] = -1.0;
    // 4: TNIE = Y11 - Y10
    j_eff[4 * 6 + 3] = 1.0;
    j_eff[4 * 6 + 1] = -1.0;
    // 5: CDE = c1 - c0
    j_eff[5 * 6 + 4] = 1.0;
    j_eff[5 * 6 + 5] = -1.0;

    if te.abs() > 1e-12 {
        let inv_te = 1.0 / te;
        let inv_te2 = inv_te * inv_te;
        // 6: PM_PNIE = (Y01 - Y00) / (Y11 - Y00)
        j_eff[6 * 6] = (-te + pnie) * inv_te2;
        j_eff[6 * 6 + 2] = inv_te;
        j_eff[6 * 6 + 3] = -pnie * inv_te2;
        // 7: PM_TNIE = (Y11 - Y10) / (Y11 - Y00)
        j_eff[7 * 6] = tnie * inv_te2;
        j_eff[7 * 6 + 1] = -inv_te;
        j_eff[7 * 6 + 3] = (te - tnie) * inv_te2;
        // 8: PM_AVG = 0.5 * (PM_PNIE + PM_TNIE)
        for col in 0..6 {
            j_eff[8 * 6 + col] = 0.5 * (j_eff[6 * 6 + col] + j_eff[7 * 6 + col]);
        }
    }

    let v_eff = sandwich_aba_t(&j_eff, 9, 6, &v_pom)?;

    let pom_names = ["Y00", "Y10", "Y01", "Y11", "Y_cde1", "Y_cde0"];
    let potential_outcomes: Vec<EffectEstimate> = pom_names
        .iter()
        .enumerate()
        .map(|(i, &nm)| {
            let se = v_pom[i * 6 + i].max(0.0).sqrt();
            EffectEstimate::from_est_se(nm, pom_means[i], se, z_crit)
        })
        .collect();

    let eff_names = [
        "TE",
        "PNDE",
        "TNDE",
        "PNIE",
        "TNIE",
        "CDE",
        "PropMediated_PNIE",
        "PropMediated_TNIE",
        "PropMediated_Avg",
    ];
    let effects: Vec<EffectEstimate> = eff_names
        .iter()
        .enumerate()
        .map(|(i, &nm)| {
            let val = eff_vals[i];
            if val.is_nan() {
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
                let se = v_eff[i * 9 + i].max(0.0).sqrt();
                EffectEstimate::from_est_se(nm, val, se, z_crit)
            }
        })
        .collect();

    // Ratio-scale effects for binary / count / survival probability outcomes
    let mut ratio_effects = Vec::new();
    let supports_rr = cfg.outcome_family.is_binary()
        || cfg.outcome_family == OutcomeFamily::Poisson
        || (cfg.outcome_family.is_survival() && cfg.survival_target != SurvivalTarget::LogHazard);
    if supports_rr
        && pom_means[0] > 1e-12
        && pom_means[1] > 1e-12
        && pom_means[2] > 1e-12
        && pom_means[3] > 1e-12
    {
        // RR_TE = Y11/Y00, RR_PNDE = Y10/Y00, RR_TNIE = Y11/Y10
        let rr_specs = [
            ("RR_TE", 3usize, 0usize),
            ("RR_PNDE", 1, 0),
            ("RR_TNIE", 3, 1),
            ("RR_PNIE", 2, 0),
        ];
        for &(nm, num_i, den_i) in &rr_specs {
            let log_rr = (pom_means[num_i] / pom_means[den_i]).ln();
            let mut g = [0.0; 6];
            g[num_i] = 1.0 / pom_means[num_i];
            g[den_i] = -1.0 / pom_means[den_i];
            let var_log = crate::linalg::quad_form(&g, &v_pom, 6)?;
            let se_log = var_log.max(0.0).sqrt();
            let rr = log_rr.exp();
            let se_rr = rr * se_log;
            let z = if se_log > 0.0 { log_rr / se_log } else { 0.0 };
            let p_val = if se_log > 0.0 {
                crate::special::two_sided_z_pvalue(z)
            } else {
                f64::NAN
            };
            ratio_effects.push(EffectEstimate {
                name: nm.to_string(),
                estimate: rr,
                std_error: se_rr,
                z_stat: z,
                p_value: p_val,
                ci_low: (log_rr - z_crit * se_log).exp(),
                ci_high: (log_rr + z_crit * se_log).exp(),
            });
        }
    }
    if cfg.outcome_family.is_binary()
        && pom_means[0] > 1e-12
        && pom_means[0] < 1.0 - 1e-12
        && pom_means[1] > 1e-12
        && pom_means[1] < 1.0 - 1e-12
        && pom_means[2] > 1e-12
        && pom_means[2] < 1.0 - 1e-12
        && pom_means[3] > 1e-12
        && pom_means[3] < 1.0 - 1e-12
    {
        let or_specs = [
            ("OR_TE", 3usize, 0usize),
            ("OR_PNDE", 1, 0),
            ("OR_TNIE", 3, 1),
            ("OR_PNIE", 2, 0),
        ];
        for &(nm, num_i, den_i) in &or_specs {
            let p_a = pom_means[num_i];
            let p_b = pom_means[den_i];
            let log_or = (p_a / (1.0 - p_a)).ln() - (p_b / (1.0 - p_b)).ln();
            let mut g = [0.0; 6];
            g[num_i] = 1.0 / (p_a * (1.0 - p_a));
            g[den_i] = -1.0 / (p_b * (1.0 - p_b));
            let var_log = crate::linalg::quad_form(&g, &v_pom, 6)?;
            let se_log = var_log.max(0.0).sqrt();
            let or_val = log_or.exp();
            let z = if se_log > 0.0 { log_or / se_log } else { 0.0 };
            let p_val = if se_log > 0.0 {
                crate::special::two_sided_z_pvalue(z)
            } else {
                f64::NAN
            };
            ratio_effects.push(EffectEstimate {
                name: nm.to_string(),
                estimate: or_val,
                std_error: or_val * se_log,
                z_stat: z,
                p_value: p_val,
                ci_low: (log_or - z_crit * se_log).exp(),
                ci_high: (log_or + z_crit * se_log).exp(),
            });
        }
    }

    let _ = (pnde, tnde, pnie, tnie);

    Ok(MediateResult {
        n_obs: n,
        n_clusters,
        outcome_family: cfg.outcome_family,
        mediator_family: cfg.mediator_family,
        vce_mode: cfg.vce_mode,
        potential_outcomes,
        effects,
        ratio_effects,
        mediator_beta: med.fit.beta,
        mediator_sigma2: med.fit.sigma2,
        mediator_r2: med.fit.r2,
        outcome_beta: outcome.beta().to_vec(),
        outcome_aux: outcome.aux_param(),
        threads_used: threads,
    })
}

/// Fits `M1`, `M2`, and `Y` models for dual-mediator (`Parallel` or `Sequential`) datasets.
fn fit_dual_models(
    data: &MultipleMediationDataset,
    cfg: &MultipleMediateConfig,
) -> Result<(
    crate::glm::GlmFit,
    crate::glm::GlmFit,
    FittedOutcome,
    usize,
    usize,
)> {
    let n = data.y.len();
    let dm1 = build_mediator_design(&data.t, &data.x, n, data.p_x);
    let p_m1 = 2 + data.p_x;
    let mut m1_fit = fit_glm(
        mediator_to_glm(cfg.m1_family),
        &dm1,
        n,
        p_m1,
        &data.m1,
        data.weights.as_deref(),
        None,
    )?;

    if cfg.vce_mode.leverage() {
        crate::vce::adjust(
            cfg.vce_mode,
            &mut m1_fit,
            &dm1,
            data.weights.as_deref(),
            data.clusters.as_deref(),
        )?;
    }
    let (dm2, p_m2) = match cfg.pathway {
        MultiplePathway::Parallel => (dm1, p_m1),
        MultiplePathway::Sequential => {
            let pm2 = 3 + usize::from(cfg.interaction_m2_tm1) + data.p_x;
            let mut d = vec![0.0; n * pm2];
            for i in 0..n {
                let row = &mut d[i * pm2..(i + 1) * pm2];
                row[0] = 1.0;
                row[1] = data.t[i];
                row[2] = data.m1[i];
                let off = if cfg.interaction_m2_tm1 {
                    row[3] = data.t[i] * data.m1[i];
                    4
                } else {
                    3
                };
                if data.p_x > 0 {
                    row[off..].copy_from_slice(&data.x[i * data.p_x..(i + 1) * data.p_x]);
                }
            }
            (d, pm2)
        }
    };
    let mut m2_fit = fit_glm(
        mediator_to_glm(cfg.m2_family),
        &dm2,
        n,
        p_m2,
        &data.m2,
        data.weights.as_deref(),
        None,
    )?;

    let p_y =
        4 + usize::from(cfg.interaction_tm) * 2 + usize::from(cfg.interaction_m1m2) + data.p_x;
    let mut dy = vec![0.0; n * p_y];
    for i in 0..n {
        let row = &mut dy[i * p_y..(i + 1) * p_y];
        row[0] = 1.0;
        row[1] = data.t[i];
        row[2] = data.m1[i];
        row[3] = data.m2[i];
        let mut off = 4;
        if cfg.interaction_tm {
            row[off] = data.t[i] * data.m1[i];
            row[off + 1] = data.t[i] * data.m2[i];
            off += 2;
        }
        if cfg.interaction_m1m2 {
            row[off] = data.m1[i] * data.m2[i];
            off += 1;
        }
        if data.p_x > 0 {
            row[off..].copy_from_slice(&data.x[i * data.p_x..(i + 1) * data.p_x]);
        }
    }
    let mut outcome = match outcome_kind(cfg.outcome_family) {
        Ok(gk) => FittedOutcome::Glm(fit_glm(
            gk,
            &dy,
            n,
            p_y,
            &data.y,
            data.weights.as_deref(),
            None,
        )?),
        Err(sk) => {
            let unit_ev: Vec<f64>;
            let ev = match data.event.as_deref() {
                Some(e) => e,
                None => {
                    unit_ev = vec![1.0; n];
                    &unit_ev
                }
            };
            FittedOutcome::Survival(fit_survival(
                sk,
                &dy,
                n,
                p_y,
                &data.y,
                ev,
                data.weights.as_deref(),
                cfg.cox_ties,
            )?)
        }
    };

    if cfg.vce_mode.leverage() {
        crate::vce::adjust(
            cfg.vce_mode,
            &mut m2_fit,
            &dm2,
            data.weights.as_deref(),
            data.clusters.as_deref(),
        )?;
        if let FittedOutcome::Glm(fit) = &mut outcome {
            crate::vce::adjust(
                cfg.vce_mode,
                fit,
                &dy,
                data.weights.as_deref(),
                data.clusters.as_deref(),
            )?;
        }
    }
    Ok((m1_fit, m2_fit, outcome, p_m1, p_m2))
}

#[allow(clippy::too_many_arguments)]
fn eval_dual_poms_parallel(
    data: &MultipleMediationDataset,
    cfg: &MultipleMediateConfig,
    w_norm: &[f64],
    th: &[f64],
    p_m1: usize,
    p_m2: usize,
    has_sig1: bool,
    has_sig2: bool,
    beta_y_len: usize,
    has_aux: bool,
    cox_ref: Option<&crate::survival::SurvivalFit>,
    surv_horizon: f64,
    threads: usize,
    need_obs: bool,
) -> ([f64; 8], Vec<f64>) {
    let n = data.y.len();
    let k_m1 = p_m1 + usize::from(has_sig1);
    let k_m2 = p_m2 + usize::from(has_sig2);
    let a1 = &th[..p_m1];
    let s1 = if has_sig1 { th[p_m1] } else { 0.0 };
    let a2 = &th[k_m1..k_m1 + p_m2];
    let s2 = if has_sig2 { th[k_m1 + p_m2] } else { 0.0 };
    let by = &th[k_m1 + k_m2..k_m1 + k_m2 + beta_y_len];
    let ay = if has_aux { th[th.len() - 1] } else { 0.0 };

    let mut obs_buf = if need_obs {
        vec![0.0; n * 8]
    } else {
        Vec::new()
    };

    let compute_range = |start: usize, end: usize, mut out_slice: Option<&mut [f64]>| -> [f64; 8] {
        let mut sums = [0.0; 8];
        for (i, &wi) in w_norm.iter().enumerate().take(end).skip(start) {
            let xc = &data.x[i * data.p_x..(i + 1) * data.p_x];
            let vals = match cfg.pathway {
                MultiplePathway::Parallel => [
                    eval_dual_parallel_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t0,
                        cfg.t0,
                        cfg.t0,
                        xc,
                    ),
                    eval_dual_parallel_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t1,
                        cfg.t0,
                        cfg.t0,
                        xc,
                    ),
                    eval_dual_parallel_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t0,
                        cfg.t1,
                        cfg.t0,
                        xc,
                    ),
                    eval_dual_parallel_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t0,
                        cfg.t0,
                        cfg.t1,
                        xc,
                    ),
                    eval_dual_parallel_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t0,
                        cfg.t1,
                        cfg.t1,
                        xc,
                    ),
                    eval_dual_parallel_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t1,
                        cfg.t1,
                        cfg.t1,
                        xc,
                    ),
                    eval_dual_outcome_point(
                        cfg.outcome_family,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t1,
                        cfg.m1_control,
                        cfg.m2_control,
                        xc,
                    ),
                    eval_dual_outcome_point(
                        cfg.outcome_family,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t0,
                        cfg.m1_control,
                        cfg.m2_control,
                        xc,
                    ),
                ],
                MultiplePathway::Sequential => [
                    eval_dual_sequential_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        cfg.interaction_m2_tm1,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t0,
                        cfg.t0,
                        cfg.t0,
                        cfg.t0,
                        true,
                        xc,
                    ),
                    eval_dual_sequential_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        cfg.interaction_m2_tm1,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t1,
                        cfg.t0,
                        cfg.t0,
                        cfg.t0,
                        true,
                        xc,
                    ),
                    eval_dual_sequential_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        cfg.interaction_m2_tm1,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t1,
                        cfg.t1,
                        cfg.t0,
                        cfg.t1,
                        true,
                        xc,
                    ),
                    eval_dual_sequential_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        cfg.interaction_m2_tm1,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t1,
                        cfg.t1,
                        cfg.t0,
                        cfg.t0,
                        false,
                        xc,
                    ),
                    eval_dual_sequential_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        cfg.interaction_m2_tm1,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t1,
                        cfg.t0,
                        cfg.t1,
                        cfg.t0,
                        true,
                        xc,
                    ),
                    eval_dual_sequential_obs(
                        cfg.outcome_family,
                        cfg.m1_family,
                        cfg.m2_family,
                        a1,
                        s1,
                        a2,
                        s2,
                        cfg.interaction_m2_tm1,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t1,
                        cfg.t1,
                        cfg.t1,
                        cfg.t1,
                        true,
                        xc,
                    ),
                    eval_dual_outcome_point(
                        cfg.outcome_family,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t1,
                        cfg.m1_control,
                        cfg.m2_control,
                        xc,
                    ),
                    eval_dual_outcome_point(
                        cfg.outcome_family,
                        by,
                        ay,
                        cox_ref,
                        cfg.survival_target,
                        surv_horizon,
                        cfg.interaction_tm,
                        cfg.interaction_m1m2,
                        cfg.t0,
                        cfg.m1_control,
                        cfg.m2_control,
                        xc,
                    ),
                ],
            };
            for k in 0..8 {
                sums[k] += wi * vals[k];
            }
            if let Some(ref mut buf) = out_slice {
                let loc = (i - start) * 8;
                buf[loc..loc + 8].copy_from_slice(&vals);
            }
        }
        sums
    };

    if threads > 1 && n >= 1024 {
        let n_chunks = threads.min(n / 256).max(1);
        let chunk_obs = n.div_ceil(n_chunks);
        let mut partial_sums = vec![[0.0; 8]; n_chunks];
        if need_obs {
            std::thread::scope(|scope| {
                let mut rem = obs_buf.as_mut_slice();
                let mut start = 0;
                for (c_idx, psum) in partial_sums.iter_mut().enumerate() {
                    let end = if c_idx + 1 == n_chunks {
                        n
                    } else {
                        (start + chunk_obs).min(n)
                    };
                    let len = (end - start) * 8;
                    let (head, tail) = rem.split_at_mut(len);
                    rem = tail;
                    scope.spawn(move || {
                        *psum = compute_range(start, end, Some(head));
                    });
                    start = end;
                }
            });
        } else {
            std::thread::scope(|scope| {
                let mut start = 0;
                for (c_idx, psum) in partial_sums.iter_mut().enumerate() {
                    let end = if c_idx + 1 == n_chunks {
                        n
                    } else {
                        (start + chunk_obs).min(n)
                    };
                    scope.spawn(move || {
                        *psum = compute_range(start, end, None);
                    });
                    start = end;
                }
            });
        }
        let mut totals = [0.0; 8];
        for ps in partial_sums {
            for k in 0..8 {
                totals[k] += ps[k];
            }
        }
        (totals, obs_buf)
    } else {
        let totals = compute_range(
            0,
            n,
            if need_obs {
                Some(obs_buf.as_mut_slice())
            } else {
                None
            },
        );
        (totals, obs_buf)
    }
}

/// Estimates Stata 19 `mediate multiple` dual-mediator effects (`Parallel` or `Sequential`).
pub fn estimate_multiple_mediate(
    data: &MultipleMediationDataset,
    cfg: &MultipleMediateConfig,
) -> Result<MultipleMediateResult> {
    let n = data.validate(cfg.outcome_family, cfg.m1_family, cfg.m2_family)?;
    let z_crit = validate_common_config(
        cfg.t0,
        cfg.t1,
        cfg.conf_level,
        cfg.vce_mode,
        cfg.bootstrap_reps,
    )?;
    let threads = resolve_threads(cfg.threads);

    let w_sum: f64 = match data.weights.as_deref() {
        Some(w) => w.iter().sum(),
        None => n as f64,
    };
    let w_norm: Vec<f64> = match data.weights.as_deref() {
        Some(w) => w.iter().map(|&wi| wi / w_sum).collect(),
        None => vec![1.0 / (n as f64); n],
    };

    cfg.vce_mode.check(
        n,
        data.clusters.as_deref(),
        cfg.outcome_family == OutcomeFamily::Linear
            && cfg.m1_family == MediatorFamily::Linear
            && cfg.m2_family == MediatorFamily::Linear,
    )?;
    if !cfg.m1_control.is_finite() || !cfg.m2_control.is_finite() {
        return Err(MediateError::InvalidInput("nonfinite control".into()));
    }
    let (m1_fit, m2_fit, outcome, p_m1, p_m2) = fit_dual_models(data, cfg)?;
    let surv_horizon = resolve_survival_horizon(&outcome, &data.y, cfg.survival_horizon)?;
    let cox_ref = match &outcome {
        FittedOutcome::Survival(sf) if sf.kind == crate::survival::SurvivalKind::CoxPh => Some(sf),
        _ => None,
    };

    let has_sig1 = cfg.m1_family == MediatorFamily::Linear;
    let has_sig2 = cfg.m2_family == MediatorFamily::Linear;
    let k_m1 = p_m1 + usize::from(has_sig1);
    let k_m2 = p_m2 + usize::from(has_sig2);
    let k_y = outcome.k_params();
    let beta_y_len = outcome.beta().len();
    let has_aux = outcome.aux_param().is_some();
    let k_tot = k_m1 + k_m2 + k_y;

    let mut theta = Vec::with_capacity(k_tot);
    theta.extend_from_slice(&m1_fit.beta);
    if has_sig1 {
        theta.push(m1_fit.sigma2.sqrt());
    }
    theta.extend_from_slice(&m2_fit.beta);
    if has_sig2 {
        theta.push(m2_fit.sigma2.sqrt());
    }
    theta.extend_from_slice(outcome.beta());
    if let Some(aux) = outcome.aux_param() {
        theta.push(aux);
    }

    let need_obs = cfg.vce_mode.uses_scores();
    let (pom_means, obs_poms) = eval_dual_poms_parallel(
        data,
        cfg,
        &w_norm,
        &theta,
        p_m1,
        p_m2,
        has_sig1,
        has_sig2,
        beta_y_len,
        has_aux,
        cox_ref,
        surv_horizon,
        threads,
        need_obs,
    );

    // Jacobian 8 x k_tot (needed for InfluenceFunction and DeltaMethod)
    if pom_means.iter().any(|v| !v.is_finite()) {
        return Err(MediateError::NumericalError(
            "nonfinite potential outcome".into(),
        ));
    }
    let mut j_pom = vec![0.0; 8 * k_tot];
    if cfg.vce_mode != VceMode::Bootstrap {
        let mut th_p = theta.clone();
        let mut th_m = theta.clone();
        for col in 0..k_tot {
            let h = 1e-6 * (1.0 + theta[col].abs());
            th_p[col] = theta[col] + h;
            th_m[col] = theta[col] - h;
            if ((has_sig1 && col == p_m1) || (has_sig2 && col == k_m1 + p_m2)) && th_m[col] <= 1e-9
            {
                th_m[col] = (theta[col] * 0.5).max(1e-9);
            }
            let step = th_p[col] - th_m[col];
            let (vp, _) = eval_dual_poms_parallel(
                data,
                cfg,
                &w_norm,
                &th_p,
                p_m1,
                p_m2,
                has_sig1,
                has_sig2,
                beta_y_len,
                has_aux,
                cox_ref,
                surv_horizon,
                threads,
                false,
            );
            let (vm, _) = eval_dual_poms_parallel(
                data,
                cfg,
                &w_norm,
                &th_m,
                p_m1,
                p_m2,
                has_sig1,
                has_sig2,
                beta_y_len,
                has_aux,
                cox_ref,
                surv_horizon,
                threads,
                false,
            );
            for r in 0..8 {
                j_pom[r * k_tot + col] = (vp[r] - vm[r]) / step;
            }
            th_p[col] = theta[col];
            th_m[col] = theta[col];
        }
    }

    crate::vce::finite(&j_pom)?;
    let v_pom = match cfg.vce_mode {
        mode if mode.uses_scores() => {
            let mut if_pom = vec![0.0; n * 8];
            let inv_w_sum = 1.0 / w_sum;
            let sig1_std = m1_fit.sigma2.sqrt().max(1e-12);
            let sig2_std = m2_fit.sigma2.sqrt().max(1e-12);

            let mut if_th = vec![0.; k_tot];
            let s1 = mode.score_scale(n, p_m1);
            let s2 = mode.score_scale(n, p_m2);
            let sy = mode.score_scale(n, k_y);
            for i in 0..n {
                matvec(
                    &m1_fit.bread_inv,
                    &m1_fit.scores[i * p_m1..(i + 1) * p_m1],
                    &mut if_th[..p_m1],
                    s1,
                );
                matvec(
                    &m2_fit.bread_inv,
                    &m2_fit.scores[i * p_m2..(i + 1) * p_m2],
                    &mut if_th[k_m1..k_m1 + p_m2],
                    s2,
                );
                matvec(
                    outcome.bread_inv(),
                    &outcome.scores()[i * k_y..(i + 1) * k_y],
                    &mut if_th[k_m1 + k_m2..],
                    sy,
                );
                let wi = data.weights.as_deref().map_or(1., |w| w[i]);
                if has_sig1 {
                    let r = data.m1[i] - m1_fit.mu[i];
                    if_th[p_m1] = s1 * n as f64 / (n - p_m1) as f64
                        * wi
                        * (r * r - m1_fit.sigma2_mle)
                        * inv_w_sum
                        / (2. * sig1_std);
                }
                if has_sig2 {
                    let r = data.m2[i] - m2_fit.mu[i];
                    if_th[k_m1 + p_m2] = s2 * n as f64 / (n - p_m2) as f64
                        * wi
                        * (r * r - m2_fit.sigma2_mle)
                        * inv_w_sum
                        / (2. * sig2_std);
                }
                let wi_n = w_norm[i];
                let g_i = &obs_poms[i * 8..(i + 1) * 8];
                let dst = &mut if_pom[i * 8..(i + 1) * 8];
                for r in 0..8 {
                    dst[r] = wi_n * (g_i[r] - pom_means[r])
                        + dot(&j_pom[r * k_tot..(r + 1) * k_tot], &if_th);
                }
            }
            covariance_from_influence(&if_pom, n, 8, data.clusters.as_deref(), mode).0
        }
        VceMode::DeltaMethod => {
            let mut v_th = vec![0.0; k_tot * k_tot];
            let v1 = if cfg.robust_se {
                &m1_fit.vce_robust
            } else {
                &m1_fit.bread_inv
            };
            let s1_scale = if !cfg.robust_se && cfg.m1_family == MediatorFamily::Linear {
                m1_fit.sigma2
            } else {
                1.0
            };
            for r in 0..p_m1 {
                for c in 0..p_m1 {
                    v_th[r * k_tot + c] = s1_scale * v1[r * p_m1 + c];
                }
            }
            if has_sig1 {
                v_th[p_m1 * k_tot + p_m1] = m1_fit.sigma2 / (2.0 * ((n - p_m1) as f64));
            }
            let v2 = if cfg.robust_se {
                &m2_fit.vce_robust
            } else {
                &m2_fit.bread_inv
            };
            let s2_scale = if !cfg.robust_se && cfg.m2_family == MediatorFamily::Linear {
                m2_fit.sigma2
            } else {
                1.0
            };
            for r in 0..p_m2 {
                for c in 0..p_m2 {
                    v_th[(k_m1 + r) * k_tot + (k_m1 + c)] = s2_scale * v2[r * p_m2 + c];
                }
            }
            if has_sig2 {
                v_th[(k_m1 + p_m2) * k_tot + (k_m1 + p_m2)] =
                    m2_fit.sigma2 / (2.0 * ((n - p_m2) as f64));
            }
            let vy = if cfg.robust_se {
                outcome.vce_robust()
            } else {
                outcome.bread_inv()
            };
            let sy_scale = if !cfg.robust_se && cfg.outcome_family == OutcomeFamily::Linear {
                if let FittedOutcome::Glm(ref g) = outcome {
                    g.sigma2
                } else {
                    1.0
                }
            } else {
                1.0
            };
            for r in 0..k_y {
                for c in 0..k_y {
                    v_th[(k_m1 + k_m2 + r) * k_tot + (k_m1 + k_m2 + c)] =
                        sy_scale * vy[r * k_y + c];
                }
            }
            sandwich_aba_t(&j_pom, 8, k_tot, &v_th)?
        }
        _ => {
            let cluster_groups = group_cluster_indices(data.clusters.as_deref());
            let reps = cfg.bootstrap_reps;
            let n_workers = threads.min(reps).max(1);
            let chunk_sz = reps.div_ceil(n_workers);
            let mut rep_poms: Vec<[f64; 8]> = vec![[f64::NAN; 8]; reps];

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
                            let mut bm1 = Vec::with_capacity(nb);
                            let mut bm2 = Vec::with_capacity(nb);
                            let mut bt = Vec::with_capacity(nb);
                            let mut bx = Vec::with_capacity(nb * data.p_x);
                            let mut bev = data.event.as_ref().map(|_| Vec::with_capacity(nb));
                            let mut bw = data.weights.as_ref().map(|_| Vec::with_capacity(nb));
                            for &idx in &idxs {
                                by.push(data.y[idx]);
                                bm1.push(data.m1[idx]);
                                bm2.push(data.m2[idx]);
                                bt.push(data.t[idx]);
                                bx.extend_from_slice(&data.x[idx * data.p_x..(idx + 1) * data.p_x]);
                                if let (Some(ref mut d), Some(ref s)) = (&mut bev, &data.event) {
                                    d.push(s[idx]);
                                }
                                if let (Some(ref mut d), Some(ref s)) = (&mut bw, &data.weights) {
                                    d.push(s[idx]);
                                }
                            }
                            let bdata = MultipleMediationDataset {
                                y: by,
                                event: bev,
                                m1: bm1,
                                m2: bm2,
                                t: bt,
                                x: bx,
                                p_x: data.p_x,
                                weights: bw,
                                clusters: None,
                            };
                            if let Ok((bm1_fit, bm2_fit, bout, bpm1, bpm2)) =
                                fit_dual_models(&bdata, cfg)
                            {
                                let bw_sum: f64 = match bdata.weights.as_deref() {
                                    Some(w) => w.iter().sum(),
                                    None => nb as f64,
                                };
                                let bw_norm: Vec<f64> = match bdata.weights.as_deref() {
                                    Some(w) => w.iter().map(|&wi| wi / bw_sum).collect(),
                                    None => vec![1.0 / (nb as f64); nb],
                                };
                                let bcox = match &bout {
                                    FittedOutcome::Survival(sf)
                                        if sf.kind == crate::survival::SurvivalKind::CoxPh =>
                                    {
                                        Some(sf)
                                    }
                                    _ => None,
                                };
                                let b_beta_len = bout.beta().len();
                                let b_has_aux = bout.aux_param().is_some();
                                let mut b_th = Vec::with_capacity(k_tot);
                                b_th.extend_from_slice(&bm1_fit.beta);
                                if has_sig1 {
                                    b_th.push(bm1_fit.sigma2.sqrt());
                                }
                                b_th.extend_from_slice(&bm2_fit.beta);
                                if has_sig2 {
                                    b_th.push(bm2_fit.sigma2.sqrt());
                                }
                                b_th.extend_from_slice(bout.beta());
                                if let Some(aux) = bout.aux_param() {
                                    b_th.push(aux);
                                }
                                let (bp, _) = eval_dual_poms_parallel(
                                    &bdata,
                                    cfg,
                                    &bw_norm,
                                    &b_th,
                                    bpm1,
                                    bpm2,
                                    has_sig1,
                                    has_sig2,
                                    b_beta_len,
                                    b_has_aux,
                                    bcox,
                                    surv_horizon,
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

            let valid: Vec<[f64; 8]> = rep_poms
                .into_iter()
                .filter(|r| r.iter().all(|v| v.is_finite()))
                .collect();
            if valid.len() < 2 || valid.len() * 10 < reps * 9 {
                return Err(MediateError::ConvergenceFailure(
                    "too few successful bootstrap replicates in mediate multiple".to_string(),
                ));
            }
            let r_cnt = valid.len() as f64;
            let mut mean_r = [0.0; 8];
            for r in &valid {
                for j in 0..8 {
                    mean_r[j] += r[j] / r_cnt;
                }
            }
            let mut cov = vec![0.0; 64];
            for r in &valid {
                for j in 0..8 {
                    for k in j..8 {
                        cov[j * 8 + k] += (r[j] - mean_r[j]) * (r[k] - mean_r[k]) / (r_cnt - 1.0);
                    }
                }
            }
            for j in 0..8 {
                for k in 0..j {
                    cov[j * 8 + k] = cov[k * 8 + j];
                }
            }
            cov
        }
    };

    crate::vce::finite(&v_pom)?;
    // Derive pathway effects from the 8 POMs
    let (eff_names, eff_vals, j_eff) = match cfg.pathway {
        MultiplePathway::Parallel => {
            let te = pom_means[5] - pom_means[0];
            let nde = pom_means[1] - pom_means[0];
            let nie_m1 = pom_means[2] - pom_means[0];
            let nie_m2 = pom_means[3] - pom_means[0];
            let nie_joint = pom_means[4] - pom_means[0];
            let cde = pom_means[6] - pom_means[7];
            let denom = if te.abs() > 1e-12 { te } else { f64::NAN };
            let pm1 = nie_m1 / denom;
            let pm2 = nie_m2 / denom;
            let pm_j = nie_joint / denom;

            let mut j = vec![0.0; 9 * 8];
            j[5] = 1.0;
            j[0] = -1.0;
            j[8 + 1] = 1.0;
            j[8] = -1.0;
            j[2 * 8 + 2] = 1.0;
            j[2 * 8] = -1.0;
            j[3 * 8 + 3] = 1.0;
            j[3 * 8] = -1.0;
            j[4 * 8 + 4] = 1.0;
            j[4 * 8] = -1.0;
            j[5 * 8 + 6] = 1.0;
            j[5 * 8 + 7] = -1.0;
            if te.abs() > 1e-12 {
                let it = 1.0 / te;
                let it2 = it * it;
                // pm1 = (Y2 - Y0)/(Y5 - Y0)
                j[6 * 8] = (-te + nie_m1) * it2;
                j[6 * 8 + 2] = it;
                j[6 * 8 + 5] = -nie_m1 * it2;
                // pm2 = (Y3 - Y0)/(Y5 - Y0)
                j[7 * 8] = (-te + nie_m2) * it2;
                j[7 * 8 + 3] = it;
                j[7 * 8 + 5] = -nie_m2 * it2;
                // pm_j = (Y4 - Y0)/(Y5 - Y0)
                j[8 * 8] = (-te + nie_joint) * it2;
                j[8 * 8 + 4] = it;
                j[8 * 8 + 5] = -nie_joint * it2;
            }
            (
                vec![
                    "TE",
                    "NDE",
                    "NIE_M1",
                    "NIE_M2",
                    "NIE_joint",
                    "CDE",
                    "PropMediated_M1",
                    "PropMediated_M2",
                    "PropMediated_joint",
                ],
                vec![te, nde, nie_m1, nie_m2, nie_joint, cde, pm1, pm2, pm_j],
                j,
            )
        }
        MultiplePathway::Sequential => {
            // Sequential decomposition:
            //   TE = Y(1, M1(1), M2(1, M1(1))) - Y(0, M1(0), M2(0, M1(0))) = [5] - [0]
            //   PDE = Y(1, M1(0), M2(0, M1(0))) - Y(0, M1(0), M2(0, M1(0))) = [1] - [0]
            //   NIE_M1_total (T->M1->Y + T->M1->M2->Y) = [2] - [1]
            //   NIE_M1_direct (T->M1->Y only) = [3] - [1]
            //   NIE_M1_seq_M2 (T->M1->M2->Y) = [2] - [3]
            //   NIE_M2_direct (T->M2->Y) = [5] - [2]
            //   NIE_joint = [5] - [1]
            //   CDE = [6] - [7]
            let te = pom_means[5] - pom_means[0];
            let pde = pom_means[1] - pom_means[0];
            let nie_m1_tot = pom_means[2] - pom_means[1];
            let nie_m1_dir = pom_means[3] - pom_means[1];
            let nie_m1_seq_m2 = pom_means[2] - pom_means[3];
            let nie_m2_dir = pom_means[5] - pom_means[2];
            let nie_joint = pom_means[5] - pom_means[1];
            let cde = pom_means[6] - pom_means[7];
            let denom = if te.abs() > 1e-12 { te } else { f64::NAN };
            let pm_joint = nie_joint / denom;

            let mut j = vec![0.0; 9 * 8];
            j[5] = 1.0;
            j[0] = -1.0;
            j[8 + 1] = 1.0;
            j[8] = -1.0;
            j[2 * 8 + 2] = 1.0;
            j[2 * 8 + 1] = -1.0;
            j[3 * 8 + 3] = 1.0;
            j[3 * 8 + 1] = -1.0;
            j[4 * 8 + 2] = 1.0;
            j[4 * 8 + 3] = -1.0;
            j[5 * 8 + 5] = 1.0;
            j[5 * 8 + 2] = -1.0;
            j[6 * 8 + 5] = 1.0;
            j[6 * 8 + 1] = -1.0;
            j[7 * 8 + 6] = 1.0;
            j[7 * 8 + 7] = -1.0;
            if te.abs() > 1e-12 {
                let it = 1.0 / te;
                let it2 = it * it;
                // pm_joint = (Y5 - Y1) / (Y5 - Y0)
                j[8 * 8] = nie_joint * it2;
                j[8 * 8 + 1] = -it;
                j[8 * 8 + 5] = (te - nie_joint) * it2;
            }
            (
                vec![
                    "TE",
                    "PDE",
                    "NIE_M1_total",
                    "NIE_M1_direct",
                    "NIE_M1_seq_M2",
                    "NIE_M2_direct",
                    "NIE_joint",
                    "CDE",
                    "PropMediated_joint",
                ],
                vec![
                    te,
                    pde,
                    nie_m1_tot,
                    nie_m1_dir,
                    nie_m1_seq_m2,
                    nie_m2_dir,
                    nie_joint,
                    cde,
                    pm_joint,
                ],
                j,
            )
        }
    };

    let v_eff = sandwich_aba_t(&j_eff, 9, 8, &v_pom)?;
    let pom_labels = match cfg.pathway {
        MultiplePathway::Parallel => [
            "Y(0,M1(0),M2(0))",
            "Y(1,M1(0),M2(0))",
            "Y(0,M1(1),M2(0))",
            "Y(0,M1(0),M2(1))",
            "Y(0,M1(1),M2(1))",
            "Y(1,M1(1),M2(1))",
            "Y(1,m1*,m2*)",
            "Y(0,m1*,m2*)",
        ],
        MultiplePathway::Sequential => [
            "Y(0,M1(0),M2(0,M1(0)))",
            "Y(1,M1(0),M2(0,M1(0)))",
            "Y(1,M1(1),M2(0,M1(1)))",
            "Y(1,M1(1),M2(0,M1(0)))",
            "Y(1,M1(0),M2(1,M1(0)))",
            "Y(1,M1(1),M2(1,M1(1)))",
            "Y(1,m1*,m2*)",
            "Y(0,m1*,m2*)",
        ],
    };

    let potential_outcomes = pom_labels
        .iter()
        .enumerate()
        .map(|(i, &nm)| {
            EffectEstimate::from_est_se(nm, pom_means[i], v_pom[i * 8 + i].max(0.0).sqrt(), z_crit)
        })
        .collect();
    let effects = eff_names
        .iter()
        .enumerate()
        .map(|(i, &nm)| {
            if eff_vals[i].is_nan() {
                EffectEstimate {
                    name: (*nm).to_string(),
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
                    eff_vals[i],
                    v_eff[i * 9 + i].max(0.0).sqrt(),
                    z_crit,
                )
            }
        })
        .collect();

    Ok(MultipleMediateResult {
        n_obs: n,
        pathway: cfg.pathway,
        vce_mode: cfg.vce_mode,
        potential_outcomes,
        effects,
        m1_beta: m1_fit.beta,
        m2_beta: m2_fit.beta,
        outcome_beta: outcome.beta().to_vec(),
        threads_used: threads,
    })
}

/// Estimates Imai-Keele-Tingley (2010) quasi-Bayesian Monte Carlo mediation (`medeff`).
pub fn estimate_medeff(data: &MediationDataset, cfg: &MedeffConfig) -> Result<MedeffResult> {
    let n = data.validate(cfg.base.outcome_family, cfg.base.mediator_family)?;
    if cfg.sims < 10 {
        return Err(MediateError::InvalidInput(
            "medeff sims must be >= 10".to_string(),
        ));
    }
    let _ = validate_common_config(
        cfg.base.t0,
        cfg.base.t1,
        cfg.base.conf_level,
        VceMode::DeltaMethod,
        200,
    )?;
    let threads = resolve_threads(cfg.base.threads);
    let (med, outcome) = fit_single_mediator_and_outcome(
        data,
        cfg.base.outcome_family,
        cfg.base.mediator_family,
        cfg.base.interaction,
        cfg.base.cox_ties,
    )?;
    let surv_horizon = resolve_survival_horizon(&outcome, &data.y, cfg.base.survival_horizon)?;
    let cox_ref = match &outcome {
        FittedOutcome::Survival(sf) if sf.kind == crate::survival::SurvivalKind::CoxPh => Some(sf),
        _ => None,
    };

    let w_sum: f64 = match data.weights.as_deref() {
        Some(w) => w.iter().sum(),
        None => n as f64,
    };
    let w_norm: Vec<f64> = match data.weights.as_deref() {
        Some(w) => w.iter().map(|&wi| wi / w_sum).collect(),
        None => vec![1.0 / (n as f64); n],
    };

    let v_m_mat = if cfg.base.robust_se {
        med.fit.vce_robust.clone()
    } else if cfg.base.mediator_family == MediatorFamily::Linear {
        med.fit
            .bread_inv
            .iter()
            .map(|&v| v * med.fit.sigma2)
            .collect()
    } else {
        med.fit.bread_inv.clone()
    };
    let chol_m = cholesky(&v_m_mat, med.fit.p)?;

    let k_y = outcome.k_params();
    let v_y_mat = if cfg.base.robust_se {
        outcome.vce_robust().to_vec()
    } else if cfg.base.outcome_family == OutcomeFamily::Linear {
        if let FittedOutcome::Glm(ref g) = outcome {
            outcome.bread_inv().iter().map(|&v| v * g.sigma2).collect()
        } else {
            outcome.bread_inv().to_vec()
        }
    } else {
        outcome.bread_inv().to_vec()
    };
    let chol_y = cholesky(&v_y_mat, k_y)?;

    // Parallel quasi-Bayesian draws across threads
    let sims = cfg.sims;
    let n_workers = threads.min(sims).max(1);
    let chunk_sz = sims.div_ceil(n_workers);
    let mut sim_rows: Vec<[f64; 8]> = vec![[0.0; 8]; sims];
    let p_m = med.fit.p;
    let beta_y_len = outcome.beta().len();
    let has_aux = outcome.aux_param().is_some();

    std::thread::scope(|scope| {
        let mut rem = sim_rows.as_mut_slice();
        let mut offset = 0usize;
        for _ in 0..n_workers {
            if rem.is_empty() {
                break;
            }
            let take = chunk_sz.min(rem.len());
            let (head, tail) = rem.split_at_mut(take);
            rem = tail;
            let med_ref = &med;
            let out_ref = &outcome;
            let chol_m_ref = &chol_m;
            let chol_y_ref = &chol_y;
            let w_norm_ref = &w_norm;

            scope.spawn(move || {
                let mut z_m = vec![0.0; p_m];
                let mut z_y = vec![0.0; k_y];
                let mut a_draw = vec![0.0; p_m];
                let mut y_draw = vec![0.0; k_y];

                for (local_i, slot) in head.iter_mut().enumerate() {
                    let s_idx = offset + local_i;
                    let mut rng = FastRng::from_seed(
                        cfg.base.seed ^ (s_idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93),
                    );
                    for v in &mut z_m {
                        *v = rng.next_normal();
                    }
                    for v in &mut z_y {
                        *v = rng.next_normal();
                    }
                    for r in 0..p_m {
                        let mut s = 0.0;
                        for c in 0..=r {
                            s += chol_m_ref[r * p_m + c] * z_m[c];
                        }
                        a_draw[r] = med_ref.fit.beta[r] + s;
                    }
                    for r in 0..k_y {
                        let mut s = 0.0;
                        for c in 0..=r {
                            s += chol_y_ref[r * k_y + c] * z_y[c];
                        }
                        let base_v = if r < beta_y_len {
                            out_ref.beta()[r]
                        } else {
                            out_ref.aux_param().unwrap_or(0.0)
                        };
                        y_draw[r] = base_v + s;
                    }
                    let sig_m = if cfg.base.mediator_family == MediatorFamily::Linear {
                        med_ref.fit.sigma2.sqrt()
                    } else {
                        0.0
                    };
                    let by_slice = &y_draw[..beta_y_len];
                    let aux_val = if has_aux { y_draw[beta_y_len] } else { 0.0 };

                    let (poms, _) = eval_single_poms(
                        &data.x,
                        n,
                        data.p_x,
                        w_norm_ref,
                        cfg.base.outcome_family,
                        cfg.base.mediator_family,
                        &a_draw,
                        sig_m,
                        by_slice,
                        aux_val,
                        cox_ref,
                        cfg.base.survival_target,
                        surv_horizon,
                        cfg.base.interaction,
                        cfg.base.t0,
                        cfg.base.t1,
                        cfg.base.m_control,
                        cfg.base.at_covariates.as_deref(),
                        1,
                        false,
                    );
                    let acme_ctrl = poms[2] - poms[0];
                    let acme_trt = poms[3] - poms[1];
                    let acme_avg = 0.5 * (acme_ctrl + acme_trt);
                    let ade_ctrl = poms[1] - poms[0];
                    let ade_trt = poms[3] - poms[2];
                    let ade_avg = 0.5 * (ade_ctrl + ade_trt);
                    let te = poms[3] - poms[0];
                    let pm_avg = if te.abs() > 1e-12 {
                        acme_avg / te
                    } else {
                        f64::NAN
                    };
                    *slot = [
                        acme_ctrl, acme_trt, acme_avg, ade_ctrl, ade_trt, ade_avg, te, pm_avg,
                    ];
                }
            });
            offset += take;
        }
    });

    let names = [
        "ACME_control",
        "ACME_treated",
        "ACME_avg",
        "ADE_control",
        "ADE_treated",
        "ADE_avg",
        "TE",
        "PropMediated_avg",
    ];
    let alpha_lo = 0.5 * (1.0 - cfg.base.conf_level);
    let alpha_hi = 1.0 - alpha_lo;
    let mut effects = Vec::with_capacity(8);

    for (j, &nm) in names.iter().enumerate() {
        let mut col: Vec<f64> = sim_rows
            .iter()
            .map(|r| r[j])
            .filter(|v| v.is_finite())
            .collect();
        if col.len() < 2 {
            effects.push(EffectEstimate {
                name: nm.to_string(),
                estimate: f64::NAN,
                std_error: f64::NAN,
                z_stat: f64::NAN,
                p_value: f64::NAN,
                ci_low: f64::NAN,
                ci_high: f64::NAN,
            });
            continue;
        }
        let m = col.len() as f64;
        let mean = col.iter().sum::<f64>() / m;
        let var = col.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (m - 1.0);
        let sd = var.max(0.0).sqrt();
        col.sort_by(|a, b| a.total_cmp(b));
        let lo_idx = ((alpha_lo * (col.len() - 1) as f64).round() as usize).min(col.len() - 1);
        let hi_idx = ((alpha_hi * (col.len() - 1) as f64).round() as usize).min(col.len() - 1);
        let z = if sd > 0.0 { mean / sd } else { 0.0 };
        let p_val = if sd > 0.0 {
            crate::special::two_sided_z_pvalue(z)
        } else {
            f64::NAN
        };
        effects.push(EffectEstimate {
            name: nm.to_string(),
            estimate: mean,
            std_error: sd,
            z_stat: z,
            p_value: p_val,
            ci_low: col[lo_idx],
            ci_high: col[hi_idx],
        });
    }

    Ok(MedeffResult {
        n_obs: n,
        sims,
        effects,
        threads_used: threads,
    })
}

/// Derivatives at the weighted covariate mean are exact for two linear models.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_jacobian(
    jac: &mut [f64],
    data: &MediationDataset,
    w: &[f64],
    at: Option<&[f64]>,
    alpha: &[f64],
    beta: &[f64],
    interaction: bool,
    t0: f64,
    t1: f64,
    control: f64,
) {
    let p = data.p_x;
    let mut x = vec![0.; p];
    if let Some(fixed) = at {
        x.copy_from_slice(fixed);
    } else if p > 0 {
        for (row, wi) in data.x.chunks_exact(p).zip(w) {
            for (a, b) in x.iter_mut().zip(row) {
                *a += b * wi;
            }
        }
    }
    let k = alpha.len() + 1;
    let m0 = alpha[0] + dot(&alpha[2..], &x);
    let terms = [
        (t0, Some(t0)),
        (t1, Some(t0)),
        (t0, Some(t1)),
        (t1, Some(t1)),
        (t1, None),
        (t0, None),
    ];
    for (row, (t, tm)) in jac.chunks_exact_mut(k + beta.len()).zip(terms) {
        let m = if let Some(a) = tm {
            let slope = beta[2] + if interaction { t * beta[3] } else { 0. };
            row[0] = slope;
            row[1] = slope * a;
            for (j, v) in x.iter().enumerate() {
                row[j + 2] = v * slope;
            }
            m0 + alpha[1] * a
        } else {
            control
        };
        row[k] = 1.;
        row[k + 1] = t;
        row[k + 2] = m;
        if interaction {
            row[k + 3] = t * m;
        }
        row[k + 3 + usize::from(interaction)..].copy_from_slice(&x);
    }
}
