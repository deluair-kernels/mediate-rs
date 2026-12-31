//! Outcome and mediator model family specifications, pathways, and common data types.

use crate::error::{MediateError, Result};

/// Supported outcome model families (`8` families; paired with `4` mediator families = `32` pairings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutcomeFamily {
    /// Gaussian linear regression (identity link).
    Linear,
    /// Binomial logistic regression (logit link).
    Logit,
    /// Binomial probit regression (probit link).
    Probit,
    /// Poisson count regression (log link, optional offset).
    Poisson,
    /// Parametric exponential survival model (PH / expected survival time & survival probability).
    Exponential,
    /// Parametric Weibull proportional-hazards survival model.
    WeibullPh,
    /// Parametric Weibull accelerated-failure-time survival model.
    WeibullAft,
    /// Semi-parametric Cox proportional hazards survival model (Breslow/Efron + Breslow baseline H0).
    CoxPh,
}

impl OutcomeFamily {
    /// Parses an outcome family string (case-insensitive).
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" | "ols" | "regress" | "gaussian" => Ok(Self::Linear),
            "logit" | "logistic" => Ok(Self::Logit),
            "probit" => Ok(Self::Probit),
            "poisson" => Ok(Self::Poisson),
            "exponential" | "exp" => Ok(Self::Exponential),
            "weibull" | "weibull_ph" | "weibullph" => Ok(Self::WeibullPh),
            "weibull_aft" | "weibullaft" => Ok(Self::WeibullAft),
            "cox" | "coxph" | "cox_ph" => Ok(Self::CoxPh),
            other => Err(MediateError::InvalidInput(format!(
                "unknown outcome family '{other}'"
            ))),
        }
    }

    /// Canonical string identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Logit => "logit",
            Self::Probit => "probit",
            Self::Poisson => "poisson",
            Self::Exponential => "exponential",
            Self::WeibullPh => "weibull_ph",
            Self::WeibullAft => "weibull_aft",
            Self::CoxPh => "cox_ph",
        }
    }

    /// Returns `true` if this outcome family is a right-censored survival model.
    #[inline]
    pub fn is_survival(&self) -> bool {
        matches!(
            self,
            Self::Exponential | Self::WeibullPh | Self::WeibullAft | Self::CoxPh
        )
    }

    /// Returns `true` if this outcome family expects binary `{0, 1}` outcomes.
    #[inline]
    pub fn is_binary(&self) -> bool {
        matches!(self, Self::Logit | Self::Probit)
    }
}

/// Supported mediator model families (`4` families).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediatorFamily {
    /// Gaussian linear regression (identity link).
    Linear,
    /// Binomial logistic regression (logit link).
    Logit,
    /// Binomial probit regression (probit link).
    Probit,
    /// Poisson count regression (log link).
    Poisson,
}

impl MediatorFamily {
    /// Parses a mediator family string (case-insensitive).
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" | "ols" | "regress" | "gaussian" => Ok(Self::Linear),
            "logit" | "logistic" => Ok(Self::Logit),
            "probit" => Ok(Self::Probit),
            "poisson" => Ok(Self::Poisson),
            other => Err(MediateError::InvalidInput(format!(
                "unknown mediator family '{other}'"
            ))),
        }
    }

    /// Canonical string identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Logit => "logit",
            Self::Probit => "probit",
            Self::Poisson => "poisson",
        }
    }
}

/// Scale on which survival outcome counterfactuals `E[Y(t, M(t'))]` are evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurvivalTarget {
    /// Expected survival time `E[T]` (for Exponential/Weibull) or RMST up to `horizon` (for CoxPH).
    #[default]
    ExpectedTime,
    /// Survival probability `S(t_horizon | T, M, X)` at a specified time horizon.
    SurvivalProb,
    /// Log relative hazard, including the -eta/sigma transformation for Weibull AFT.
    LogHazard,
}

impl SurvivalTarget {
    /// Parses a survival target string.
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mean_time" | "expected_time" | "rmst" | "time" => Ok(Self::ExpectedTime),
            "survival" | "survival_prob" | "surv" => Ok(Self::SurvivalProb),
            "log_hazard" | "loghazard" | "eta" => Ok(Self::LogHazard),
            other => Err(MediateError::InvalidInput(format!(
                "unknown survival target '{other}'"
            ))),
        }
    }
}

/// Tie-handling method for Cox partial likelihood.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoxTies {
    /// Breslow approximation.
    #[default]
    Breslow,
    /// Efron approximation.
    Efron,
}

/// Variance-covariance estimator mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VceMode {
    /// Stacked GMM / observation-level influence function sandwich VCE (Stata `mediate` default).
    #[default]
    InfluenceFunction,
    /// Unscaled stacked empirical sandwich.
    Hc0,
    /// Equation-wise residual degrees of freedom correction.
    Hc1,
    /// Linear-model residual adjustment by inverse square root of 1-h.
    Hc2,
    /// Linear-model residual adjustment by inverse of 1-h.
    Hc3,
    /// Cluster sums with G/(G-1) adjustment.
    Crv1,
    /// Linear-model cluster block inverse square root adjustment.
    Crv2,
    /// Linear-model cluster block inverse adjustment.
    Crv3,
    /// Bartlett HAC on ordered influence vectors, with specified maximum lag.
    Hac(usize),
    /// Conditional delta-method VCE `J * V(theta) * J^T` (fixing sample covariates `X`).
    DeltaMethod,
    /// Parallel pairs/cluster nonparametric bootstrap via `std::thread::scope`.
    Bootstrap,
}

impl VceMode {
    /// Parses a VCE mode string.
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "if" | "influence" | "influence_function" | "robust" | "gmm" => {
                Ok(Self::InfluenceFunction)
            }
            "hc0" => Ok(Self::Hc0),
            "hc1" => Ok(Self::Hc1),
            "hc2" => Ok(Self::Hc2),
            "hc3" => Ok(Self::Hc3),
            "crv1" => Ok(Self::Crv1),
            "crv2" => Ok(Self::Crv2),
            "crv3" => Ok(Self::Crv3),
            s if s.starts_with("hac:") => s[4..]
                .parse()
                .map(Self::Hac)
                .map_err(|_| MediateError::InvalidInput("expected hac:<nonnegative lag>".into())),
            "delta" | "delta_method" | "analytic" => Ok(Self::DeltaMethod),
            "bootstrap" | "boot" => Ok(Self::Bootstrap),
            other => Err(MediateError::InvalidInput(format!(
                "unknown vce mode '{other}'"
            ))),
        }
    }
}

/// Pathway topology for Stata 19 `mediate multiple` dual-mediator estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultiplePathway {
    /// Parallel mediators (`T -> M1 -> Y` and `T -> M2 -> Y`, conditional independence `M1 _|_ M2 | T, X`).
    #[default]
    Parallel,
    /// Sequential mediators (`T -> M1 -> M2 -> Y`, with `M2` modeled on `T, M1, T*M1, X`).
    Sequential,
}

impl MultiplePathway {
    /// Parses a pathway topology string.
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "parallel" | "par" => Ok(Self::Parallel),
            "sequential" | "seq" | "serial" => Ok(Self::Sequential),
            other => Err(MediateError::InvalidInput(format!(
                "unknown multiple pathway '{other}'"
            ))),
        }
    }
}

/// Single estimated causal parameter with standard error, z-statistic, p-value, and confidence interval.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectEstimate {
    /// Name of the estimand (e.g., `TE`, `NDE`, `NIE`, `CDE`, `INT_ref`, `INT_med`, `PIE`).
    pub name: String,
    /// Point estimate.
    pub estimate: f64,
    /// Standard error.
    pub std_error: f64,
    /// z-statistic (`estimate / std_error`).
    pub z_stat: f64,
    /// Two-sided p-value.
    pub p_value: f64,
    /// Lower confidence bound.
    pub ci_low: f64,
    /// Upper confidence bound.
    pub ci_high: f64,
}

impl EffectEstimate {
    /// Constructs an `EffectEstimate` from point estimate, SE, and critical z-value.
    pub(crate) fn from_est_se(
        name: impl Into<String>,
        estimate: f64,
        std_error: f64,
        z_crit: f64,
    ) -> Self {
        let se = std_error.max(0.0);
        let z_stat = if se > 0.0 { estimate / se } else { 0.0 };
        let p_value = if se > 0.0 {
            crate::special::two_sided_z_pvalue(z_stat)
        } else {
            f64::NAN
        };
        Self {
            name: name.into(),
            estimate,
            std_error: se,
            z_stat,
            p_value,
            ci_low: estimate - z_crit * se,
            ci_high: estimate + z_crit * se,
        }
    }
}

/// Input dataset for single-mediator analysis (`Y`, `M`, `T`, `X`).
#[derive(Debug, Clone)]
pub struct MediationDataset {
    /// Outcome vector `Y` (length `n`, or survival time for survival outcomes).
    pub y: Vec<f64>,
    /// Optional event indicator (`1.0` = event, `0.0` = censored) for survival outcomes.
    pub event: Option<Vec<f64>>,
    /// Mediator vector `M` (length `n`).
    pub m: Vec<f64>,
    /// Treatment vector `T` (length `n`).
    pub t: Vec<f64>,
    /// Covariates matrix `X` stored row-major (`n * p_x`, no intercept needed—added automatically).
    pub x: Vec<f64>,
    /// Number of covariates `p_x` per observation.
    pub p_x: usize,
    /// Optional observation weights (length `n`, positive).
    pub weights: Option<Vec<f64>>,
    /// Optional cluster identifiers (length `n`) for cluster-robust IF or cluster bootstrap.
    pub clusters: Option<Vec<u64>>,
}

impl MediationDataset {
    /// Validates dimensions, finiteness, weights, and family-specific domain constraints.
    pub fn validate(
        &self,
        outcome_family: OutcomeFamily,
        mediator_family: MediatorFamily,
    ) -> Result<usize> {
        let n = self.y.len();
        if n < 5 {
            return Err(MediateError::InvalidInput(format!(
                "at least 5 observations required, got {n}"
            )));
        }
        if self.m.len() != n || self.t.len() != n {
            return Err(MediateError::DimensionMismatch(
                "y, m, and t must have identical length".to_string(),
            ));
        }
        if n.checked_mul(self.p_x) != Some(self.x.len()) {
            return Err(MediateError::DimensionMismatch(format!(
                "x length {} does not match n*p_x = {}*{}",
                self.x.len(),
                n,
                self.p_x
            )));
        }
        if let Some(ref w) = self.weights {
            if w.len() != n {
                return Err(MediateError::DimensionMismatch(
                    "weights length must match y length".to_string(),
                ));
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() || wi <= 0.0 {
                    return Err(MediateError::InvalidInput(format!(
                        "weight at index {i} must be finite and > 0, got {wi}"
                    )));
                }
            }
        }
        if let Some(ref c) = self.clusters {
            if c.len() != n {
                return Err(MediateError::DimensionMismatch(
                    "clusters length must match y length".to_string(),
                ));
            }
        }
        for i in 0..n {
            if !self.y[i].is_finite() || !self.m[i].is_finite() || !self.t[i].is_finite() {
                return Err(MediateError::InvalidInput(format!(
                    "non-finite value at observation {i}"
                )));
            }
        }
        for (i, &xi) in self.x.iter().enumerate() {
            if !xi.is_finite() {
                return Err(MediateError::InvalidInput(format!(
                    "non-finite covariate entry at flat index {i}"
                )));
            }
        }
        validate_outcome_domain(&self.y, self.event.as_deref(), outcome_family)?;
        validate_mediator_domain(&self.m, mediator_family)?;
        Ok(n)
    }
}

/// Input dataset for Stata 19 `mediate multiple` dual-mediator analysis (`Y`, `M1`, `M2`, `T`, `X`).
#[derive(Debug, Clone)]
pub struct MultipleMediationDataset {
    /// Outcome vector `Y` (length `n`, or survival time for survival outcomes).
    pub y: Vec<f64>,
    /// Optional event indicator (`1.0` = event, `0.0` = censored) for survival outcomes.
    pub event: Option<Vec<f64>>,
    /// First mediator vector `M1` (length `n`).
    pub m1: Vec<f64>,
    /// Second mediator vector `M2` (length `n`).
    pub m2: Vec<f64>,
    /// Treatment vector `T` (length `n`).
    pub t: Vec<f64>,
    /// Covariates matrix `X` stored row-major (`n * p_x`).
    pub x: Vec<f64>,
    /// Number of covariates `p_x`.
    pub p_x: usize,
    /// Optional observation weights (length `n`, positive).
    pub weights: Option<Vec<f64>>,
    /// Optional cluster identifiers (length `n`).
    pub clusters: Option<Vec<u64>>,
}

impl MultipleMediationDataset {
    /// Validates dimensions and family-specific domain constraints.
    pub fn validate(
        &self,
        outcome_family: OutcomeFamily,
        m1_family: MediatorFamily,
        m2_family: MediatorFamily,
    ) -> Result<usize> {
        let n = self.y.len();
        if n < 6 {
            return Err(MediateError::InvalidInput(format!(
                "at least 6 observations required, got {n}"
            )));
        }
        if self.m1.len() != n || self.m2.len() != n || self.t.len() != n {
            return Err(MediateError::DimensionMismatch(
                "y, m1, m2, and t must have identical length".to_string(),
            ));
        }
        if n.checked_mul(self.p_x) != Some(self.x.len()) {
            return Err(MediateError::DimensionMismatch(format!(
                "x length {} does not match n*p_x = {}*{}",
                self.x.len(),
                n,
                self.p_x
            )));
        }
        if let Some(ref w) = self.weights {
            if w.len() != n {
                return Err(MediateError::DimensionMismatch(
                    "weights length must match y length".to_string(),
                ));
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() || wi <= 0.0 {
                    return Err(MediateError::InvalidInput(format!(
                        "weight at index {i} must be finite and > 0"
                    )));
                }
            }
        }
        if let Some(ref c) = self.clusters {
            if c.len() != n {
                return Err(MediateError::DimensionMismatch(
                    "clusters length must match y length".to_string(),
                ));
            }
        }
        for i in 0..n {
            if !self.y[i].is_finite()
                || !self.m1[i].is_finite()
                || !self.m2[i].is_finite()
                || !self.t[i].is_finite()
            {
                return Err(MediateError::InvalidInput(format!(
                    "non-finite value at observation {i}"
                )));
            }
        }
        for (i, &xi) in self.x.iter().enumerate() {
            if !xi.is_finite() {
                return Err(MediateError::InvalidInput(format!(
                    "non-finite covariate entry at flat index {i}"
                )));
            }
        }
        validate_outcome_domain(&self.y, self.event.as_deref(), outcome_family)?;
        validate_mediator_domain(&self.m1, m1_family)?;
        validate_mediator_domain(&self.m2, m2_family)?;
        Ok(n)
    }
}

pub(crate) fn validate_outcome_domain(
    y: &[f64],
    event: Option<&[f64]>,
    family: OutcomeFamily,
) -> Result<()> {
    match family {
        OutcomeFamily::Linear => {}
        OutcomeFamily::Logit | OutcomeFamily::Probit => {
            for (i, &yi) in y.iter().enumerate() {
                if (yi - 0.0).abs() > 1e-12 && (yi - 1.0).abs() > 1e-12 {
                    return Err(MediateError::InvalidInput(format!(
                        "binary outcome at index {i} must be 0 or 1, got {yi}"
                    )));
                }
            }
        }
        OutcomeFamily::Poisson => {
            for (i, &yi) in y.iter().enumerate() {
                if yi < 0.0 {
                    return Err(MediateError::InvalidInput(format!(
                        "Poisson outcome at index {i} must be >= 0, got {yi}"
                    )));
                }
            }
        }
        OutcomeFamily::Exponential
        | OutcomeFamily::WeibullPh
        | OutcomeFamily::WeibullAft
        | OutcomeFamily::CoxPh => {
            for (i, &ti) in y.iter().enumerate() {
                if ti <= 0.0 {
                    return Err(MediateError::InvalidInput(format!(
                        "survival time at index {i} must be > 0, got {ti}"
                    )));
                }
            }
            if let Some(ev) = event {
                if ev.len() != y.len() {
                    return Err(MediateError::DimensionMismatch(
                        "event indicator length must match survival time length".to_string(),
                    ));
                }
                let mut n_events = 0usize;
                for (i, &ei) in ev.iter().enumerate() {
                    if !ei.is_finite() || (ei - 0.0).abs() > 1e-12 && (ei - 1.0).abs() > 1e-12 {
                        return Err(MediateError::InvalidInput(format!(
                            "event indicator at index {i} must be 0 or 1, got {ei}"
                        )));
                    }
                    if ei > 0.5 {
                        n_events += 1;
                    }
                }
                if n_events == 0 {
                    return Err(MediateError::InvalidInput(
                        "survival outcome has zero uncensored events".to_string(),
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_mediator_domain(m: &[f64], family: MediatorFamily) -> Result<()> {
    match family {
        MediatorFamily::Linear => {}
        MediatorFamily::Logit | MediatorFamily::Probit => {
            for (i, &mi) in m.iter().enumerate() {
                if (mi - 0.0).abs() > 1e-12 && (mi - 1.0).abs() > 1e-12 {
                    return Err(MediateError::InvalidInput(format!(
                        "binary mediator at index {i} must be 0 or 1, got {mi}"
                    )));
                }
            }
        }
        MediatorFamily::Poisson => {
            for (i, &mi) in m.iter().enumerate() {
                if mi < 0.0 {
                    return Err(MediateError::InvalidInput(format!(
                        "Poisson mediator at index {i} must be >= 0, got {mi}"
                    )));
                }
            }
        }
    }
    Ok(())
}
