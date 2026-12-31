//! CLI binary for `mediate-rs`: causal mediation (`single`, `multiple`,
//! `med4way`, `medeff`, `medsens`, and `run`/`suite` dispatch).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod input;
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::process;

use mediate_core::json_io::{effects_to_csv, effects_to_json, f64_vec_to_json, JsonValue};
use mediate_core::{
    estimate_med4way, estimate_medeff, estimate_mediate, estimate_medsens,
    estimate_multiple_mediate, CoxTies, Med4WayConfig, MedeffConfig, MediateConfig, MediateError,
    MediationDataset, MediatorFamily, MedsensConfig, MultipleMediateConfig,
    MultipleMediationDataset, MultiplePathway, OutcomeFamily, Result, SurvivalTarget, VceMode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Json,
    Csv,
}

fn parse_covariates(data_obj: &JsonValue, n: usize) -> Result<(Vec<f64>, usize)> {
    match data_obj.get("x") {
        None | Some(JsonValue::Null) => Ok((Vec::new(), 0)),
        Some(JsonValue::Array(rows)) => {
            if rows.is_empty() {
                return Ok((Vec::new(), 0));
            }
            // Accept either row-major array of arrays [[...], ...] or flat array with p_x
            if let Some(JsonValue::Array(first_row)) = rows.first() {
                let p_x = first_row.len();
                if rows.len() != n {
                    return Err(MediateError::DimensionMismatch(format!(
                        "x rows ({}) must equal y length ({n})",
                        rows.len()
                    )));
                }
                let mut flat = Vec::with_capacity(n * p_x);
                for (i, r) in rows.iter().enumerate() {
                    let row_vec = r.as_f64_vec()?;
                    if row_vec.len() != p_x {
                        return Err(MediateError::DimensionMismatch(format!(
                            "x row {i} length {} does not match p_x={p_x}",
                            row_vec.len()
                        )));
                    }
                    flat.extend_from_slice(&row_vec);
                }
                Ok((flat, p_x))
            } else {
                let flat = JsonValue::Array(rows.clone()).as_f64_vec()?;
                let p_x = data_obj
                    .get("p_x")
                    .and_then(|v| v.as_usize())
                    .ok_or_else(|| {
                        MediateError::InvalidInput(
                            "flat x array requires explicit integer p_x".to_string(),
                        )
                    })?;
                Ok((flat, p_x))
            }
        }
        Some(_) => Err(MediateError::ParseError(
            "data.x must be an array of covariate rows or flat array".to_string(),
        )),
    }
}

fn parse_single_dataset(root: &JsonValue) -> Result<MediationDataset> {
    let data = root.get("data").unwrap_or(root);
    let y = data
        .get("y")
        .ok_or_else(|| MediateError::InvalidInput("missing data.y".to_string()))?
        .as_f64_vec()?;
    let n = y.len();
    let event = match data.get("event") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(v.as_f64_vec()?),
    };
    let m = data
        .get("m")
        .ok_or_else(|| MediateError::InvalidInput("missing data.m".to_string()))?
        .as_f64_vec()?;
    let t = data
        .get("t")
        .ok_or_else(|| MediateError::InvalidInput("missing data.t".to_string()))?
        .as_f64_vec()?;
    let (x, p_x) = parse_covariates(data, n)?;
    let weights = match data.get("weights") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(v.as_f64_vec()?),
    };
    let clusters = match data.get("clusters") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(v.as_u64_vec()?),
    };
    Ok(MediationDataset {
        y,
        event,
        m,
        t,
        x,
        p_x,
        weights,
        clusters,
    })
}

fn parse_multiple_dataset(root: &JsonValue) -> Result<MultipleMediationDataset> {
    let data = root.get("data").unwrap_or(root);
    let y = data
        .get("y")
        .ok_or_else(|| MediateError::InvalidInput("missing data.y".to_string()))?
        .as_f64_vec()?;
    let n = y.len();
    let event = match data.get("event") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(v.as_f64_vec()?),
    };
    let m1 = data
        .get("m1")
        .ok_or_else(|| MediateError::InvalidInput("missing data.m1".to_string()))?
        .as_f64_vec()?;
    let m2 = data
        .get("m2")
        .ok_or_else(|| MediateError::InvalidInput("missing data.m2".to_string()))?
        .as_f64_vec()?;
    let t = data
        .get("t")
        .ok_or_else(|| MediateError::InvalidInput("missing data.t".to_string()))?
        .as_f64_vec()?;
    let (x, p_x) = parse_covariates(data, n)?;
    let weights = match data.get("weights") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(v.as_f64_vec()?),
    };
    let clusters = match data.get("clusters") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(v.as_u64_vec()?),
    };
    Ok(MultipleMediationDataset {
        y,
        event,
        m1,
        m2,
        t,
        x,
        p_x,
        weights,
        clusters,
    })
}

fn parse_single_config(root: &JsonValue, threads_override: Option<usize>) -> Result<MediateConfig> {
    let opts = root.get("options").unwrap_or(root);
    let mut cfg = MediateConfig::default();
    if let Some(s) = opts.get("outcome_family").and_then(|v| v.as_str()) {
        cfg.outcome_family = OutcomeFamily::from_name(s)?;
    }
    if let Some(s) = opts.get("mediator_family").and_then(|v| v.as_str()) {
        cfg.mediator_family = MediatorFamily::from_name(s)?;
    }
    if let Some(b) = opts.get("interaction").and_then(|v| v.as_bool()) {
        cfg.interaction = b;
    }
    if let Some(x) = opts.get("t0").and_then(|v| v.as_f64()) {
        cfg.t0 = x;
    }
    if let Some(x) = opts.get("t1").and_then(|v| v.as_f64()) {
        cfg.t1 = x;
    }
    if let Some(x) = opts.get("m_control").and_then(|v| v.as_f64()) {
        cfg.m_control = x;
    }
    if let Some(s) = opts.get("survival_target").and_then(|v| v.as_str()) {
        cfg.survival_target = SurvivalTarget::from_name(s)?;
    }
    if let Some(x) = opts.get("survival_horizon").and_then(|v| v.as_f64()) {
        cfg.survival_horizon = Some(x);
    }
    if let Some(s) = opts.get("cox_ties").and_then(|v| v.as_str()) {
        cfg.cox_ties = match s.trim().to_ascii_lowercase().as_str() {
            "breslow" => CoxTies::Breslow,
            "efron" => CoxTies::Efron,
            _ => {
                return Err(MediateError::InvalidInput(format!(
                    "unknown cox_ties '{s}'"
                )))
            }
        };
    }
    if let Some(v) = opts.get("at_covariates") {
        if !matches!(v, JsonValue::Null) {
            cfg.at_covariates = Some(v.as_f64_vec()?);
        }
    }
    if let Some(s) = opts.get("vce").and_then(|v| v.as_str()) {
        cfg.vce_mode = VceMode::from_name(s)?;
    }
    if let Some(b) = opts.get("robust").and_then(|v| v.as_bool()) {
        cfg.robust_se = b;
    }
    if let Some(x) = opts.get("conf_level").and_then(|v| v.as_f64()) {
        cfg.conf_level = x;
    }
    if let Some(u) = opts.get("bootstrap_reps").and_then(|v| v.as_usize()) {
        cfg.bootstrap_reps = u;
    }
    if let Some(u) = opts.get("seed").and_then(|v| v.as_usize()) {
        cfg.seed = u as u64;
    }
    if let Some(u) = opts.get("threads").and_then(|v| v.as_usize()) {
        cfg.threads = u;
    }
    if let Some(t) = threads_override {
        cfg.threads = t;
    }
    Ok(cfg)
}

fn single_result_to_json(res: &mediate_core::MediateResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("n_obs".to_string(), JsonValue::Number(res.n_obs as f64));
    if let Some(g) = res.n_clusters {
        m.insert("n_clusters".to_string(), JsonValue::Number(g as f64));
    }
    m.insert(
        "outcome_family".to_string(),
        JsonValue::String(res.outcome_family.as_str().to_string()),
    );
    m.insert(
        "mediator_family".to_string(),
        JsonValue::String(res.mediator_family.as_str().to_string()),
    );
    m.insert(
        "threads_used".to_string(),
        JsonValue::Number(res.threads_used as f64),
    );
    m.insert(
        "potential_outcomes".to_string(),
        effects_to_json(&res.potential_outcomes),
    );
    m.insert("effects".to_string(), effects_to_json(&res.effects));
    m.insert(
        "ratio_effects".to_string(),
        effects_to_json(&res.ratio_effects),
    );
    m.insert(
        "mediator_beta".to_string(),
        f64_vec_to_json(&res.mediator_beta),
    );
    m.insert(
        "mediator_sigma2".to_string(),
        JsonValue::Number(res.mediator_sigma2),
    );
    m.insert(
        "mediator_r2".to_string(),
        JsonValue::Number(res.mediator_r2),
    );
    m.insert(
        "outcome_beta".to_string(),
        f64_vec_to_json(&res.outcome_beta),
    );
    JsonValue::Object(m)
}

fn multiple_result_to_json(res: &mediate_core::MultipleMediateResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("n_obs".to_string(), JsonValue::Number(res.n_obs as f64));
    m.insert(
        "pathway".to_string(),
        JsonValue::String(match res.pathway {
            MultiplePathway::Parallel => "parallel".to_string(),
            MultiplePathway::Sequential => "sequential".to_string(),
        }),
    );
    m.insert(
        "threads_used".to_string(),
        JsonValue::Number(res.threads_used as f64),
    );
    m.insert(
        "potential_outcomes".to_string(),
        effects_to_json(&res.potential_outcomes),
    );
    m.insert("effects".to_string(), effects_to_json(&res.effects));
    m.insert("m1_beta".to_string(), f64_vec_to_json(&res.m1_beta));
    m.insert("m2_beta".to_string(), f64_vec_to_json(&res.m2_beta));
    m.insert(
        "outcome_beta".to_string(),
        f64_vec_to_json(&res.outcome_beta),
    );
    JsonValue::Object(m)
}

fn med4way_result_to_json(res: &mediate_core::Med4WayResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("n_obs".to_string(), JsonValue::Number(res.n_obs as f64));
    m.insert(
        "outcome_family".to_string(),
        JsonValue::String(res.outcome_family.as_str().to_string()),
    );
    m.insert(
        "mediator_family".to_string(),
        JsonValue::String(res.mediator_family.as_str().to_string()),
    );
    m.insert(
        "identity_residual".to_string(),
        JsonValue::Number(res.identity_residual),
    );
    m.insert(
        "threads_used".to_string(),
        JsonValue::Number(res.threads_used as f64),
    );
    m.insert(
        "decomposition".to_string(),
        effects_to_json(&res.decomposition),
    );
    m.insert(
        "excess_ratio_decomposition".to_string(),
        effects_to_json(&res.excess_ratio_decomposition),
    );
    JsonValue::Object(m)
}

fn medsens_result_to_json(res: &mediate_core::MedsensResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("n_obs".to_string(), JsonValue::Number(res.n_obs as f64));
    m.insert(
        "baseline_nie_avg".to_string(),
        JsonValue::Number(res.baseline_nie_avg),
    );
    m.insert(
        "rho_critical".to_string(),
        JsonValue::Number(res.rho_critical),
    );
    m.insert(
        "r2_tilde_critical".to_string(),
        JsonValue::Number(res.r2_tilde_critical),
    );
    m.insert(
        "r2_star_critical".to_string(),
        JsonValue::Number(res.r2_star_critical),
    );
    m.insert(
        "r2_mediator".to_string(),
        JsonValue::Number(res.r2_mediator),
    );
    m.insert("r2_outcome".to_string(), JsonValue::Number(res.r2_outcome));
    let pts = res
        .curve
        .iter()
        .map(|p| {
            let mut obj = BTreeMap::new();
            obj.insert("rho".to_string(), JsonValue::Number(p.rho));
            obj.insert(
                "r2_tilde_product".to_string(),
                JsonValue::Number(p.r2_tilde_product),
            );
            obj.insert(
                "r2_star_product".to_string(),
                JsonValue::Number(p.r2_star_product),
            );
            obj.insert("nie_control".to_string(), JsonValue::Number(p.nie_control));
            obj.insert("nie_treated".to_string(), JsonValue::Number(p.nie_treated));
            obj.insert("nie_avg".to_string(), JsonValue::Number(p.nie_avg));
            obj.insert(
                "std_error_avg".to_string(),
                JsonValue::Number(p.std_error_avg),
            );
            obj.insert("ci_low_avg".to_string(), JsonValue::Number(p.ci_low_avg));
            obj.insert("ci_high_avg".to_string(), JsonValue::Number(p.ci_high_avg));
            obj.insert("nde_avg".to_string(), JsonValue::Number(p.nde_avg));
            JsonValue::Object(obj)
        })
        .collect();
    m.insert("curve".to_string(), JsonValue::Array(pts));
    JsonValue::Object(m)
}

fn medeff_result_to_json(res: &mediate_core::MedeffResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("n_obs".to_string(), JsonValue::Number(res.n_obs as f64));
    m.insert("sims".to_string(), JsonValue::Number(res.sims as f64));
    m.insert(
        "threads_used".to_string(),
        JsonValue::Number(res.threads_used as f64),
    );
    m.insert("effects".to_string(), effects_to_json(&res.effects));
    JsonValue::Object(m)
}

fn run_single(
    root: &JsonValue,
    fmt: OutputFormat,
    threads_override: Option<usize>,
) -> Result<String> {
    let data = parse_single_dataset(root)?;
    let cfg = parse_single_config(root, threads_override)?;
    let res = estimate_mediate(&data, &cfg)?;
    Ok(match fmt {
        OutputFormat::Json => single_result_to_json(&res).to_json_string(true),
        OutputFormat::Csv => effects_to_csv(&res.effects),
    })
}

fn run_multiple(
    root: &JsonValue,
    fmt: OutputFormat,
    threads_override: Option<usize>,
) -> Result<String> {
    let data = parse_multiple_dataset(root)?;
    let opts = root.get("options").unwrap_or(root);
    let mut cfg = MultipleMediateConfig::default();
    if let Some(s) = opts.get("pathway").and_then(|v| v.as_str()) {
        cfg.pathway = MultiplePathway::from_name(s)?;
    }
    if let Some(s) = opts.get("outcome_family").and_then(|v| v.as_str()) {
        cfg.outcome_family = OutcomeFamily::from_name(s)?;
    }
    if let Some(s) = opts.get("m1_family").and_then(|v| v.as_str()) {
        cfg.m1_family = MediatorFamily::from_name(s)?;
    }
    if let Some(s) = opts.get("m2_family").and_then(|v| v.as_str()) {
        cfg.m2_family = MediatorFamily::from_name(s)?;
    }
    if let Some(b) = opts.get("interaction_tm").and_then(|v| v.as_bool()) {
        cfg.interaction_tm = b;
    }
    if let Some(b) = opts.get("interaction_m1m2").and_then(|v| v.as_bool()) {
        cfg.interaction_m1m2 = b;
    }
    if let Some(b) = opts.get("interaction_m2_tm1").and_then(|v| v.as_bool()) {
        cfg.interaction_m2_tm1 = b;
    }
    if let Some(x) = opts.get("t0").and_then(|v| v.as_f64()) {
        cfg.t0 = x;
    }
    if let Some(x) = opts.get("t1").and_then(|v| v.as_f64()) {
        cfg.t1 = x;
    }
    if let Some(x) = opts.get("m1_control").and_then(|v| v.as_f64()) {
        cfg.m1_control = x;
    }
    if let Some(x) = opts.get("m2_control").and_then(|v| v.as_f64()) {
        cfg.m2_control = x;
    }
    if let Some(s) = opts.get("survival_target").and_then(|v| v.as_str()) {
        cfg.survival_target = SurvivalTarget::from_name(s)?;
    }
    if let Some(x) = opts.get("survival_horizon").and_then(|v| v.as_f64()) {
        cfg.survival_horizon = Some(x);
    }
    if let Some(s) = opts.get("cox_ties").and_then(|v| v.as_str()) {
        cfg.cox_ties = match s.trim().to_ascii_lowercase().as_str() {
            "breslow" => CoxTies::Breslow,
            "efron" => CoxTies::Efron,
            _ => {
                return Err(MediateError::InvalidInput(format!(
                    "unknown cox_ties '{s}'"
                )))
            }
        };
    }
    if let Some(s) = opts.get("vce").and_then(|v| v.as_str()) {
        cfg.vce_mode = VceMode::from_name(s)?;
    }
    if let Some(b) = opts.get("robust").and_then(|v| v.as_bool()) {
        cfg.robust_se = b;
    }
    if let Some(x) = opts.get("conf_level").and_then(|v| v.as_f64()) {
        cfg.conf_level = x;
    }
    if let Some(u) = opts.get("bootstrap_reps").and_then(|v| v.as_usize()) {
        cfg.bootstrap_reps = u;
    }
    if let Some(u) = opts.get("seed").and_then(|v| v.as_usize()) {
        cfg.seed = u as u64;
    }
    if let Some(u) = opts.get("threads").and_then(|v| v.as_usize()) {
        cfg.threads = u;
    }
    if let Some(t) = threads_override {
        cfg.threads = t;
    }
    let res = estimate_multiple_mediate(&data, &cfg)?;
    Ok(match fmt {
        OutputFormat::Json => multiple_result_to_json(&res).to_json_string(true),
        OutputFormat::Csv => effects_to_csv(&res.effects),
    })
}

fn run_med4way(
    root: &JsonValue,
    fmt: OutputFormat,
    threads_override: Option<usize>,
) -> Result<String> {
    let data = parse_single_dataset(root)?;
    let base = parse_single_config(root, threads_override)?;
    let opts = root.get("options").unwrap_or(root);
    let mut cfg = Med4WayConfig {
        outcome_family: base.outcome_family,
        mediator_family: base.mediator_family,
        interaction: base.interaction,
        t0: base.t0,
        t1: base.t1,
        m_control: base.m_control,
        survival_target: base.survival_target,
        survival_horizon: base.survival_horizon,
        cox_ties: base.cox_ties,
        at_covariates: base.at_covariates,
        vce_mode: base.vce_mode,
        robust_se: base.robust_se,
        conf_level: base.conf_level,
        bootstrap_reps: base.bootstrap_reps,
        seed: base.seed,
        threads: base.threads,
    };
    if opts.get("vce").is_none() {
        cfg.vce_mode = VceMode::DeltaMethod;
    }
    let res = estimate_med4way(&data, &cfg)?;
    Ok(match fmt {
        OutputFormat::Json => med4way_result_to_json(&res).to_json_string(true),
        OutputFormat::Csv => effects_to_csv(&res.decomposition),
    })
}

fn run_medsens(root: &JsonValue, fmt: OutputFormat) -> Result<String> {
    let data = parse_single_dataset(root)?;
    let opts = root.get("options").unwrap_or(root);
    let mut cfg = MedsensConfig::default();
    if let Some(s) = opts.get("outcome_family").and_then(|v| v.as_str()) {
        cfg.outcome_family = OutcomeFamily::from_name(s)?;
    }
    if let Some(s) = opts.get("mediator_family").and_then(|v| v.as_str()) {
        cfg.mediator_family = MediatorFamily::from_name(s)?;
    }
    if let Some(b) = opts.get("interaction").and_then(|v| v.as_bool()) {
        cfg.interaction = b;
    }
    if let Some(x) = opts.get("t0").and_then(|v| v.as_f64()) {
        cfg.t0 = x;
    }
    if let Some(x) = opts.get("t1").and_then(|v| v.as_f64()) {
        cfg.t1 = x;
    }
    if let Some(x) = opts.get("rho_step").and_then(|v| v.as_f64()) {
        cfg.rho_step = x;
    }
    if let Some(x) = opts.get("rho_max").and_then(|v| v.as_f64()) {
        cfg.rho_max = x;
    }
    if let Some(b) = opts.get("robust").and_then(|v| v.as_bool()) {
        cfg.robust_se = b;
    }
    if let Some(x) = opts.get("conf_level").and_then(|v| v.as_f64()) {
        cfg.conf_level = x;
    }
    let res = estimate_medsens(&data, &cfg)?;
    Ok(match fmt {
        OutputFormat::Json => medsens_result_to_json(&res).to_json_string(true),
        OutputFormat::Csv => {
            let mut csv = String::from(
                "rho,r2_tilde_product,r2_star_product,nie_control,nie_treated,nie_avg,std_error_avg,ci_low_avg,ci_high_avg,nde_avg\n",
            );
            for p in &res.curve {
                let _ = writeln!(
                    csv,
                    "{:.6},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12}",
                    p.rho,
                    p.r2_tilde_product,
                    p.r2_star_product,
                    p.nie_control,
                    p.nie_treated,
                    p.nie_avg,
                    p.std_error_avg,
                    p.ci_low_avg,
                    p.ci_high_avg,
                    p.nde_avg
                );
            }
            csv
        }
    })
}

fn run_medeff(
    root: &JsonValue,
    fmt: OutputFormat,
    threads_override: Option<usize>,
) -> Result<String> {
    let data = parse_single_dataset(root)?;
    let base = parse_single_config(root, threads_override)?;
    let opts = root.get("options").unwrap_or(root);
    let sims = opts.get("sims").and_then(|v| v.as_usize()).unwrap_or(1000);
    let cfg = MedeffConfig { base, sims };
    let res = estimate_medeff(&data, &cfg)?;
    Ok(match fmt {
        OutputFormat::Json => medeff_result_to_json(&res).to_json_string(true),
        OutputFormat::Csv => effects_to_csv(&res.effects),
    })
}

fn run_suite(
    root: &JsonValue,
    fmt: OutputFormat,
    threads_override: Option<usize>,
) -> Result<String> {
    if fmt == OutputFormat::Csv {
        return Err(MediateError::InvalidInput(
            "suite mode supports json output format only".to_string(),
        ));
    }
    let data = parse_single_dataset(root)?;
    let base_cfg = parse_single_config(root, threads_override)?;
    let single_res = estimate_mediate(&data, &base_cfg)?;
    let med4way_cfg = Med4WayConfig {
        outcome_family: base_cfg.outcome_family,
        mediator_family: base_cfg.mediator_family,
        interaction: base_cfg.interaction,
        t0: base_cfg.t0,
        t1: base_cfg.t1,
        m_control: base_cfg.m_control,
        survival_target: base_cfg.survival_target,
        survival_horizon: base_cfg.survival_horizon,
        cox_ties: base_cfg.cox_ties,
        at_covariates: base_cfg.at_covariates.clone(),
        vce_mode: VceMode::DeltaMethod,
        robust_se: base_cfg.robust_se,
        conf_level: base_cfg.conf_level,
        bootstrap_reps: base_cfg.bootstrap_reps,
        seed: base_cfg.seed,
        threads: base_cfg.threads,
    };
    let med4way_res = estimate_med4way(&data, &med4way_cfg)?;
    let medsens_res = if !base_cfg.outcome_family.is_survival() {
        let sens_cfg = MedsensConfig {
            outcome_family: base_cfg.outcome_family,
            mediator_family: base_cfg.mediator_family,
            interaction: base_cfg.interaction,
            t0: base_cfg.t0,
            t1: base_cfg.t1,
            rho_step: 0.1,
            rho_max: 0.9,
            robust_se: base_cfg.robust_se,
            conf_level: base_cfg.conf_level,
        };
        Some(estimate_medsens(&data, &sens_cfg)?)
    } else {
        None
    };

    let mut out = BTreeMap::new();
    out.insert("single".to_string(), single_result_to_json(&single_res));
    out.insert("med4way".to_string(), med4way_result_to_json(&med4way_res));
    if let Some(ref sr) = medsens_res {
        out.insert("medsens".to_string(), medsens_result_to_json(sr));
    }
    Ok(JsonValue::Object(out).to_json_string(true))
}

fn print_usage() {
    println!(
        "mediate 0.1.0 - Pure-Rust causal mediation engine\n\n\
         USAGE:\n\
           mediate <COMMAND> --input <PATH> [--format json|csv] [--threads N] [--columns T,M,Y,X,...] [--options JSON]\n\n\
         COMMANDS:\n\
           linear     Interacted linear TE, PNDE, TNIE and HC0 SEs (CSV t,m,y)\n\
           single     Single-mediator potential outcomes (32 GLM/survival pairings, IF/delta/bootstrap)\n\
           multiple   Stata 19 dual-mediator pathways (parallel & sequential)\n\
           med4way    VanderWeele (2014) 4-way interaction-mediation decomposition\n\
           medsens    Imai-Keele-Tingley (2010) sequential ignorability sensitivity\n\
           medeff     Imai-Keele-Tingley quasi-Bayesian Monte Carlo simulation\n\
           run        Dispatch based on JSON \"mode\" field (or \"suite\")"
    );
}

fn run_cli() -> Result<String> {
    let args: Vec<String> = env::args().collect();
    if args.len() <= 1 || matches!(args[1].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(String::new());
    }
    if matches!(args[1].as_str(), "-V" | "--version") {
        println!("mediate {}", env!("CARGO_PKG_VERSION"));
        return Ok(String::new());
    }

    let subcmd = args[1].as_str();
    let mut input_path: Option<String> = None;
    let mut format = OutputFormat::Json;
    let mut threads_override: Option<usize> = None;

    let mut csv_args = BTreeMap::new();
    let mut idx = 2;
    while idx < args.len() {
        match args[idx].as_str() {
            arg @ ("--columns" | "--options" | "--cluster" | "--weight" | "--event") => {
                idx += 1;
                let value = args.get(idx).ok_or_else(|| {
                    MediateError::InvalidInput(format!("missing value for {arg}"))
                })?;
                csv_args.insert(arg, value.as_str());
            }
            "--input" | "-i" => {
                idx += 1;
                if idx >= args.len() {
                    return Err(MediateError::InvalidInput(
                        "--input requires a file path".to_string(),
                    ));
                }
                input_path = Some(args[idx].clone());
            }
            "--format" | "-f" => {
                idx += 1;
                if idx >= args.len() {
                    return Err(MediateError::InvalidInput(
                        "--format requires 'json' or 'csv'".to_string(),
                    ));
                }
                format = match args[idx].to_ascii_lowercase().as_str() {
                    "json" => OutputFormat::Json,
                    "csv" => OutputFormat::Csv,
                    other => {
                        return Err(MediateError::InvalidInput(format!(
                            "unknown format '{other}'"
                        )))
                    }
                };
            }
            "--threads" | "-j" => {
                idx += 1;
                if idx >= args.len() {
                    return Err(MediateError::InvalidInput(
                        "--threads requires an integer".to_string(),
                    ));
                }
                let t: usize = args[idx].parse().map_err(|_| {
                    MediateError::InvalidInput(format!("invalid thread count '{}'", args[idx]))
                })?;
                threads_override = Some(t);
            }
            other => {
                return Err(MediateError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )))
            }
        }
        idx += 1;
    }

    let path = input_path
        .ok_or_else(|| MediateError::InvalidInput("--input <PATH> is required".to_string()))?;
    let root = if path.to_ascii_lowercase().ends_with(".csv") {
        let mut keys = if subcmd == "multiple" {
            vec!["t", "m1", "m2", "y"]
        } else {
            vec!["t", "m", "y"]
        };
        let default = keys.join(",");
        let mut names: Vec<_> = csv_args
            .get("--columns")
            .copied()
            .unwrap_or(&default)
            .split(',')
            .map(str::trim)
            .collect();
        if names.len() < keys.len() {
            return Err(MediateError::InvalidInput(format!(
                "expected columns {default} followed by optional controls"
            )));
        }
        for (arg, key) in [
            ("--cluster", "clusters"),
            ("--weight", "weights"),
            ("--event", "event"),
        ] {
            if let Some(&name) = csv_args.get(arg) {
                names.insert(keys.len(), name);
                keys.push(key);
            }
        }
        let cols = input::columns(&path, &names)?;
        if subcmd == "linear" {
            if cols.len() != 3
                || csv_args.contains_key("--options")
                || format != OutputFormat::Json
                || threads_override.is_some()
            {
                return Err(MediateError::InvalidInput(
                    "linear accepts only --input CSV and --columns T,M,Y".into(),
                ));
            }
            let start = std::time::Instant::now();
            let values = mediate_core::linear::linear_effects(&cols[0], &cols[1], &cols[2])?;
            let ms = start.elapsed().as_secs_f64() * 1e3;
            let mut obj = BTreeMap::new();
            for (key, value) in ["TE", "PNDE", "TNIE", "SE_TE", "SE_PNDE", "SE_TNIE"]
                .into_iter()
                .zip(values)
            {
                obj.insert(key.into(), JsonValue::Number(value));
            }
            obj.insert("compute_ms".into(), JsonValue::Number(ms));
            obj.insert("n_obs".into(), JsonValue::Number(cols[0].len() as f64));
            return Ok(JsonValue::Object(obj).to_json_string(false));
        }
        input::request(
            cols,
            &keys,
            JsonValue::parse(csv_args.get("--options").copied().unwrap_or("{}"))?,
        )?
    } else {
        if !csv_args.is_empty() || subcmd == "linear" {
            return Err(MediateError::InvalidInput(
                "CSV options and linear require a .csv input".into(),
            ));
        }
        let mut root = JsonValue::parse(&fs::read_to_string(&path)?)?;
        input::complete_cases(&mut root)?;
        root
    };

    match subcmd {
        "single" => run_single(&root, format, threads_override),
        "multiple" => run_multiple(&root, format, threads_override),
        "med4way" => run_med4way(&root, format, threads_override),
        "medsens" => run_medsens(&root, format),
        "medeff" => run_medeff(&root, format, threads_override),
        "run" => {
            let mode = root
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("single");
            match mode {
                "single" => run_single(&root, format, threads_override),
                "multiple" => run_multiple(&root, format, threads_override),
                "med4way" => run_med4way(&root, format, threads_override),
                "medsens" => run_medsens(&root, format),
                "medeff" => run_medeff(&root, format, threads_override),
                "suite" => run_suite(&root, format, threads_override),
                other => Err(MediateError::InvalidInput(format!(
                    "unknown mode '{other}'"
                ))),
            }
        }
        other => Err(MediateError::InvalidInput(format!(
            "unknown subcommand '{other}'"
        ))),
    }
}

fn main() {
    match run_cli() {
        Ok(out) => {
            if !out.is_empty() {
                println!("{out}");
            }
        }
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(1);
        }
    }
}
