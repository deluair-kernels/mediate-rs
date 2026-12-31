//! Pure-`std` potential-outcomes causal mediation analysis engine (`mediate-core`).
//!
//! Supports Stata 18-19 `mediate`, `mediate multiple`, `med4way`, `medeff`,
//! and `medsens` causal mediation workflow with zero external runtime dependencies:
//! - Single-mediator potential outcomes (`TE`, `PNDE`/`NDE`, `TNDE`, `PNIE`/`NIE`, `TNIE`, `CDE`, proportions mediated, ratio scales)
//! - Stata 19 dual-mediator pathways (`mediate multiple`, both `Parallel` and `Sequential`)
//! - 32 GLM & survival outcome-mediator pairings (`Linear`, `Logit`, `Probit`, `Poisson`, `Exponential`, `WeibullPh`, `WeibullAft`, `CoxPh` × `Linear`, `Logit`, `Probit`, `Poisson`) including `T*M` interaction
//! - VanderWeele (2014) 4-way interaction-mediation decomposition (`CDE`, `INT_ref`, `INT_med`, `PIE` + excess-ratio)
//! - Influence-function sandwich, analytical and numerical delta-method, and parallel cluster/pairs bootstrap (`std::thread::scope`)
//! - Imai-Keele-Tingley (2010) quasi-Bayesian simulation (`medeff`) and sequential ignorability sensitivity (`medsens`)

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod counterfactual;
pub mod error;
mod glm;
pub mod json_io;
mod linalg;
pub mod linear;
pub mod med4way;
pub mod mediate;
pub mod medsens;
pub mod models;
pub mod special;
mod survival;
mod vce;

pub use error::{MediateError, Result};
pub use med4way::{estimate_med4way, Med4WayConfig, Med4WayResult};
pub use mediate::{
    estimate_medeff, estimate_mediate, estimate_multiple_mediate, MedeffConfig, MedeffResult,
    MediateConfig, MediateResult, MultipleMediateConfig, MultipleMediateResult,
};
pub use medsens::{estimate_medsens, MedsensConfig, MedsensPoint, MedsensResult};
pub use models::{
    CoxTies, EffectEstimate, MediationDataset, MediatorFamily, MultipleMediationDataset,
    MultiplePathway, OutcomeFamily, SurvivalTarget, VceMode,
};
