//! Error types for causal mediation analysis.

use std::fmt;

/// Result alias for `mediate-core` operations.
pub type Result<T> = std::result::Result<T, MediateError>;

/// Errors returned by estimation, counterfactual evaluation, inference, sensitivity, and I/O routines.
#[derive(Debug, Clone, PartialEq)]
pub enum MediateError {
    /// Invalid user configuration or parameter value.
    InvalidInput(String),
    /// Dimension mismatch between vectors/matrices/columns.
    DimensionMismatch(String),
    /// Singular or non-positive-definite matrix encountered during fitting or VCE inversion.
    SingularMatrix(String),
    /// Iterative optimizer (IRLS, Newton-Raphson, Cox partial likelihood, Weibull MLE) failed to converge.
    ConvergenceFailure(String),
    /// Numerical overflow, underflow, or non-finite value encountered.
    NumericalError(String),
    /// JSON or CSV parsing error.
    ParseError(String),
    /// I/O error message.
    IoError(String),
}

impl fmt::Display for MediateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
            Self::NumericalError(msg) => write!(f, "numerical error: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
            Self::IoError(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for MediateError {}

impl From<std::io::Error> for MediateError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
