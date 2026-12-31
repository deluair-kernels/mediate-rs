//! Equation-level leverage corrections and ordered influence covariance.
use crate::counterfactual::{FittedMediator, FittedOutcome};
use crate::glm::GlmFit;
use crate::linalg::{cholesky, dot, quad_form};
use crate::mediate::{build_mediator_design, build_outcome_design, group_cluster_indices};
use crate::{MediateError, MediationDataset, Result, VceMode};

impl VceMode {
    pub(crate) fn score_scale(self, n: usize, p: usize) -> f64 {
        if self == Self::Hc1 {
            (n as f64 / (n - p) as f64).sqrt()
        } else {
            1.
        }
    }
    pub(crate) fn uses_scores(self) -> bool {
        !matches!(self, Self::Bootstrap | Self::DeltaMethod)
    }
    pub(crate) fn leverage(self) -> bool {
        matches!(self, Self::Hc2 | Self::Hc3 | Self::Crv2 | Self::Crv3)
    }
    pub(crate) fn check(self, n: usize, clusters: Option<&[u64]>, linear: bool) -> Result<()> {
        if self.leverage() && !linear {
            return Err(MediateError::InvalidInput(
                "HC2/3 and CRV2/3 require linear equations".into(),
            ));
        }
        match (self, clusters) {
            (Self::Crv1 | Self::Crv2 | Self::Crv3, None) => Err(MediateError::InvalidInput(
                "CRV requires cluster IDs".into(),
            )),
            (Self::Hac(_) | Self::Hc0 | Self::Hc1 | Self::Hc2 | Self::Hc3, Some(_)) => Err(
                MediateError::InvalidInput("choose IF, CRV or bootstrap with cluster IDs".into()),
            ),
            (Self::DeltaMethod, _) => Ok(()),
            (_, Some(c)) if c.iter().all(|&v| v == c[0]) => Err(MediateError::InvalidInput(
                "need at least two clusters".into(),
            )),
            (Self::Hac(l), _) if l >= n => Err(MediateError::InvalidInput(
                "HAC lag must be less than sample size".into(),
            )),
            _ => Ok(()),
        }
    }
}

pub(crate) fn adjust_single(
    mode: VceMode,
    data: &MediationDataset,
    interaction: bool,
    med: &mut FittedMediator,
    out: &mut FittedOutcome,
) -> Result<()> {
    if !mode.leverage() {
        return Ok(());
    }
    let n = data.y.len();
    let dm = build_mediator_design(&data.t, &data.x, n, data.p_x);
    adjust(
        mode,
        &mut med.fit,
        &dm,
        data.weights.as_deref(),
        data.clusters.as_deref(),
    )?;
    if let FittedOutcome::Glm(fit) = out {
        let dy = build_outcome_design(&data.t, &data.m, &data.x, n, data.p_x, interaction);
        adjust(
            mode,
            fit,
            &dy,
            data.weights.as_deref(),
            data.clusters.as_deref(),
        )?;
    }
    Ok(())
}

fn residual_scale(d: f64, mode: VceMode) -> Result<f64> {
    if !d.is_finite() || d <= 1e-12 {
        return Err(MediateError::SingularMatrix(
            "unit leverage: deletion leaves unidentified parameters".into(),
        ));
    }
    Ok(if matches!(mode, VceMode::Crv2 | VceMode::Hc2) {
        1. / d.sqrt()
    } else {
        1. / d
    })
}

pub(crate) fn adjust(
    mode: VceMode,
    fit: &mut GlmFit,
    x: &[f64],
    weights: Option<&[f64]>,
    clusters: Option<&[u64]>,
) -> Result<()> {
    let p = fit.p;
    let weight = |i: usize| weights.map_or(1., |w| w[i]);
    let Some(groups) = group_cluster_indices(clusters) else {
        for (i, (row, score)) in x
            .chunks_exact(p)
            .zip(fit.scores.chunks_exact_mut(p))
            .enumerate()
        {
            let factor = residual_scale(1. - weight(i) * quad_form(row, &fit.bread_inv, p)?, mode)?;
            for s in score {
                *s *= factor;
            }
        }
        return Ok(());
    };
    // B=L L', Z=W_g^(1/2) X_g L. Move the adjustment through Z':
    // Z'(I-ZZ')^-a = (I-Z'Z)^-a Z'. Only p-by-p eigensystems are needed.
    let l = cholesky(&fit.bread_inv, p)?;
    let mut z = vec![0.; p];
    for indices in groups {
        let mut a = vec![0.; p * p];
        let mut b = vec![0.; p];
        for j in 0..p {
            a[j * p + j] = 1.;
        }
        for &i in &indices {
            let row = &x[i * p..(i + 1) * p];
            let score = &mut fit.scores[i * p..(i + 1) * p];
            for j in 0..p {
                z[j] = 0.;
                for k in j..p {
                    z[j] += l[k * p + j] * row[k];
                    b[j] += l[k * p + j] * score[k];
                }
            }
            score.fill(0.);
            for j in 0..p {
                for k in 0..p {
                    a[j * p + k] -= weight(i) * z[j] * z[k];
                }
            }
        }
        let mut v = block_power(a, &b, mode)?;
        // Only the sum of the corrected scores enters the cluster sandwich.
        for j in (0..p).rev() {
            for k in j + 1..p {
                v[j] -= l[k * p + j] * v[k];
            }
            v[j] /= l[j * p + j];
        }
        let first = indices[0] * p;
        fit.scores[first..first + p].copy_from_slice(&v);
    }
    Ok(())
}

// Cyclic Jacobi rotations on the symmetric residual-maker block.
fn block_power(mut a: Vec<f64>, b: &[f64], mode: VceMode) -> Result<Vec<f64>> {
    let p = b.len();
    let mut q = vec![0.; p * p];
    for i in 0..p {
        q[i * p + i] = 1.;
    }
    for _ in 0..64 {
        let mut done = true;
        for i in 0..p {
            for j in i + 1..p {
                let off = a[i * p + j];
                if off.abs() < 1e-15 {
                    continue;
                }
                done = false;
                let angle = 0.5 * (2. * off).atan2(a[i * p + i] - a[j * p + j]);
                let (s, c) = angle.sin_cos();
                for mat in [&mut a, &mut q] {
                    for r in mat.chunks_exact_mut(p) {
                        (r[i], r[j]) = (c * r[i] + s * r[j], c * r[j] - s * r[i]);
                    }
                }
                for k in 0..p {
                    let (u, v) = (a[i * p + k], a[j * p + k]);
                    a[i * p + k] = c * u + s * v;
                    a[j * p + k] = c * v - s * u;
                }
                a[i * p + j] = 0.;
                a[j * p + i] = 0.;
            }
        }
        if done {
            let mut tmp = vec![0.; p];
            for i in 0..p {
                for j in 0..p {
                    tmp[i] += q[j * p + i] * b[j];
                }
                tmp[i] *= residual_scale(a[i * p + i], mode)?;
            }
            return Ok(q.chunks_exact(p).map(|r| dot(r, &tmp)).collect());
        }
    }
    Err(MediateError::ConvergenceFailure(
        "cluster leverage eigensystem".into(),
    ))
}

pub(crate) fn finite(values: &[f64]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(MediateError::NumericalError(
            "nonfinite derivative or covariance".into(),
        ));
    }
    Ok(())
}
