//! Pure-`std` dense linear algebra utilities for regression, IRLS, and delta-method VCEs.

use crate::error::{MediateError, Result};

/// Dot product of two slices of equal length.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Apply inverse information to a single score without allocating a row.
pub(crate) fn matvec(a: &[f64], x: &[f64], out: &mut [f64], scale: f64) {
    for (v, r) in out.iter_mut().zip(a.chunks_exact(x.len())) {
        *v = scale * dot(r, x);
    }
}

/// Quadratic form `v^T * M * v` where `M` is `p x p` row-major.
pub(crate) fn quad_form(v: &[f64], m: &[f64], p: usize) -> Result<f64> {
    if v.len() != p || m.len() != p * p {
        return Err(MediateError::DimensionMismatch(format!(
            "quad_form dimensions mismatch: v len {}, m len {}, p={p}",
            v.len(),
            m.len()
        )));
    }
    let mut acc = 0.0;
    for i in 0..p {
        let vi = v[i];
        let row = &m[i * p..(i + 1) * p];
        let row_dot: f64 = row.iter().zip(v.iter()).map(|(&mij, &vj)| mij * vj).sum();
        acc += vi * row_dot;
    }
    Ok(acc)
}

/// Matrix product `A * B * A^T` where `A` is `m x p` and `B` is `p x p`, returning `m x m`.
pub(crate) fn sandwich_aba_t(a: &[f64], m: usize, p: usize, b: &[f64]) -> Result<Vec<f64>> {
    if a.len() != m * p || b.len() != p * p {
        return Err(MediateError::DimensionMismatch(
            "sandwich_aba_t dimension mismatch".to_string(),
        ));
    }
    let mut ab = vec![0.0; m * p];
    for i in 0..m {
        let a_row = &a[i * p..(i + 1) * p];
        for j in 0..p {
            let mut sum = 0.0;
            for k in 0..p {
                sum += a_row[k] * b[k * p + j];
            }
            ab[i * p + j] = sum;
        }
    }
    let mut out = vec![0.0; m * m];
    for i in 0..m {
        let ab_row = &ab[i * p..(i + 1) * p];
        for j in i..m {
            let a_row_j = &a[j * p..(j + 1) * p];
            let val = dot(ab_row, a_row_j);
            out[i * m + j] = val;
            out[j * m + i] = val;
        }
    }
    Ok(out)
}

/// Computes lower-triangular Cholesky factor `L` of symmetric positive-definite `p x p` matrix `A`.
pub(crate) fn cholesky(a: &[f64], p: usize) -> Result<Vec<f64>> {
    if a.len() != p * p {
        return Err(MediateError::DimensionMismatch(format!(
            "cholesky expects {} elements, got {}",
            p * p,
            a.len()
        )));
    }
    let mut l = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut sum = a[i * p + j];
            for k in 0..j {
                sum -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(MediateError::SingularMatrix(format!(
                        "matrix is not positive definite at pivot {i} (diag={sum:.3e})"
                    )));
                }
                l[i * p + j] = sum.sqrt();
            } else {
                l[i * p + j] = sum / l[j * p + j];
            }
        }
    }
    Ok(l)
}

/// Solves `A * x = b` given lower Cholesky factor `L` of `A = L * L^T`.
pub(crate) fn cholesky_solve_with_factor(l: &[f64], p: usize, b: &[f64]) -> Result<Vec<f64>> {
    if l.len() != p * p || b.len() != p {
        return Err(MediateError::DimensionMismatch(
            "cholesky_solve dimension mismatch".to_string(),
        ));
    }
    let mut y = vec![0.0; p];
    for i in 0..p {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * p + k] * y[k];
        }
        y[i] = sum / l[i * p + i];
    }
    let mut x = vec![0.0; p];
    for i in (0..p).rev() {
        let mut sum = y[i];
        for k in (i + 1)..p {
            sum -= l[k * p + i] * x[k];
        }
        x[i] = sum / l[i * p + i];
    }
    Ok(x)
}

/// Inverts an SPD matrix `A` given its lower Cholesky factor `L`.
pub(crate) fn cholesky_invert_with_factor(l: &[f64], p: usize) -> Result<Vec<f64>> {
    if l.len() != p * p {
        return Err(MediateError::DimensionMismatch(
            "cholesky_invert dimension mismatch".to_string(),
        ));
    }
    let mut inv_l = vec![0.0; p * p];
    for i in 0..p {
        inv_l[i * p + i] = 1.0 / l[i * p + i];
        for j in (i + 1)..p {
            let mut sum = 0.0;
            for k in i..j {
                sum -= l[j * p + k] * inv_l[k * p + i];
            }
            inv_l[j * p + i] = sum / l[j * p + j];
        }
    }
    let mut inv = vec![0.0; p * p];
    for i in 0..p {
        for j in i..p {
            let mut sum = 0.0;
            for k in j..p {
                sum += inv_l[k * p + i] * inv_l[k * p + j];
            }
            inv[i * p + j] = sum;
            inv[j * p + i] = sum;
        }
    }
    Ok(inv)
}

/// Weighted least squares by column-scaled, column-pivoted Householder QR.
/// Preserve the original coefficient order, including in the inverse bread.
pub(crate) fn weighted_qr(
    x: &[f64],
    p: usize,
    w: &[f64],
    y: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = y.len();
    let root: Vec<_> = w.iter().map(|v| v.sqrt()).collect();
    let mut rhs: Vec<_> = y.iter().zip(&root).map(|(v, r)| v * r).collect();
    let mut cols: Vec<Vec<f64>> = (0..p)
        .map(|j| {
            x.chunks_exact(p)
                .zip(&root)
                .map(|(row, r)| row[j] * r)
                .collect()
        })
        .collect();
    let mut order: Vec<_> = (0..p).collect();
    let mut scale = vec![0.0; p];
    for (col, s) in cols.iter_mut().zip(&mut scale) {
        *s = col.iter().map(|v| v.abs()).fold(0., f64::max);
        if *s > 0. {
            for v in col {
                *v /= *s;
            }
        }
    }
    let mut tol = 0.;
    for k in 0..p {
        let mut pivot = k;
        let mut norm2 = 0.;
        for (j, col) in cols.iter().enumerate().skip(k) {
            let norm = dot(&col[k..], &col[k..]);
            if norm > norm2 {
                pivot = j;
                norm2 = norm;
            }
        }
        cols.swap(pivot, k);
        order.swap(pivot, k);
        if k == 0 {
            tol = f64::EPSILON * n as f64 * norm2.sqrt();
        }
        if !norm2.is_finite() || norm2.sqrt() <= tol {
            return Err(MediateError::SingularMatrix(format!(
                "pivoted QR rank {k}/{p}, aliased design columns {:?} (zero based)",
                &order[k..]
            )));
        }
        let (left, right) = cols.split_at_mut(k + 1);
        let v = &mut left[k][k..];
        let diag = -norm2.sqrt().copysign(v[0]);
        v[0] -= diag;
        let factor = 2. / dot(v, v);
        for col in right.iter_mut().chain(std::iter::once(&mut rhs)) {
            let z = &mut col[k..];
            let c = factor * dot(v, z);
            for (a, b) in z.iter_mut().zip(v.iter()) {
                *a -= c * b;
            }
        }
        v[0] = diag;
    }
    let mut beta = vec![0.; p];
    let mut inv = vec![0.; p * p];
    for i in (0..p).rev() {
        for j in i..p {
            let mut z = if i == j { 1. } else { 0. };
            for k in i + 1..=j {
                z -= cols[k][i] * inv[k * p + j];
            }
            inv[i * p + j] = z / cols[i][i];
        }
        beta[order[i]] = dot(&inv[i * p..(i + 1) * p], &rhs[..p]) / scale[order[i]];
    }
    let mut bread = vec![0.; p * p];
    for (i, &a) in order.iter().enumerate() {
        for (j, &b) in order.iter().enumerate() {
            bread[a * p + b] =
                dot(&inv[i * p..(i + 1) * p], &inv[j * p..(j + 1) * p]) / scale[a] / scale[b];
        }
    }
    if beta.iter().chain(&bread).any(|v| !v.is_finite()) {
        return Err(MediateError::NumericalError("nonfinite QR solution".into()));
    }
    Ok((beta, bread))
}
