//! Pure-`std` dense linear algebra utilities for regression, IRLS, and delta-method VCEs.

use crate::error::{MediateError, Result};

/// Dot product of two slices of equal length.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Matrix-vector product `A * x` where `A` is `rows x cols` in row-major order.
pub(crate) fn matvec(a: &[f64], rows: usize, cols: usize, x: &[f64]) -> Result<Vec<f64>> {
    if a.len() != rows * cols || x.len() != cols {
        return Err(MediateError::DimensionMismatch(format!(
            "matvec dimensions mismatch: ({rows}x{cols}) with len {} and x len {}",
            a.len(),
            x.len()
        )));
    }
    let mut out = vec![0.0; rows];
    for (r, row_slice) in a.chunks_exact(cols).enumerate() {
        out[r] = dot(row_slice, x);
    }
    Ok(out)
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

/// Computes `X^T W X` and `X^T W y` where `X` is `n x p` row-major.
pub(crate) fn weighted_xtx_xty(
    x: &[f64],
    n: usize,
    p: usize,
    w: &[f64],
    y: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    if x.len() != n * p || w.len() != n || y.len() != n {
        return Err(MediateError::DimensionMismatch(
            "weighted_xtx_xty dimension mismatch".to_string(),
        ));
    }
    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p];
    for i in 0..n {
        let wi = w[i];
        let yi = y[i];
        let row = &x[i * p..(i + 1) * p];
        for j in 0..p {
            let w_xij = wi * row[j];
            xty[j] += w_xij * yi;
            for k in j..p {
                xtx[j * p + k] += w_xij * row[k];
            }
        }
    }
    for j in 0..p {
        for k in 0..j {
            xtx[j * p + k] = xtx[k * p + j];
        }
    }
    Ok((xtx, xty))
}
