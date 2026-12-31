//! Interacted linear mediation for a binary exposure, without covariates.
use crate::{MediateError, Result};

/// Return TE, PNDE, TNIE and their HC0 influence-function standard errors,
/// in that order. With a saturated treatment model only the slope in the
/// treated arm enters TNIE. The two arm means identify TE directly.
pub fn linear_effects(t: &[f64], m: &[f64], y: &[f64]) -> Result<[f64; 6]> {
    let n = t.len();
    if n < 5 || m.len() != n || y.len() != n {
        return Err(MediateError::InvalidInput(
            "expected three equal columns with at least five rows".into(),
        ));
    }
    // Independent accumulators let LLVM vectorize the reductions without
    // reassociating floating point operations across the whole sample.
    let [nt, m0, m1, y0, y1, invalid] = reduce(t, m, y, |a, b, c, s| {
        let u = 1.0 - a;
        s[0] += a;
        s[1] = u.mul_add(b, s[1]);
        s[2] = a.mul_add(b, s[2]);
        s[3] = u.mul_add(c, s[3]);
        s[4] = a.mul_add(c, s[4]);
        s[5] += (a * u).abs();
    });
    let nc = n as f64 - nt;
    if invalid != 0.0 || nt < 2.0 || nc < 2.0 {
        return Err(MediateError::InvalidInput(
            "need a binary 0/1 treatment with at least two rows per arm".into(),
        ));
    }
    let (m0, m1, y0, y1) = (m0 / nc, m1 / nt, y0 / nc, y1 / nt);
    let delta = m1 - m0;
    let te = y1 - y0;
    let [ss0, ss1, cross] = reduce(t, m, y, |a, b, c, s| {
        let x = b - m1;
        s[0] = ((1. - a) * (b - m0)).mul_add(b - m0, s[0]);
        s[1] = (a * x).mul_add(x, s[1]);
        s[2] = (a * x).mul_add(c - y1, s[2]);
    });
    if ss0 <= 0.0 || ss1 <= 0.0 {
        return Err(MediateError::SingularMatrix(
            "constant mediator within a treatment arm".into(),
        ));
    }
    let slope = cross / ss1;
    let nie = delta * slope;
    let wt = nt.recip();
    let wc = nc.recip();
    let ds = delta / ss1;
    let [vt, vd, vi] = reduce(t, m, y, |a, b, c, s| {
        let w = a.mul_add(wt + wc, -wc);
        let dm = b - a.mul_add(delta, m0);
        let dy = c - a.mul_add(te, y0);
        let total = w * dy;
        let indirect = dm * (a * ds).mul_add((-slope).mul_add(dm, dy), w * slope);
        let direct = total - indirect;
        s[0] = total.mul_add(total, s[0]);
        s[1] = direct.mul_add(direct, s[1]);
        s[2] = indirect.mul_add(indirect, s[2]);
    });
    let result = [te, te - nie, nie, vt.sqrt(), vd.sqrt(), vi.sqrt()];
    if result.iter().any(|x| !x.is_finite()) {
        return Err(MediateError::NumericalError(
            "nonfinite observation or moment overflow".into(),
        ));
    }
    Ok(result)
}

#[inline(always)]
fn reduce<const K: usize>(
    t: &[f64],
    m: &[f64],
    y: &[f64],
    f: impl Fn(f64, f64, f64, &mut [f64; K]),
) -> [f64; K] {
    let mut sums = [[0.0; K]; 4];
    let (tt, tr) = t.as_chunks::<4>();
    let (mm, mr) = m.as_chunks::<4>();
    let (yy, yr) = y.as_chunks::<4>();
    for ((a, b), c) in tt.iter().zip(mm).zip(yy) {
        for j in 0..4 {
            f(a[j], b[j], c[j], &mut sums[j]);
        }
    }
    for i in 0..tr.len() {
        f(tr[i], mr[i], yr[i], &mut sums[i]);
    }
    let mut total = [0.0; K];
    for row in sums {
        for k in 0..K {
            total[k] += row[k];
        }
    }
    total
}
