//! Special mathematical functions, high-precision normal/bivariate-normal CDFs,
//! quantiles, chi-squared p-values, and Gauss-Hermite / Gauss-Legendre quadrature.

use std::f64::consts::PI;
use std::f64::consts::SQRT_2;

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Standard normal probability density function `phi(z)`.
#[inline]
pub fn norm_pdf(z: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Complementary error function `erfc(x)` using W. J. Cody's rational Chebyshev approximation
/// (accurate to ~15 significant digits across the real line).
#[allow(clippy::excessive_precision)]
pub fn erfc_cody(x: f64) -> f64 {
    let ax = x.abs();
    let result = if ax <= 0.46875 {
        let y = ax * ax;
        let a = [
            3.161_123_743_870_565_60e0,
            1.138_641_541_510_501_56e2,
            3.774_852_376_853_020_21e2,
            3.209_377_589_138_469_47e3,
            1.857_777_061_846_031_53e-1,
        ];
        let b = [
            2.360_129_095_234_412_09e1,
            2.440_246_379_344_441_73e2,
            1.282_616_526_077_372_28e3,
            2.844_236_833_439_170_62e3,
        ];
        let xnum = (((a[4] * y + a[0]) * y + a[1]) * y + a[2]) * y + a[3];
        let xden = (((y + b[0]) * y + b[1]) * y + b[2]) * y + b[3];
        let erf_ax = ax * (xnum / xden);
        if x >= 0.0 {
            1.0 - erf_ax
        } else {
            1.0 + erf_ax
        }
    } else if ax <= 4.0 {
        let c = [
            5.641_884_969_886_700_89e-1,
            8.883_149_794_388_375_94e0,
            6.611_919_063_714_162_95e1,
            2.986_351_381_974_001_31e2,
            8.819_522_212_417_690_90e2,
            1.712_047_612_634_070_58e3,
            2.051_078_377_826_071_47e3,
            1.230_339_354_797_997_25e3,
            2.153_115_354_744_038_46e-8,
        ];
        let d = [
            1.574_492_611_070_983_47e1,
            1.176_939_508_913_124_99e2,
            5.371_811_018_620_098_58e2,
            1.621_389_574_566_690_19e3,
            3.290_799_235_733_459_63e3,
            4.362_619_090_143_247_16e3,
            3.439_367_674_143_721_64e3,
            1.230_339_354_803_749_42e3,
        ];
        let mut xnum = c[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + c[i]) * ax;
            xden = (xden + d[i]) * ax;
        }
        let temp = (xnum + c[7]) / (xden + d[7]);
        let erfc_ax = (-ax * ax).exp() * temp;
        if x >= 0.0 {
            erfc_ax
        } else {
            2.0 - erfc_ax
        }
    } else if ax < 26.6 {
        let p = [
            3.053_266_349_612_323_44e-1,
            3.603_448_999_498_044_39e-1,
            1.257_817_261_112_292_46e-1,
            1.608_378_514_874_227_66e-2,
            6.587_491_615_298_378_03e-4,
            1.631_538_713_730_209_78e-2,
        ];
        let q = [
            2.568_520_192_289_822_35e0,
            1.872_952_849_923_460_47e0,
            5.279_051_029_514_284_12e-1,
            6.051_834_131_244_131_91e-2,
            2.335_204_976_268_691_85e-3,
        ];
        let y = 1.0 / (ax * ax);
        let mut xnum = p[5] * y;
        let mut xden = y;
        for i in 0..4 {
            xnum = (xnum + p[i]) * y;
            xden = (xden + q[i]) * y;
        }
        let temp = y * (xnum + p[4]) / (xden + q[4]);
        let erfc_ax = (-ax * ax).exp() * (0.564_189_583_547_756_287 - temp) / ax;
        if x >= 0.0 {
            erfc_ax
        } else {
            2.0 - erfc_ax
        }
    } else if x >= 0.0 {
        0.0
    } else {
        2.0
    };
    result.clamp(0.0, 2.0)
}

/// Standard normal cumulative distribution function `Phi(z)`.
#[inline]
pub fn norm_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    (0.5 * erfc_cody(-z / SQRT_2)).clamp(0.0, 1.0)
}

/// Inverse standard normal CDF `Phi^{-1}(p)` using Acklam's rational approximation
/// polished by two Newton-Halley steps against Cody's `erfc` (~1e-15 accuracy).
#[allow(clippy::excessive_precision)]
pub fn inv_norm_cdf(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p > 0.5 {
        return -inv_norm_cdf(1.0 - p);
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    let mut z = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    };

    // Two Halley steps for full IEEE-754 accuracy
    for _ in 0..2 {
        let err = norm_cdf(z) - p;
        let pdf = norm_pdf(z).max(1e-300);
        let u = err / pdf;
        z -= u / (1.0 + 0.5 * z * u);
    }
    z
}

/// Logistic sigmoid function `1 / (1 + exp(-x))` numerically stabilized.
#[inline]
pub fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Log-gamma function `ln(Gamma(x))` for `x > 0` using Lanczos approximation.
#[allow(clippy::excessive_precision)]
pub fn ln_gamma(x: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return PI.ln() - (PI * x).sin().ln() - ln_gamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Regularized upper incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)`,
/// used for chi-squared survival p-values.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        // Series representation for P(a, x)
        let mut ap = a;
        let mut del = 1.0 / a;
        let mut sum = del;
        for _ in 0..100_000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - ln_gamma(a)).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Continued fraction for Q(a, x) (Lentz method)
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..100_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        ((-x + a * x.ln() - ln_gamma(a)).exp() * h).clamp(0.0, 1.0)
    }
}

/// Two-sided normal p-value for z-statistic `z`.
#[inline]
pub fn two_sided_z_pvalue(z: f64) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    erfc_cody(z.abs() / SQRT_2).clamp(0.0, 1.0)
}

/// Chi-squared survival p-value `P(Chi2_df >= stat)`.
#[inline]
pub fn chi2_pvalue(stat: f64, df: usize) -> f64 {
    if df == 0 || !stat.is_finite() {
        return f64::NAN;
    }
    gamma_q(0.5 * df as f64, 0.5 * stat.max(0.0))
}

/// Computes `n`-point probabilists' Gauss-Hermite quadrature nodes and weights
/// such that `E[f(Z)] = sum_k w_k f(z_k)` for `Z ~ N(0, 1)` (with `sum w_k = 1`).
/// Uses Golub-Welsch symmetric tridiagonal QR iteration.
pub(crate) fn gauss_hermite_probabilists(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n <= 1 {
        return (vec![0.0], vec![1.0]);
    }
    // Symmetric tridiagonal Jacobi matrix with diagonal d[i]=0 and off-diagonal off[i]=sqrt(i+1)
    let mut d = vec![0.0_f64; n];
    let mut off = vec![0.0_f64; n];
    for (k, item) in off.iter_mut().enumerate().take(n - 1) {
        *item = ((k + 1) as f64).sqrt();
    }
    // First component of eigenvectors (initially identity matrix's row 0)
    let mut z0 = vec![0.0_f64; n];
    z0[0] = 1.0;

    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if off[m].abs() <= 1e-15 * dd + 1e-300 {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 80 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * off[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + off[l] / (g + r.copysign(g));
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut broken = false;
            for i in (l..m).rev() {
                let f = s * off[i];
                let b = c * off[i];
                r = f.hypot(g);
                off[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    off[m] = 0.0;
                    broken = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                // Update first row of eigenvector matrix
                let z_i1 = z0[i + 1];
                let z_i = z0[i];
                z0[i + 1] = s * z_i + c * z_i1;
                z0[i] = c * z_i - s * z_i1;
            }
            if broken {
                continue;
            }
            d[l] -= p;
            off[l] = g;
            off[m] = 0.0;
        }
    }

    let mut pairs: Vec<(f64, f64)> = d
        .into_iter()
        .zip(z0)
        .map(|(node, v)| (node, v * v))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let w_sum: f64 = pairs.iter().map(|(_, w)| *w).sum();
    let nodes = pairs.iter().map(|(x, _)| *x).collect();
    let weights = pairs.iter().map(|(_, w)| *w / w_sum).collect();
    (nodes, weights)
}

/// 16-point Gauss-Legendre nodes & weights on `[-1, 1]`.
const GL16_X: [f64; 8] = [
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_37,
    0.617_876_244_402_643_7,
    0.755_404_408_355_003_1,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];
const GL16_W: [f64; 8] = [
    0.189_450_610_455_068_5,
    0.182_603_415_044_923_58,
    0.169_156_519_395_002_54,
    0.149_595_988_816_576_74,
    0.124_628_971_255_533_88,
    0.095_158_511_682_492_79,
    0.062_253_523_938_647_894,
    0.027_152_459_411_754_096,
];

/// Standard bivariate normal CDF `P(X <= a, Y <= b)` with `Corr(X, Y) = rho in [-1, 1]`.
/// Uses singularity-free `r = sin(theta)` integration via 16-point Gauss-Legendre quadrature.
pub fn bivariate_norm_cdf(a: f64, b: f64, rho: f64) -> f64 {
    if a.is_nan() || b.is_nan() || rho.is_nan() {
        return f64::NAN;
    }
    if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
        return 0.0;
    }
    if a == f64::INFINITY {
        return norm_cdf(b);
    }
    if b == f64::INFINITY {
        return norm_cdf(a);
    }
    let pa = norm_cdf(a);
    let pb = norm_cdf(b);
    if rho >= 1.0 {
        return pa.min(pb);
    }
    if rho <= -1.0 {
        return (pa + pb - 1.0).max(0.0);
    }
    if rho.abs() < 1e-15 {
        return pa * pb;
    }
    let theta_max = rho.asin();
    let half = 0.5 * theta_max;
    let a2b2 = a * a + b * b;
    let ab2 = 2.0 * a * b;
    let mut sum = 0.0;
    for i in 0..8 {
        for &sign in &[-1.0, 1.0] {
            let theta = half * (1.0 + sign * GL16_X[i]);
            let (s, c) = theta.sin_cos();
            let c2 = c * c;
            if c2 > 1e-30 {
                let expo = -(a2b2 - ab2 * s) / (2.0 * c2);
                if expo > -700.0 {
                    sum += GL16_W[i] * expo.exp();
                }
            }
        }
    }
    let integral = half * sum / (2.0 * PI);
    (pa * pb + integral).clamp(0.0, 1.0)
}
