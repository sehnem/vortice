// SPDX-License-Identifier: AGPL-3.0-or-later
//! Angle-of-attack calibration of Gill sonics: Nakai et al. (2006) for the R2/R3
//! family and Nakai & Shimoyama (2012) for the WindMaster, each solving for the true
//! angle of attack by Steffensen's fixed-point iteration; and the WindMaster w-boost
//! gain. Powers go through the C library's `pow`, as the reference's do.

const PI: f64 = std::f64::consts::PI;

/// `x^e` through the C library's `pow`, as the reference's `x**e` computes it. The
/// exponent is hidden from the optimizer, which would otherwise turn `pow(x, 2)` into
/// `x·x`: the two differ in the last bit for about one value in a thousand.
fn pow(x: f64, e: f64) -> f64 {
    x.powf(std::hint::black_box(e))
}

// Nakai et al. (2006): logistic sine error, cubic cosine error.
const PN: [f64; 4] = [0.428727148, 55.59348879, 0.222867784, 0.4882];
const PP: [f64; 4] = [0.570590482, 1610.881585, 0.111150653, 0.972080458];
const Q: [f64; 3] = [1.41546e-6, 8.51092e-4, 1.00672];
const R: f64 = 6.28032;

// Nakai & Shimoyama (2012): polynomials in the angle of attack (highest power first).
const A12: [f64; 6] = [
    -3.19818998552857e-10,
    -2.69824417931343e-8,
    4.16728613218081e-6,
    4.85252964763967e-4,
    1.67354200080193e-2,
    1.0,
];
const B12: [f64; 6] = [
    5.92731123831391e-10,
    1.44129103378194e-7,
    1.20670183305798e-5,
    3.92584527104954e-4,
    3.82901759130896e-3,
    0.0,
];
const C12: [f64; 6] = [
    -1.20804470033571e-9,
    -1.58051314507891e-7,
    -4.95504975706944e-6,
    1.60799801968464e-5,
    1.28143810766839e-3,
    1.0,
];
const D12: [f64; 6] = [
    2.27154016448720e-9,
    3.85646200219364e-7,
    2.03402753902096e-5,
    3.94248403622007e-4,
    9.18428193641156e-4,
    0.0,
];

/// Gill's WindMaster gain on w: 1.166 upward, 1.289 downward.
pub fn w_boost(w: f64) -> f64 {
    if w.is_nan() {
        w
    } else if w >= 0.0 {
        w * 1.166
    } else {
        w * 1.289
    }
}

/// The inverse of [`w_boost`].
pub fn w_unboost(w: f64) -> f64 {
    if w.is_nan() {
        w
    } else if w >= 0.0 {
        w / 1.166
    } else {
        w / 1.289
    }
}

/// Horner evaluation, `y = y·x + c` from zero.
fn polyval(p: &[f64; 6], x: f64) -> f64 {
    let mut y = 0.0_f64;
    for &c in p {
        y = y * x + c;
    }
    y
}

/// Steffensen's acceleration of the fixed point of `g`, to 0.01°.
fn steffensen(aoa: f64, wd: f64, a: f64, g: fn(f64, f64, f64) -> f64) -> f64 {
    let mut x0 = aoa;
    // The iteration converges in a few steps; the cap only guards against a cycle.
    for _ in 0..10_000 {
        let x1 = g(x0, wd, a);
        let x2 = g(x1, wd, a);
        let key = x2 - 2.0 * x1 + x0;
        if key.abs() < 0.01 {
            return x2;
        }
        x0 -= pow(x1 - x0, 2.0) / key;
    }
    x0
}

fn sin_err_06(xx: f64) -> f64 {
    if xx < 0.0 {
        PN[0] / (1.0 + PN[1] * (-PN[2] * (xx + 90.0)).exp()) + PN[3]
    } else {
        -PP[0] / (1.0 + PP[1] * (-PP[2] * xx).exp()) + PP[3]
    }
}

fn cos_err_06(xx: f64, wd: f64) -> f64 {
    let c = xx.clamp(-70.0, 70.0);
    let mut f =
        Q[0] * pow(c, 3.0) + Q[1] * pow(c, 2.0) + Q[2] * c + R * (3.0 * wd * PI / 180.0).sin();
    if xx < -70.0 {
        f = -90.0 * (1.0 - (90.0 + xx) / 20.0) + (90.0 + xx) / 20.0 * f;
    }
    if xx > 70.0 {
        f = 90.0 * (1.0 - (90.0 - xx) / 20.0) + (90.0 - xx) / 20.0 * f;
    }
    (f * PI / 180.0).cos()
}

fn g_06(xx: f64, wd: f64, a: f64) -> f64 {
    let s = sin_err_06(xx);
    let c = cos_err_06(xx, wd);
    ((a * c - 0.0195) / s / (xx * PI / 180.0).cos()).atan() * 180.0 / PI
}

/// Nakai et al. (2006) on one sample.
pub fn nakai_06(u: f64, v: f64, w: f64) -> (f64, f64, f64) {
    if u.is_nan() || v.is_nan() || w.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let ws = (pow(u, 2.0) + pow(v, 2.0)).sqrt();
    let mut aoa = if ws == 0.0 {
        if w >= 0.0 { 90.0 } else { -90.0 }
    } else {
        (w / ws).atan() * 180.0 / PI
    };
    let mut wd = if u > 0.0 {
        180.0
    } else if v < 0.0 {
        360.0
    } else {
        0.0
    };
    if u == 0.0 {
        if v > 0.0 {
            wd = 90.0;
        }
        if v < 0.0 {
            wd = 270.0;
        }
    } else {
        wd -= (v / u).atan() * 180.0 / PI;
    }
    if ws != 0.0 {
        aoa = steffensen(aoa, wd, w / ws, g_06);
    }
    let sinerr = (aoa * PI / 180.0).sin() * sin_err_06(aoa) + 0.0195;
    let coserr = cos_err_06(aoa, wd);
    let nu = u * ((aoa * PI / 180.0).cos() / coserr);
    let nv = v * ((aoa * PI / 180.0).cos() / coserr);
    let nw = if ws != 0.0 {
        (aoa * PI / 180.0).tan() * (pow(nu, 2.0) + pow(nv, 2.0)).sqrt()
    } else {
        w * ((aoa * PI / 180.0).sin() / sinerr)
    };
    (nu, nv, nw)
}

fn sin_err_12(aoa: f64, wd: f64) -> f64 {
    let x = -aoa.abs();
    let wdl = if aoa > 0.0 { wd + 180.0 } else { wd };
    polyval(&A12, x) - polyval(&B12, x) * (3.0 * wdl * PI / 180.0).sin()
}

fn cos_err_12(aoa: f64, wd: f64) -> f64 {
    let x = (-aoa.abs()).max(-70.0);
    let wdl = if aoa > 0.0 { wd + 180.0 } else { wd };
    polyval(&C12, x) + polyval(&D12, x) * (3.0 * wdl * PI / 180.0).sin()
}

fn g_12(xx: f64, wd: f64, a: f64) -> f64 {
    (a * cos_err_12(xx, wd) / sin_err_12(xx, wd)).atan() * 180.0 / PI
}

/// Nakai & Shimoyama (2012) on one sample (w without the WindMaster gain).
pub fn nakai_12(u: f64, v: f64, w: f64) -> (f64, f64, f64) {
    if u.is_nan() || v.is_nan() || w.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let ws = (pow(u, 2.0) + pow(v, 2.0)).sqrt();
    let (mut aoa, wd) = if ws == 0.0 {
        (if w >= 0.0 { 90.0 } else { -90.0 }, 0.0)
    } else {
        let aoa = (w / ws).atan() * 180.0 / PI;
        let c = (u / ws).acos() * 180.0 / PI;
        (aoa, if v >= 0.0 { 180.0 - c } else { 180.0 + c })
    };
    if ws != 0.0 {
        aoa = steffensen(aoa, wd, w / ws, g_12);
    } else {
        aoa = if w > 0.0 { -90.0 } else { 90.0 };
    }
    let (ce, se) = (cos_err_12(aoa, wd), sin_err_12(aoa, wd));
    let (mut u, mut v, mut w) = (u, v, w);
    if ce != 0.0 {
        u /= ce;
        v /= ce;
    }
    if se != 0.0 {
        w /= se;
    }
    (u, v, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boost_round_trip() {
        for w in [-1.3, 0.0, 0.7] {
            assert!((w_unboost(w_boost(w)) - w).abs() < 1e-15);
        }
    }

    #[test]
    fn horizontal_wind_is_nearly_unchanged() {
        let (u, v, w) = nakai_12(3.0, 1.0, 0.0);
        assert!((u - 3.0).abs() < 0.1 && (v - 1.0).abs() < 0.1 && w.abs() < 0.1);
        let (u, _, _) = nakai_06(3.0, 1.0, 0.05);
        assert!((u - 3.0).abs() < 0.3);
    }

    #[test]
    fn a_missing_component_blanks_the_sample() {
        assert!(nakai_06(1.0, f64::NAN, 0.1).0.is_nan());
        assert!(nakai_12(1.0, 1.0, f64::NAN).1.is_nan());
    }
}
