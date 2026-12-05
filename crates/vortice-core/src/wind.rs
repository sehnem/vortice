// SPDX-License-Identifier: AGPL-3.0-or-later
//! Wind direction statistics over per-sample directions in degrees.

use std::f64::consts::PI;

/// Sums of `−cos` and `−sin` of the valid directions, left to right, and their count.
fn negated_unit_sums(directions: &[f64]) -> (f64, f64, usize) {
    let (mut c, mut s, mut n) = (0.0_f64, 0.0_f64, 0usize);
    for &d in directions {
        if !d.is_nan() {
            n += 1;
            let rad = d * (PI / 180.0);
            c -= rad.cos();
            s -= rad.sin();
        }
    }
    (c, s, n)
}

/// Circular mean direction in degrees, [0, 360); NaN without valid samples.
pub fn mean_direction(directions: &[f64]) -> f64 {
    let (c, s, n) = negated_unit_sums(directions);
    if n == 0 {
        return f64::NAN;
    }
    let (cm, sm) = (c / n as f64, s / n as f64);
    (sm.atan2(cm) + PI) * (180.0 / PI)
}

/// Standard deviation of direction, degrees (Yamartino 1984, eq. 6):
/// `σ = asin(ε) (1 + b ε³)`, `ε = √(1 − (c̄² + s̄²))`, `b = 2/√3 − 1`.
pub fn direction_stdev(directions: &[f64]) -> f64 {
    direction_stdev_with(directions, yamartino_b(false))
}

/// [`direction_stdev`] with the exact `b` (compensated numerics, D3).
pub fn direction_stdev_exact(directions: &[f64]) -> f64 {
    direction_stdev_with(directions, yamartino_b(true))
}

fn direction_stdev_with(directions: &[f64], b: f64) -> f64 {
    direction_stats(directions, b).1
}

/// [`mean_direction`] and the Yamartino standard deviation with coefficient `b`, from
/// one pass of the unit-vector sums.
pub fn direction_stats(directions: &[f64], b: f64) -> (f64, f64) {
    let (c, s, n) = negated_unit_sums(directions);
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let (cm, sm) = (c / n as f64, s / n as f64);
    let mean = (sm.atan2(cm) + PI) * (180.0 / PI);
    let eps = (1.0_f64 - (cm * cm + sm * sm)).max(0.0).sqrt();
    let sd = (eps.min(1.0).asin() * (1.0 + b * eps * eps * eps)) * (180.0 / PI);
    (mean, sd)
}

/// Yamartino's `b = 2/√3 − 1` rounded to float32, as the reference computes it
/// (master plan §8, D3); `exact` gives the float64 value (compensated numerics).
pub fn yamartino_b(exact: bool) -> f64 {
    if exact {
        2.0 / 3.0_f64.sqrt() - 1.0
    } else {
        (2.0_f32 / 3.0_f32.sqrt() - 1.0_f32) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_across_north() {
        let m = mean_direction(&[350.0, 10.0]);
        assert!(m < 1e-9 || (360.0 - m) < 1e-9, "{m}");
    }

    #[test]
    fn constant_direction_has_zero_spread() {
        assert!(direction_stdev(&[90.0; 10]) < 1e-6);
    }

    #[test]
    fn no_samples_is_nan() {
        assert!(mean_direction(&[f64::NAN]).is_nan());
        assert!(direction_stdev(&[]).is_nan());
    }
}
