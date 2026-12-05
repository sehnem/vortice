// SPDX-License-Identifier: AGPL-3.0-or-later
//! Moving-trend detrending (Rannik & Vesala 1999; McMillen 1988): the running mean
//! and the exponentially weighted average. Both start with the cumulative mean of the
//! first `window` samples; a missing sample carries the previous trend forward. The
//! linear detrend lives with the statistical tests (`tests_vm97::linear_detrend`).

/// Fluctuations `x − trend`, NaN where either is missing.
fn fluctuations(x: &[f64], trend: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(trend)
        .map(|(&v, &t)| {
            if v.is_nan() || t.is_nan() {
                f64::NAN
            } else {
                v - t
            }
        })
        .collect()
}

/// Cumulative mean of the first `window` samples (NaN before the first valid one).
fn warmup(x: &[f64], window: usize, trend: &mut [f64]) {
    let (mut sum, mut cnt) = (0.0_f64, 0usize);
    for (i, &v) in x.iter().enumerate().take(window) {
        if !v.is_nan() {
            sum += v;
            cnt += 1;
        }
        trend[i] = if cnt != 0 { sum / cnt as f64 } else { f64::NAN };
    }
}

/// The nearest valid trend in the `window` samples before `i`.
fn previous_trend(trend: &[f64], i: usize, window: usize) -> Option<usize> {
    (1..=window).map(|b| i - b).find(|&r| !trend[r].is_nan())
}

/// Running mean over `window` samples, updated recursively by
/// `trend += (x_i − x_{i−window}) / window` while both samples are valid.
pub fn running_mean(x: &[f64], window: usize) -> Vec<f64> {
    let n = x.len();
    let mut trend = vec![f64::NAN; n];
    warmup(x, window, &mut trend);
    for i in window..n {
        let (xi, old) = (x[i], x[i - window]);
        trend[i] = if !xi.is_nan() && !old.is_nan() {
            previous_trend(&trend, i, window)
                .map_or(f64::NAN, |r| trend[r] + (xi - old) / window as f64)
        } else {
            trend[i - 1]
        };
    }
    fluctuations(x, &trend)
}

/// Exponentially weighted average `trend_i = b·trend_prev + (1 − b)·x_i`, with
/// `b = exp(−Δt/τ)`.
pub fn exponential(x: &[f64], window: usize, b: f64) -> Vec<f64> {
    let n = x.len();
    let mut trend = vec![f64::NAN; n];
    warmup(x, window, &mut trend);
    for i in window..n {
        let xi = x[i];
        if xi.is_nan() {
            trend[i] = trend[i - 1];
        } else if let Some(r) = previous_trend(&trend, i, window) {
            trend[i] = b * trend[r] + (1.0 - b) * xi;
        }
    }
    fluctuations(x, &trend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_has_no_fluctuations() {
        let x = vec![3.5; 500];
        assert!(running_mean(&x, 50).iter().all(|&p| p == 0.0));
        assert!(exponential(&x, 50, 0.9).iter().all(|p| p.abs() < 1e-12));
    }

    #[test]
    fn a_gap_carries_the_trend() {
        let mut x: Vec<f64> = (0..200).map(|i| i as f64).collect();
        x[120] = f64::NAN;
        let p = running_mean(&x, 20);
        assert!(p[120].is_nan());
        assert!(!p[121].is_nan());
    }
}
