// SPDX-License-Identifier: AGPL-3.0-or-later
//! Random flux uncertainty kernels (plan 11, QC-4).

use crate::timelag::{lagged_covariance, lagged_covariances};

/// Cross-correlation of `w` and `x` at lags 0..=max_lag (x delayed), normalized by
/// the lag-0 covariance; all NaN when that covariance is NaN or zero.
///
/// With `stop_below`, lags are computed in groups only until one is NaN or below it
/// (the integral time scale integrates up to that crossing); later lags stay NaN.
pub fn cross_correlation(
    w: &[f64],
    x: &[f64],
    max_lag: usize,
    stop_below: Option<f64>,
) -> Vec<f64> {
    let n = w.len();
    let mut seq = vec![f64::NAN; max_lag + 1];
    let c0 = lagged_covariance(w, x);
    if c0.is_nan() || c0 == 0.0 {
        return seq;
    }
    seq[0] = 1.0;
    let last = max_lag.min(n.saturating_sub(1));
    // Groups grow so a slow decay costs few kernel calls.
    let mut lag = 1;
    let mut group = 16;
    while lag <= last {
        let hi = (lag + group).min(last + 1);
        for (k, c) in lagged_covariances(w, x, lag..hi).into_iter().enumerate() {
            seq[lag + k] = c / c0;
        }
        if let Some(cut) = stop_below
            && seq[lag..hi].iter().any(|r| r.is_nan() || *r < cut)
        {
            break;
        }
        lag = hi;
        group *= 2;
    }
    seq
}

/// Variance of the covariance estimate (Finkelstein & Sims 2001, eq. 8) summed over
/// lags −m..m, before dividing by the sample count; also the number of lags skipped.
pub fn finkelstein_sims(w: &[f64], x: &[f64], m: usize) -> (f64, usize) {
    finkelstein_sims_many(w, &[x], &[m])[0]
}

/// [`finkelstein_sims`] of several scalars against the same `w`, whose autocovariance
/// sequence is computed once up to the largest `m` (plan 16, P6).
pub fn finkelstein_sims_many(w: &[f64], xs: &[&[f64]], ms: &[usize]) -> Vec<(f64, usize)> {
    let n = w.len();
    let last = |m: usize| m.min(n.saturating_sub(1)) + 1;
    let ww0 = lagged_covariance(w, w);
    let ww_all = lagged_covariances(w, w, 1..last(ms.iter().copied().max().unwrap_or(0)));
    xs.iter()
        .zip(ms)
        .map(|(&x, &m)| {
            let xx0 = lagged_covariance(x, x);
            let wx0 = lagged_covariance(w, x);
            let mut var = if !ww0.is_nan() && !xx0.is_nan() && !wx0.is_nan() {
                ww0 * xx0 + wx0 * wx0
            } else {
                0.0
            };
            let hi = last(m);
            let ww = &ww_all[..hi - 1];
            let xx = lagged_covariances(x, x, 1..hi);
            let wx = lagged_covariances(w, x, 1..hi);
            let xw = lagged_covariances(x, w, 1..hi);
            // Lags at or beyond n have no overlap.
            let mut skipped = m + 1 - hi;
            for k in 0..hi - 1 {
                let (ww, xx, wx, xw) = (ww[k], xx[k], wx[k], xw[k]);
                if !ww.is_nan() && !xx.is_nan() && !wx.is_nan() && !xw.is_nan() {
                    var += 2.0 * ww * xx + 2.0 * wx * xw;
                } else {
                    skipped += 1;
                }
            }
            (var, skipped)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(n: usize, seed: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                if (i + seed) % 41 == 0 {
                    f64::NAN
                } else {
                    (((i * 7919 + seed * 31) % 1013) as f64 - 506.0) * 1e-2
                        + (i as f64 * 0.05).sin()
                }
            })
            .collect()
    }

    #[test]
    fn finkelstein_sims_equals_the_sum_lag_by_lag() {
        let (w, x) = (series(600, 1), series(600, 2));
        for m in [0, 1, 5, 64, 599, 600, 700] {
            let n = w.len();
            let lc = |a: &[f64], b: &[f64], lag: usize| lagged_covariance(&a[..n - lag], &b[lag..]);
            let (ww0, xx0, wx0) = (lc(&w, &w, 0), lc(&x, &x, 0), lc(&w, &x, 0));
            let mut var = ww0 * xx0 + wx0 * wx0;
            let mut skipped = 0;
            for lag in 1..=m {
                if lag >= n {
                    skipped += 1;
                    continue;
                }
                let (ww, xx, wx, xw) = (
                    lc(&w, &w, lag),
                    lc(&x, &x, lag),
                    lc(&w, &x, lag),
                    lc(&x, &w, lag),
                );
                if ww.is_nan() || xx.is_nan() || wx.is_nan() || xw.is_nan() {
                    skipped += 1;
                } else {
                    var += 2.0 * ww * xx + 2.0 * wx * xw;
                }
            }
            let (v, s) = finkelstein_sims(&w, &x, m);
            assert_eq!((v.to_bits(), s), (var.to_bits(), skipped), "m {m}");
        }
    }

    #[test]
    fn a_shared_w_sequence_gives_the_bits_of_separate_calls() {
        let w = series(800, 1);
        let xs: Vec<Vec<f64>> = (2..5).map(|s| series(800, s)).collect();
        let refs: Vec<&[f64]> = xs.iter().map(|x| &x[..]).collect();
        let ms = [40, 0, 900];
        let many = finkelstein_sims_many(&w, &refs, &ms);
        for k in 0..3 {
            let one = finkelstein_sims(&w, refs[k], ms[k]);
            assert_eq!((many[k].0.to_bits(), many[k].1), (one.0.to_bits(), one.1));
        }
    }

    #[test]
    fn stopping_at_the_crossing_keeps_every_lag_before_it() {
        let (w, x) = (series(3000, 3), series(3000, 4));
        let full = cross_correlation(&w, &x, 300, None);
        let cut = 1.0 / std::f64::consts::E;
        let early = cross_correlation(&w, &x, 300, Some(cut));
        let stop = full
            .iter()
            .position(|r| r.is_nan() || *r < cut)
            .unwrap_or(full.len());
        for lag in 0..=stop.min(300) {
            assert_eq!(early[lag].to_bits(), full[lag].to_bits(), "lag {lag}");
        }
    }

    #[test]
    fn white_noise_decorrelates_after_lag_zero() {
        let w: Vec<f64> = (0..4000)
            .map(|i| ((i * 7919) % 1013) as f64 - 506.0)
            .collect();
        let s = cross_correlation(&w, &w, 3, None);
        assert_eq!(s[0], 1.0);
        assert!(s[1].abs() < 0.2);
    }
}
