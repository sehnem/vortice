// SPDX-License-Identifier: AGPL-3.0-or-later
//! Time-lag search by covariance maximization (plan 08, COR-10).

/// Covariance of `x` and `y` over the rows where both are valid, `Σxy/n − x̄ȳ` with
/// the sums left to right; NaN without a valid row.
pub fn lagged_covariance(x: &[f64], y: &[f64]) -> f64 {
    let (mut s1, mut s2, mut s12, mut n) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&a, &b) in x.iter().zip(y) {
        let ok = !a.is_nan() & !b.is_nan();
        let (t1, t2) = if ok { (a, b) } else { (0.0, 0.0) };
        s1 += t1;
        s2 += t2;
        s12 += t1 * t2;
        n += if ok { 1.0 } else { 0.0 };
    }
    if n == 0.0 {
        f64::NAN
    } else {
        s12 / n - (s1 / n) * (s2 / n)
    }
}

/// Lags summed side by side in [`lagged_covariances`].
const LAG_LANES: usize = 4;

/// [`lagged_covariance`] of `x[..n−lag]` and `y[lag..]` (y delayed) for every lag in
/// `lags`, the same bits as one call per lag. Four consecutive lags advance together:
/// at sample `k` they read `y[k+lag]`, contiguous across the lags, and each lag's sums
/// still run left to right over `k` (plan 16, P3).
///
/// Why the bits are the same: a sum starts at +0 and so is never −0, and adding ±0 to
/// it changes nothing; so a sample with `x[k]` missing can be skipped, and a missing
/// `y` can enter as `y = 0` with weight 0 (`x·0` is ±0). That needs finite values
/// (`∞·0` is NaN): with an infinity the pairs are tested one by one instead.
pub fn lagged_covariances(x: &[f64], y: &[f64], lags: std::ops::Range<usize>) -> Vec<f64> {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    let finite = |v: &[f64]| v.iter().all(|e| e.is_finite() || e.is_nan());
    if !finite(x) || !finite(y) {
        return lags
            .map(|lag| lagged_covariance(&x[..n.saturating_sub(lag)], &y[lag.min(n)..]))
            .collect();
    }
    let zy: Vec<f64> = y
        .iter()
        .map(|&b| if b.is_nan() { 0.0 } else { b })
        .collect();
    let my: Vec<f64> = y
        .iter()
        .map(|&b| if b.is_nan() { 0.0 } else { 1.0 })
        .collect();
    let mut out = Vec::with_capacity(lags.len());
    let mut lag0 = lags.start;
    while lag0 < lags.end {
        let k = LAG_LANES.min(lags.end - lag0);
        let (mut s1, mut s2) = ([0.0_f64; LAG_LANES], [0.0_f64; LAG_LANES]);
        let (mut s12, mut cnt) = ([0.0_f64; LAG_LANES], [0.0_f64; LAG_LANES]);
        // Samples every lane of a full group has: `k + lag0 + LAG_LANES − 1 < n`.
        let common = if k == LAG_LANES {
            n.saturating_sub(lag0 + LAG_LANES - 1)
        } else {
            0
        };
        for (i, &a) in x[..common].iter().enumerate() {
            if a.is_nan() {
                continue;
            }
            let zs: &[f64; LAG_LANES] = zy[i + lag0..i + lag0 + LAG_LANES].try_into().unwrap();
            let ms: &[f64; LAG_LANES] = my[i + lag0..i + lag0 + LAG_LANES].try_into().unwrap();
            for l in 0..LAG_LANES {
                s1[l] += a * ms[l];
                s2[l] += zs[l];
                s12[l] += a * zs[l];
                cnt[l] += ms[l];
            }
        }
        for l in 0..k {
            let lag = lag0 + l;
            for i in common..n.saturating_sub(lag) {
                let a = x[i];
                if a.is_nan() {
                    continue;
                }
                s1[l] += a * my[i + lag];
                s2[l] += zy[i + lag];
                s12[l] += a * zy[i + lag];
                cnt[l] += my[i + lag];
            }
            let c = cnt[l];
            out.push(if c == 0.0 {
                f64::NAN
            } else {
                s12[l] / c - (s1[l] / c) * (s2[l] / c)
            });
        }
        lag0 += k;
    }
    out
}

/// First differences `x[i] − x[i−1]` (NaN where either is missing; NaN first).
pub fn differences(x: &[f64]) -> Vec<f64> {
    let mut d = vec![f64::NAN; x.len()];
    for i in 1..x.len() {
        if !x[i].is_nan() && !x[i - 1].is_nan() {
            d[i] = x[i] - x[i - 1];
        }
    }
    d
}

/// The lag in `[lo, hi]` samples (scalar `y` delayed against `x`) with the largest
/// absolute covariance; the first such lag wins a tie, and 0 when none is positive.
///
/// `stochastic` correlates first differences instead (stochastic detrending), taken
/// within the overlap of each lag: the overlap's first pair has no difference.
pub fn max_covariance_lag(x: &[f64], y: &[f64], lo: i64, hi: i64, stochastic: bool) -> i64 {
    let n = x.len() as i64;
    let (dx, dy);
    let (x, y, skip) = if stochastic {
        dx = differences(x);
        dy = differences(y);
        (&dx[..], &dy[..], 1usize)
    } else {
        (x, y, 0usize)
    };
    let (mut best, mut lag) = (0.0_f64, 0i64);
    for i in lo..=hi {
        let m = n - i.abs();
        if m <= 0 {
            continue;
        }
        let (m, a) = (m as usize, i.unsigned_abs() as usize);
        let s = skip.min(m);
        let cov = if i < 0 {
            lagged_covariance(&x[a + s..a + m], &y[s..m])
        } else {
            lagged_covariance(&x[s..m], &y[a + s..a + m])
        };
        let c = if cov.is_nan() { 0.0 } else { cov };
        if c.abs() > best {
            best = c.abs();
            lag = i;
        }
    }
    lag
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A noisy series with scattered gaps, negative zeros and exact zeros.
    fn gappy(n: usize, seed: usize, gap_every: usize) -> Vec<f64> {
        (0..n)
            .map(|i| match (i * 7 + seed) % gap_every {
                0 => f64::NAN,
                1 => -0.0,
                2 => 0.0,
                _ => (((i * 7919 + seed * 104_729) % 1013) as f64 - 506.0) * 1e-3,
            })
            .collect()
    }

    #[test]
    fn lag_lanes_give_the_bits_of_one_lag_at_a_time() {
        let (x, y) = (gappy(1000, 1, 37), gappy(1000, 5, 23));
        let mut y_inf = y.clone();
        y_inf[400] = f64::INFINITY;
        for (a, b) in [(&x, &y), (&x, &x), (&x, &y_inf)] {
            for range in [0..1, 0..13, 3..40, 990..1003] {
                let many = lagged_covariances(a, b, range.clone());
                for (k, lag) in range.enumerate() {
                    let one = lagged_covariance(
                        &a[..1000_usize.saturating_sub(lag)],
                        &b[lag.min(1000)..],
                    );
                    assert_eq!(many[k].to_bits(), one.to_bits(), "lag {lag}");
                }
            }
        }
    }

    #[test]
    fn finds_a_known_delay() {
        let x: Vec<f64> = (0..5000)
            .map(|i| ((i * 7919) % 1013) as f64 - 506.0)
            .collect();
        let mut y = vec![0.0; 5000];
        y[7..].copy_from_slice(&x[..4993]);
        assert_eq!(max_covariance_lag(&x, &y, -20, 20, false), 7);
        assert_eq!(max_covariance_lag(&x, &y, -20, 20, true), 7);
    }
}
