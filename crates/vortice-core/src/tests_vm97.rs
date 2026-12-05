// SPDX-License-Identifier: AGPL-3.0-or-later
//! Kernels of the statistical tests of Vickers & Mahrt (1997, sect. 6): amplitude
//! resolution and dropouts (6b, 6c), the linear detrend and moments used by the
//! skewness–kurtosis test (6e), and the Haar discontinuities (6f). Sums run left to
//! right in sample order (`sequential` numerics).

/// Window geometry: windows of `len` samples starting every `step` samples.
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub len: usize,
    pub step: usize,
    pub count: usize,
}

/// Totals of the amplitude-resolution and dropout binning over all windows:
/// `(empty_bins, extreme_dropouts, central_dropouts)`.
pub fn amp_res_dropouts(
    x: &[f64],
    g: Geometry,
    range_sd: f64,
    bins: usize,
    thresh_dw: f64,
    thresh_up: f64,
) -> (i64, i64, i64) {
    let default_binmax = (bins - bins / 10) as i64;
    let (mut mpt, mut ext, mut ctr) = (0i64, 0i64, 0i64);
    let mut amp = vec![0i64; bins];
    let mut drops = vec![0i64; bins];
    for wdw in 0..g.count {
        let rows = &x[g.step * wdw..g.step * wdw + g.len];
        let (mut max_x, mut min_x) = (f64::NEG_INFINITY, f64::INFINITY);
        let (mut any_nan, mut sum) = (false, 0.0_f64);
        for &v in rows {
            any_nan |= v.is_nan();
            max_x = max_x.max(v);
            min_x = min_x.min(v);
            sum += v;
        }
        let mean = sum / g.len as f64;
        if any_nan {
            max_x = f64::NAN;
            min_x = f64::NAN;
        }
        let mut ss = 0.0_f64;
        for &v in rows {
            let d = v - mean;
            ss += d * d;
        }
        let sd = (ss / (g.len - 1) as f64).sqrt();
        let range = max_x - min_x;
        let narrow = range < range_sd * sd;
        let min_int = if narrow {
            min_x
        } else {
            mean - (range_sd / 2.0) * sd
        };
        let int_x = if narrow {
            range / bins as f64
        } else {
            range_sd * sd / bins as f64
        };
        // A NaN width (a window with a missing sample) counts as empty too.
        if int_x.is_nan() || int_x <= 0.0 {
            mpt += bins as i64;
            continue;
        }
        amp.iter_mut().for_each(|v| *v = 0);
        drops.iter_mut().for_each(|v| *v = 0);
        let mut prev: Option<usize> = None;
        let mut any = false;
        for &v in rows {
            let f = ((v - min_int) / int_x).floor();
            if !(f >= 0.0 && f < bins as f64) {
                continue;
            }
            let b = f as usize;
            any = true;
            amp[b] += 1;
            if prev == Some(b) {
                drops[b] += 1;
            }
            prev = Some(b);
        }
        if !any {
            mpt += bins as i64;
            continue;
        }
        mpt += amp.iter().filter(|&&c| c == 0).count() as i64;
        let (mut binmin, mut binmax, mut cum) = (0i64, default_binmax, 0i64);
        let mut found_max = false;
        for (k, &c) in amp.iter().enumerate() {
            cum += c;
            if cum as f64 <= thresh_dw {
                binmin = k as i64 + 1;
            }
            if !found_max && cum as f64 >= thresh_up {
                binmax = k as i64;
                found_max = true;
            }
        }
        if binmin > 0 && binmax >= binmin {
            let (lo, hi) = (binmin as usize, binmax as usize);
            ext += drops[..lo].iter().sum::<i64>() + drops[hi - 1..].iter().sum::<i64>();
            ctr += drops[lo - 1..hi].iter().sum::<i64>();
        }
    }
    (mpt, ext, ctr)
}

/// Linear detrend in chunks of `chunk` samples (the last chunk takes the remainder
/// when shorter than `chunk`). The regression abscissa counts valid samples only, as
/// in the reference; see plan 07's open physics questions (gaps compress time).
pub fn linear_detrend(x: &[f64], chunk: usize) -> Vec<f64> {
    let n = x.len();
    let mut primes = vec![f64::NAN; n];
    let mut chunks = 0usize;
    loop {
        let (lo, hi) = if n < chunk {
            (0, n)
        } else {
            chunks += 1;
            let lo = (chunks - 1) * chunk;
            let remaining = n.saturating_sub(chunks * chunk);
            (
                lo,
                if remaining >= chunk {
                    chunks * chunk
                } else {
                    n
                },
            )
        };
        let (mut sx1, mut sx2, mut st, mut st2, mut nn) = (0.0, 0.0, 0.0, 0.0, 0usize);
        for &v in &x[lo..hi] {
            if !v.is_nan() {
                let t = nn as f64;
                sx1 += v * t;
                sx2 += v;
                st += t;
                st2 += t * t;
                nn += 1;
            }
        }
        if nn != 0 {
            let nf = nn as f64;
            let mean = sx2 / nf;
            let b = (sx1 - sx2 * st / nf) / (st2 - st * st / nf);
            for (m, i) in (lo..hi).enumerate() {
                let v = x[i];
                if !v.is_nan() {
                    let trend = mean + b * (m as f64 - st / nf);
                    if !trend.is_nan() {
                        primes[i] = v - trend;
                    }
                }
            }
        }
        if hi == n {
            break;
        }
    }
    primes
}

/// Mean with the residual correction, left to right; NaN without valid samples.
pub fn mean_corrected(x: &[f64]) -> f64 {
    let (mut sum, mut n) = (0.0_f64, 0.0_f64);
    for &v in x {
        sum += if v.is_nan() { 0.0 } else { v };
        n += if v.is_nan() { 0.0 } else { 1.0 };
    }
    if n == 0.0 {
        return f64::NAN;
    }
    let raw = sum / n;
    let mut corr = 0.0_f64;
    for &v in x {
        corr += if v.is_nan() { 0.0 } else { v - raw };
    }
    raw + corr / n
}

/// N−1 standard deviation about `mean`.
pub fn stdev_about(x: &[f64], mean: f64) -> f64 {
    if mean.is_nan() {
        return f64::NAN;
    }
    let (mut ss, mut n) = (0.0_f64, 0.0_f64);
    for &v in x {
        let d = if v.is_nan() { 0.0 } else { v - mean };
        ss += d * d;
        n += if v.is_nan() { 0.0 } else { 1.0 };
    }
    if n < 2.0 {
        f64::NAN
    } else {
        (ss / (n - 1.0)).sqrt()
    }
}

/// Skewness and kurtosis of fluctuations about zero, `Σx³ / (σ σ σ (n−1))` and
/// `Σx⁴ / (σ σ σ σ (n−1))`, the products taken left to right.
pub fn skewness_kurtosis(x: &[f64], sd: f64) -> (f64, f64) {
    if sd.is_nan() || sd == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let (mut s3, mut s4, mut n) = (0.0_f64, 0.0_f64, 0usize);
    for &v in x {
        if !v.is_nan() {
            n += 1;
            let v2 = v * v;
            s3 += v2 * v;
            s4 += v2 * v2;
        }
    }
    if n < 2 {
        return (f64::NAN, f64::NAN);
    }
    let d = (n - 1) as f64;
    (s3 / (sd * sd * sd * d), s4 / (sd * sd * sd * sd * d))
}

/// How samples are scaled before the discontinuity statistics: as recorded, or a
/// molar density times the standard molar volume (and times 1e3 for trace gases),
/// multiplied left to right.
#[derive(Clone, Copy, Debug)]
pub enum Scaling {
    None,
    Water(f64),
    Trace(f64),
}

impl Scaling {
    fn apply(self, v: f64) -> f64 {
        match self {
            Scaling::None => v,
            Scaling::Water(vm) => v * vm,
            Scaling::Trace(vm) => v * vm * 1e3,
        }
    }
}

/// Haar discontinuity flags `(hard, soft)` of one variable: windows of `len` samples
/// every 100, split in two halves; a window flags when the difference of the halves'
/// means exceeds the mean limit, or the difference of their variances over the
/// window's variance exceeds the variance limit. `conv` scales the samples first
/// (molar densities to mole fractions).
#[allow(clippy::too_many_arguments)]
pub fn discontinuities(
    x: &[f64],
    len: usize,
    conv: Scaling,
    hard_mean: f64,
    soft_mean: f64,
    hard_var: f64,
    soft_var: f64,
) -> (bool, bool) {
    let n = x.len();
    let half = len / 2;
    let count = (n as i64 - len as i64).div_euclid(100) + 1;
    let (mut hard, mut soft) = (false, false);
    let starts: Vec<usize> = (0..count.max(0) as usize).map(|w| 100 * w).collect();
    let f = move |v: f64| conv.apply(v);
    let full = crate::lanes::window_mean_sd(x, &starts, len, f);
    // A window's upper half is the lower half of the window `half / 100` steps later,
    // so with a whole number of steps every half is computed once.
    let (dw, up) = if half % 100 == 0 && !starts.is_empty() {
        let shift = half / 100;
        let halves: Vec<usize> = (0..starts.len() + shift).map(|w| 100 * w).collect();
        let h = crate::lanes::window_mean_sd(x, &halves, half, f);
        (h[..starts.len()].to_vec(), h[shift..].to_vec())
    } else {
        let up_starts: Vec<usize> = starts.iter().map(|s| s + half).collect();
        (
            crate::lanes::window_mean_sd(x, &starts, half, f),
            crate::lanes::window_mean_sd(x, &up_starts, half, f),
        )
    };
    for wdw in 0..starts.len() {
        let (_, sd) = full[wdw];
        let (m_dw, sd_dw) = dw[wdw];
        let (m_up, sd_up) = up[wdw];
        let haar_avg = m_dw - m_up;
        let haar_var = (sd_dw * sd_dw - sd_up * sd_up) / (sd * sd);
        hard |= haar_avg > hard_mean || haar_var > hard_var;
        soft |= haar_avg > soft_mean || haar_var > soft_var;
        if hard && soft {
            break;
        }
    }
    (hard, soft)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_halves_flag_as_separate_halves() {
        // Varied steps and variances so the flags move with the limits.
        let x: Vec<f64> = (0..18_000)
            .map(|i| {
                if i % 997 == 0 {
                    f64::NAN
                } else {
                    ((i * 31 % 113) as f64).sin() * (1.0 + (i / 2500) as f64) + (i / 4000) as f64
                }
            })
            .collect();
        for len in [3000, 3050] {
            let half = len / 2;
            let count = (x.len() - len) / 100 + 1;
            let starts: Vec<usize> = (0..count).map(|w| 100 * w).collect();
            let up_starts: Vec<usize> = starts.iter().map(|s| s + half).collect();
            let id = |v: f64| v;
            let full = crate::lanes::window_mean_sd(&x, &starts, len, id);
            let dw = crate::lanes::window_mean_sd(&x, &starts, half, id);
            let up = crate::lanes::window_mean_sd(&x, &up_starts, half, id);
            for limit in [0.1, 0.5, 1.0, 2.0, 5.0] {
                let (mut hard, mut soft) = (false, false);
                for k in 0..count {
                    let haar_avg = dw[k].0 - up[k].0;
                    let haar_var =
                        (dw[k].1 * dw[k].1 - up[k].1 * up[k].1) / (full[k].1 * full[k].1);
                    hard |= haar_avg > 2.0 * limit || haar_var > 2.0 * limit;
                    soft |= haar_avg > limit || haar_var > limit;
                }
                let got = discontinuities(
                    &x,
                    len,
                    Scaling::None,
                    2.0 * limit,
                    limit,
                    2.0 * limit,
                    limit,
                );
                assert_eq!(got, (hard, soft), "len {len} limit {limit}");
            }
        }
    }

    #[test]
    fn detrend_removes_a_line() {
        let x: Vec<f64> = (0..100).map(|i| 2.0 + 0.5 * i as f64).collect();
        assert!(linear_detrend(&x, 100).iter().all(|p| p.abs() < 1e-12));
    }

    #[test]
    fn a_step_is_a_discontinuity() {
        let mut x: Vec<f64> = (0..3000).map(|i| ((i * 37) % 11) as f64 * 0.01).collect();
        for v in &mut x[..1500] {
            *v += 10.0;
        }
        assert_eq!(
            discontinuities(&x, 3000, Scaling::None, 4.0, 2.7, 3.0, 2.0),
            (true, true)
        );
    }

    #[test]
    fn steady_noise_has_no_empty_bins_to_speak_of() {
        let x: Vec<f64> = (0..1200).map(|i| ((i * 7919) % 1013) as f64).collect();
        let g = Geometry {
            len: 1200,
            step: 600,
            count: 1,
        };
        let (mpt, _, _) = amp_res_dropouts(&x, g, 7.0, 100, 120.0, 1080.0);
        assert!(mpt < 10);
    }
}
