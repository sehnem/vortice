// SPDX-License-Identifier: AGPL-3.0-or-later
//! Many independent left-to-right sums advanced together (plan 16, P3).
//!
//! A single strictly ordered sum is limited by the latency of one addition. The
//! windows of a period are independent, so `LANES` of them are summed side by side:
//! each lane still adds its own samples in order, giving the same bits as summing that
//! window alone, while the CPU overlaps the lanes.

// The loops index every lane at the same sample position; iterators over one slice
// can't express that.
#![allow(clippy::needless_range_loop)]

const LANES: usize = 8;

/// Mean (residual-corrected) and N−1 standard deviation of each window
/// `x[off .. off + len]` (truncated at the end of `x`), after `f`; identical to
/// computing each window on its own with the same three left-to-right passes.
pub fn window_mean_sd(
    x: &[f64],
    offsets: &[usize],
    len: usize,
    f: impl Fn(f64) -> f64 + Copy,
) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(offsets.len());
    for group in offsets.chunks(LANES) {
        if group.len() == LANES && group.iter().all(|&o| o + len <= x.len()) {
            let span = &x[group[0]..group[LANES - 1] + len];
            if span.iter().any(|&v| f(v).is_nan()) {
                out.extend(full_group(x, group, len, f));
            } else {
                out.extend(full_group_complete(x, group, len, f));
            }
            continue;
        }
        let k = group.len();
        let lens: Vec<usize> = group
            .iter()
            .map(|&o| len.min(x.len().saturating_sub(o)))
            .collect();
        let max_len = lens.iter().copied().max().unwrap_or(0);
        let mut sum = [0.0_f64; LANES];
        let mut n = [0.0_f64; LANES];
        for i in 0..max_len {
            for l in 0..k {
                if i < lens[l] {
                    let y = f(x[group[l] + i]);
                    sum[l] += if y.is_nan() { 0.0 } else { y };
                    n[l] += if y.is_nan() { 0.0 } else { 1.0 };
                }
            }
        }
        let mut raw = [0.0_f64; LANES];
        for l in 0..k {
            raw[l] = sum[l] / n[l];
        }
        let mut corr = [0.0_f64; LANES];
        for i in 0..max_len {
            for l in 0..k {
                if i < lens[l] {
                    let y = f(x[group[l] + i]);
                    corr[l] += if y.is_nan() { 0.0 } else { y - raw[l] };
                }
            }
        }
        let mut mean = [f64::NAN; LANES];
        for l in 0..k {
            if n[l] != 0.0 {
                mean[l] = raw[l] + corr[l] / n[l];
            }
        }
        let mut ss = [0.0_f64; LANES];
        for i in 0..max_len {
            for l in 0..k {
                if i < lens[l] {
                    let y = f(x[group[l] + i]);
                    let d = if y.is_nan() { 0.0 } else { y - mean[l] };
                    ss[l] += d * d;
                }
            }
        }
        for l in 0..k {
            let sd = if !mean[l].is_nan() && n[l] >= 2.0 {
                (ss[l] / (n[l] - 1.0)).sqrt()
            } else {
                f64::NAN
            };
            out.push((mean[l], sd));
        }
    }
    out
}

/// Eight complete windows: fixed-size lanes with no per-sample length checks.
fn full_group(
    x: &[f64],
    group: &[usize],
    len: usize,
    f: impl Fn(f64) -> f64 + Copy,
) -> [(f64, f64); LANES] {
    let w: [&[f64]; LANES] = std::array::from_fn(|l| &x[group[l]..group[l] + len]);
    let mut sum = [0.0_f64; LANES];
    let mut n = [0.0_f64; LANES];
    for i in 0..len {
        for l in 0..LANES {
            let y = f(w[l][i]);
            let ok = !y.is_nan();
            sum[l] += if ok { y } else { 0.0 };
            n[l] += if ok { 1.0 } else { 0.0 };
        }
    }
    let raw: [f64; LANES] = std::array::from_fn(|l| sum[l] / n[l]);
    let mut corr = [0.0_f64; LANES];
    for i in 0..len {
        for l in 0..LANES {
            let y = f(w[l][i]);
            corr[l] += if y.is_nan() { 0.0 } else { y - raw[l] };
        }
    }
    let mean: [f64; LANES] = std::array::from_fn(|l| {
        if n[l] != 0.0 {
            raw[l] + corr[l] / n[l]
        } else {
            f64::NAN
        }
    });
    let mut ss = [0.0_f64; LANES];
    for i in 0..len {
        for l in 0..LANES {
            let y = f(w[l][i]);
            let d = if y.is_nan() { 0.0 } else { y - mean[l] };
            ss[l] += d * d;
        }
    }
    std::array::from_fn(|l| {
        let sd = if !mean[l].is_nan() && n[l] >= 2.0 {
            (ss[l] / (n[l] - 1.0)).sqrt()
        } else {
            f64::NAN
        };
        (mean[l], sd)
    })
}

/// [`full_group`] when no sample of the eight windows is missing: every sum takes
/// every sample, so the missing-sample tests drop out and the count is `len`.
fn full_group_complete(
    x: &[f64],
    group: &[usize],
    len: usize,
    f: impl Fn(f64) -> f64 + Copy,
) -> [(f64, f64); LANES] {
    let w: [&[f64]; LANES] = std::array::from_fn(|l| &x[group[l]..group[l] + len]);
    let n = len as f64;
    let mut sum = [0.0_f64; LANES];
    for i in 0..len {
        for l in 0..LANES {
            sum[l] += f(w[l][i]);
        }
    }
    let raw: [f64; LANES] = std::array::from_fn(|l| sum[l] / n);
    let mut corr = [0.0_f64; LANES];
    for i in 0..len {
        for l in 0..LANES {
            corr[l] += f(w[l][i]) - raw[l];
        }
    }
    let mean: [f64; LANES] = std::array::from_fn(|l| raw[l] + corr[l] / n);
    let mut ss = [0.0_f64; LANES];
    for i in 0..len {
        for l in 0..LANES {
            let d = f(w[l][i]) - mean[l];
            ss[l] += d * d;
        }
    }
    std::array::from_fn(|l| {
        let sd = if len >= 2 {
            (ss[l] / (n - 1.0)).sqrt()
        } else {
            f64::NAN
        };
        (mean[l], sd)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(x: &[f64]) -> (f64, f64) {
        window_mean_sd(x, &[0], x.len(), |v| v)[0]
    }

    /// The prototype's known answers for the window standard deviation (N − 1).
    #[test]
    fn window_standard_deviation_known_values() {
        assert_eq!(one(&[1.0, 3.0, 5.0]), (3.0, 2.0));
        let (m, sd) = one(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(m, 2.5);
        assert!((sd - (5.0_f64 / 3.0).sqrt()).abs() <= 1e-14 * sd);
        assert_eq!(one(&[1.0, f64::NAN, 3.0]), (2.0, 2.0_f64.sqrt()));
        let (m, sd) = one(&[5.0]);
        assert_eq!(m, 5.0);
        assert!(sd.is_nan());
        let (m, sd) = one(&[f64::NAN; 4]);
        assert!(m.is_nan() && sd.is_nan());
    }

    #[test]
    fn lanes_give_the_same_bits_as_single_windows() {
        // With gaps everywhere, and without any (the complete-window path).
        for gap in [211, usize::MAX] {
            let x: Vec<f64> = (0..5000)
                .map(|i| {
                    if i % gap == 0 {
                        f64::NAN
                    } else {
                        (i as f64 * 0.37).sin() * 3.0 + 400.0
                    }
                })
                .collect();
            let offsets: Vec<usize> = (0..20).map(|k| k * 100).collect();
            let many = window_mean_sd(&x, &offsets, 3000, |v| v);
            for (k, &o) in offsets.iter().enumerate() {
                let single = one(&x[o..(o + 3000).min(x.len())]);
                assert_eq!(many[k].0.to_bits(), single.0.to_bits());
                assert_eq!(many[k].1.to_bits(), single.1.to_bits());
            }
        }
    }
}
