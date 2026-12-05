// SPDX-License-Identifier: AGPL-3.0-or-later
//! Despiking (Vickers & Mahrt 1997, sect. 6a): moving-window mean and standard
//! deviation, samples beyond `lim · σ` flagged, runs of at most `max_run` flagged
//! samples counted as one spike and replaced by linear interpolation, repeated with a
//! growing limit while spikes are found.
//!
//! In `sequential` numerics every window is recomputed from its samples, left to
//! right, as the reference does; windows are independent, so a future side-by-side
//! evaluation keeps the same bits (plan 16, P3).

/// Window length and step, in samples. Windows start every `step` samples; each
/// window's statistics apply to the `step` rows around its centre, the first window
/// also to the rows before it and the last to the rows after it.
#[derive(Clone, Copy, Debug)]
pub struct Windows {
    pub len: usize,
    pub step: usize,
}

/// One column's window mean and standard deviation per row.
pub struct Local {
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
}

fn assign(n: usize, w: Windows, stats: &[(f64, f64)]) -> Local {
    let mut mean = vec![0.0; n];
    let mut sd = vec![0.0; n];
    let count = stats.len();
    let half = (w.len / 2) as i64;
    let hstep = (w.step / 2) as i64;
    for (k, &(m, s)) in stats.iter().enumerate() {
        let wdw = k + 1;
        let base = (w.step * (wdw - 1)) as i64;
        let imin = half - hstep + base;
        let imax = half + hstep - 1 + base;
        let lo = (imin - 1).max(0) as usize;
        let hi = imax.min(n as i64).max(0) as usize;
        for r in lo..hi {
            mean[r] = m;
            sd[r] = s;
        }
        if wdw == 1 {
            let hi2 = imin.min(n as i64).max(0) as usize;
            for r in 0..hi2 {
                mean[r] = m;
                sd[r] = s;
            }
        }
        if wdw == count {
            let lo2 = (imax - 1).max(0) as usize;
            for r in lo2..n {
                mean[r] = m;
                sd[r] = s;
            }
        }
    }
    Local { mean, sd }
}

fn window_count(n: usize, w: Windows) -> usize {
    if n <= w.len {
        0
    } else {
        (n - w.len) / w.step + 1
    }
}

/// Window statistics per row for the main despiking. With no complete window, every
/// row gets 0 and 0, as the reference does.
pub fn local_stats(x: &[f64], w: Windows) -> Local {
    let n = x.len();
    let offsets: Vec<usize> = (0..window_count(n, w)).map(|k| w.step * k).collect();
    let stats = crate::lanes::window_mean_sd(x, &offsets, w.len, |v| v);
    assign(n, w, &stats)
}

/// [`local_stats`] in `compensated` numerics (master plan D6): each block of `step`
/// samples is reduced once to (count, mean, M2), and each window combines its blocks
/// (Chan et al. 1979), so a pass is O(n) whatever the window length. Falls back to
/// the per-window passes when the window isn't a whole number of steps.
pub fn local_stats_blocked(x: &[f64], w: Windows) -> Local {
    let n = x.len();
    if w.step == 0 || w.len % w.step != 0 {
        return local_stats(x, w);
    }
    let blocks: Vec<(f64, f64, f64)> = x
        .chunks(w.step)
        .map(|b| {
            let v: Vec<f64> = b.iter().copied().filter(|y| !y.is_nan()).collect();
            let cnt = v.len() as f64;
            if v.is_empty() {
                return (0.0, 0.0, 0.0);
            }
            let m = v.iter().sum::<f64>() / cnt;
            let m = m + v.iter().map(|y| y - m).sum::<f64>() / cnt;
            let m2 = v.iter().map(|y| (y - m) * (y - m)).sum::<f64>();
            (cnt, m, m2)
        })
        .collect();
    let per = w.len / w.step;
    let stats: Vec<(f64, f64)> = (0..window_count(n, w))
        .map(|k| {
            let (mut na, mut ma, mut m2a) = (0.0_f64, 0.0_f64, 0.0_f64);
            for &(nb, mb, m2b) in &blocks[k..(k + per).min(blocks.len())] {
                if nb == 0.0 {
                    continue;
                }
                let nn = na + nb;
                let d = mb - ma;
                ma += d * nb / nn;
                m2a += m2b + d * d * na * nb / nn;
                na = nn;
            }
            let mean = if na > 0.0 { ma } else { f64::NAN };
            let sd = if na >= 2.0 {
                (m2a / (na - 1.0)).sqrt()
            } else {
                f64::NAN
            };
            (mean, sd)
        })
        .collect();
    assign(n, w, &stats)
}

/// NumPy's pairwise sum of a contiguous array (blocks of 8 with 8 accumulators,
/// halving above 128 elements).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = 0.0;
        for &v in a {
            r += v;
        }
        r
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// Window statistics per row for user-variable despiking. Sums are pairwise when the
/// run has exactly one user variable and left to right otherwise: in the reference
/// they are a NumPy column sum, which is pairwise only for a single column.
pub fn local_stats_user(x: &[f64], w: Windows, single_column: bool) -> Local {
    let offsets: Vec<usize> = (0..window_count(x.len(), w)).map(|k| w.step * k).collect();
    assign(
        x.len(),
        w,
        &user_window_stats(x, w, &offsets, single_column),
    )
}

/// The windows starting at `offsets` of [`local_stats_user`].
fn user_window_stats(
    x: &[f64],
    w: Windows,
    offsets: &[usize],
    single_column: bool,
) -> Vec<(f64, f64)> {
    let n = x.len();
    let sum = |v: &[f64]| -> f64 {
        if single_column {
            pairwise_sum(v)
        } else {
            let mut s = 0.0;
            for &e in v {
                s += e;
            }
            s
        }
    };
    let mut filled = vec![0.0; w.len];
    let mut sq = vec![0.0; w.len];
    offsets
        .iter()
        .map(|&off| {
            let win = &x[off..(off + w.len).min(n)];
            filled.fill(0.0);
            let mut count = 0i64;
            for (f, &v) in filled.iter_mut().zip(win) {
                if !v.is_nan() {
                    count += 1;
                    *f = v;
                }
            }
            let mean = if count > 0 {
                sum(&filled) / count as f64
            } else {
                f64::NAN
            };
            sq.fill(0.0);
            for (q, &v) in sq.iter_mut().zip(win) {
                if !v.is_nan() {
                    let d = v - mean;
                    *q = d * d;
                }
            }
            let sd = if count > 1 {
                (sum(&sq) / (count - 1) as f64).sqrt()
            } else {
                f64::NAN
            };
            (mean, sd)
        })
        .collect()
}

/// Result of one marking pass over one column.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassCounts {
    /// Spikes found (a run counts once).
    pub spikes: u64,
    /// Samples in those spikes.
    pub samples: u64,
}

/// A run ending at `i` (rows `i−cnt .. i−1`) is a new spike unless one of its samples
/// was already flagged in an earlier pass.
fn new_spike(flagged: &[bool], i: usize, cnt: usize) -> bool {
    !(1..=cnt).any(|k| flagged[i - k])
}

/// One marking pass of the main despiking over one column (`x` is changed in place
/// when `replace` is true). The first sample is clipped to the window limits instead
/// of interpolated; a NaN inside a run extends it.
pub fn mark_pass(
    x: &mut [f64],
    local: &Local,
    lim: f64,
    max_run: usize,
    replace: bool,
    flagged: &mut [bool],
) -> PassCounts {
    let n = x.len();
    let mut c = PassCounts::default();
    if n == 0 {
        return c;
    }
    let v0 = x[0];
    if !v0.is_nan() {
        let hi = local.mean[0] + lim * local.sd[0];
        let lo = local.mean[0] - lim * local.sd[0];
        let clip = if v0 > hi {
            Some(hi)
        } else if v0 < lo {
            Some(lo)
        } else {
            None
        };
        if let Some(edge) = clip {
            x[0] = edge;
            if !flagged[0] {
                c.spikes += 1;
                c.samples += 1;
                flagged[0] = true;
            }
        }
    }
    let mut cnt = 0usize;
    for i in 1..n {
        let v = x[i];
        if v.is_nan() {
            if cnt != 0 {
                cnt += 1;
            }
            continue;
        }
        let hi = local.mean[i] + lim * local.sd[i];
        let lo = local.mean[i] - lim * local.sd[i];
        if v > hi || v < lo {
            cnt += 1;
        } else if cnt != 0 && cnt <= max_run {
            if new_spike(flagged, i, cnt) {
                c.spikes += 1;
                c.samples += cnt as u64;
            }
            for k in 1..=cnt {
                flagged[i - k] = true;
            }
            if replace && cnt < i {
                let prev = i - (cnt + 1);
                let vp = x[prev];
                if !vp.is_nan() {
                    let m = (x[i] - vp) / (cnt + 1) as f64;
                    // k − (i − cnt − 1) is the position in the run, from 1.
                    for (off, xk) in x[(i - cnt)..i].iter_mut().enumerate() {
                        *xk = m * (off + 1) as f64 + vp;
                    }
                }
            }
            cnt = 0;
        } else if cnt > max_run {
            cnt = 0;
        }
    }
    c
}

/// One marking pass of user-variable despiking: always replaces, NaN samples are
/// compared like any other (and so never flagged).
pub fn mark_pass_user(
    x: &mut [f64],
    local: &Local,
    lim: f64,
    max_run: usize,
    flagged: &mut [bool],
) -> u64 {
    let n = x.len();
    let mut spikes = 0u64;
    if n == 0 {
        return 0;
    }
    let hi0 = local.mean[0] + lim * local.sd[0];
    let lo0 = local.mean[0] - lim * local.sd[0];
    if x[0] > hi0 || x[0] < lo0 {
        x[0] = if x[0] > hi0 { hi0 } else { lo0 };
        if !flagged[0] {
            spikes += 1;
            flagged[0] = true;
        }
    }
    let mut cnt = 0usize;
    for i in 1..n {
        let v = x[i];
        let hi = local.mean[i] + lim * local.sd[i];
        let lo = local.mean[i] - lim * local.sd[i];
        if v > hi || v < lo {
            cnt += 1;
        } else if cnt != 0 && cnt <= max_run {
            if new_spike(flagged, i, cnt) {
                spikes += 1;
            }
            for k in 1..=cnt {
                flagged[i - k] = true;
            }
            // A run that starts at the first sample has no sample before it to
            // interpolate from; it stays flagged and unreplaced.
            if cnt < i {
                let prev = i - (cnt + 1);
                let m = (x[i] - x[prev]) / (cnt + 1) as f64;
                let q = x[prev];
                for (off, xk) in x[(i - cnt)..i].iter_mut().enumerate() {
                    *xk = m * (off + 1) as f64 + q;
                }
            }
            cnt = 0;
        } else if cnt > max_run {
            cnt = 0;
        }
    }
    spikes
}

/// How a despiking run computes a window's mean and standard deviation.
#[derive(Clone, Copy)]
enum Rule {
    /// Three left-to-right passes (the main despiking).
    Sequential,
    /// Block aggregates, compensated numerics (D6): always the whole column.
    Blocked,
    /// User-variable despiking; pairwise sums for a single column.
    User { single_column: bool },
}

impl Rule {
    fn windows(self, x: &[f64], w: Windows, offsets: &[usize]) -> Vec<(f64, f64)> {
        match self {
            Rule::User { single_column } => user_window_stats(x, w, offsets, single_column),
            _ => crate::lanes::window_mean_sd(x, offsets, w.len, |v| v),
        }
    }
}

/// One column's per-window statistics and their per-row assignment, kept across
/// despiking passes.
struct WindowStats {
    w: Windows,
    rule: Rule,
    stats: Vec<(f64, f64)>,
    local: Local,
}

impl WindowStats {
    fn new(x: &[f64], w: Windows, rule: Rule) -> Self {
        if let Rule::Blocked = rule {
            return WindowStats {
                w,
                rule,
                stats: Vec::new(),
                local: local_stats_blocked(x, w),
            };
        }
        let offsets: Vec<usize> = (0..window_count(x.len(), w)).map(|k| w.step * k).collect();
        let stats = rule.windows(x, w, &offsets);
        let local = assign(x.len(), w, &stats);
        WindowStats {
            w,
            rule,
            stats,
            local,
        }
    }

    /// After a pass changed `x` (it was `before`): only the windows holding a changed
    /// sample are recomputed; the others see the same samples in the same order, so
    /// their sums are the same bits.
    fn update(&mut self, x: &[f64], before: &[f64]) {
        let w = self.w;
        let changed: Vec<usize> = (0..x.len())
            .filter(|&i| x[i].to_bits() != before[i].to_bits())
            .collect();
        if changed.is_empty() {
            return;
        }
        if let Rule::Blocked = self.rule {
            self.local = local_stats_blocked(x, w);
            return;
        }
        let count = self.stats.len();
        let mut stale = vec![false; count];
        for &i in &changed {
            // Window k holds samples step·k .. step·k + len.
            let lo = (i + 1).saturating_sub(w.len).div_ceil(w.step);
            let hi = (i / w.step).min(count.saturating_sub(1));
            for s in stale.iter_mut().take(hi + 1).skip(lo) {
                *s = true;
            }
        }
        let ks: Vec<usize> = (0..count).filter(|&k| stale[k]).collect();
        let offsets: Vec<usize> = ks.iter().map(|&k| w.step * k).collect();
        let fresh = self.rule.windows(x, w, &offsets);
        for (&k, st) in ks.iter().zip(fresh) {
            self.stats[k] = st;
        }
        self.local = assign(x.len(), w, &self.stats);
    }
}

/// Totals of a despiking run over several variables.
pub struct Despiked {
    pub data: Vec<Vec<f64>>,
    pub spikes: Vec<u64>,
    pub samples: Vec<u64>,
    pub passes: u32,
}

/// The main despiking over several variables: all variables share the passes, which
/// repeat (up to `max_passes`) while any variable had a spike, each time with every
/// limit raised by `lim_step`.
#[allow(clippy::too_many_arguments)]
pub fn despike_all(
    cols: Vec<Vec<f64>>,
    limits: &[f64],
    w: Windows,
    max_run: usize,
    replace: bool,
    max_passes: u32,
    lim_step: f64,
    blocked: bool,
) -> Despiked {
    let mut cols = cols;
    let mut lims = limits.to_vec();
    let mut flagged: Vec<Vec<bool>> = cols.iter().map(|c| vec![false; c.len()]).collect();
    let mut spikes = vec![0u64; cols.len()];
    let mut samples = vec![0u64; cols.len()];
    let mut passes = 0u32;
    // Window statistics depend on the samples only, not on the limit: a pass recomputes
    // only the windows holding a sample the previous pass replaced.
    let mut windows: Vec<Option<WindowStats>> = cols.iter().map(|_| None).collect();
    loop {
        passes += 1;
        let mut again = false;
        for (j, x) in cols.iter_mut().enumerate() {
            let rule = if blocked {
                Rule::Blocked
            } else {
                Rule::Sequential
            };
            let ws = windows[j].get_or_insert_with(|| WindowStats::new(x, w, rule));
            let before = replace.then(|| x.clone());
            let c = mark_pass(x, &ws.local, lims[j], max_run, replace, &mut flagged[j]);
            if let Some(b) = before {
                ws.update(x, &b);
            }
            spikes[j] += c.spikes;
            samples[j] += c.samples;
            again |= c.spikes != 0;
        }
        if again && passes < max_passes {
            for l in &mut lims {
                *l += lim_step;
            }
        } else {
            break;
        }
    }
    Despiked {
        data: cols,
        spikes,
        samples,
        passes,
    }
}

/// User-variable despiking: one shared limit starting at `lim`, always replacing.
pub fn despike_user_all(
    cols: Vec<Vec<f64>>,
    lim: f64,
    w: Windows,
    max_run: usize,
    max_passes: u32,
    lim_step: f64,
) -> Vec<Vec<f64>> {
    let mut cols = cols;
    let single = cols.len() == 1;
    let mut lim = lim;
    let mut flagged: Vec<Vec<bool>> = cols.iter().map(|c| vec![false; c.len()]).collect();
    let mut passes = 0u32;
    let rule = Rule::User {
        single_column: single,
    };
    let mut windows: Vec<Option<WindowStats>> = cols.iter().map(|_| None).collect();
    loop {
        passes += 1;
        let mut again = false;
        for (j, x) in cols.iter_mut().enumerate() {
            let ws = windows[j].get_or_insert_with(|| WindowStats::new(x, w, rule));
            let before = x.clone();
            again |= mark_pass_user(x, &ws.local, lim, max_run, &mut flagged[j]) != 0;
            ws.update(x, &before);
        }
        if again && passes < max_passes {
            lim += lim_step;
        } else {
            break;
        }
    }
    cols
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same_bits(a: &[f64], b: &[f64]) -> bool {
        a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// Columns whose spikes hide each other, so despiking needs several passes.
    fn cascading(count: usize) -> Vec<Vec<f64>> {
        (0..count)
            .map(|k| {
                let mut c: Vec<f64> = series(9000).iter().map(|v| v + k as f64).collect();
                for i0 in [1000 + 200 * k, 5000 + 150 * k] {
                    c[i0] = 1000.0;
                    c[i0 + 300] = 30.0 + k as f64;
                    c[i0 + 600] = 1.5 + k as f64;
                }
                c[0] = 50.0;
                c[4000] = f64::NAN;
                c
            })
            .collect()
    }

    #[test]
    fn user_despiking_with_reused_windows_recomputes_nothing_that_changed() {
        let w = Windows {
            len: 3000,
            step: 100,
        };
        for count in [1, 3] {
            let cols = cascading(count);
            let got = despike_user_all(cols.clone(), 2.0, w, 3, 10, 0.1);
            let mut x = cols;
            let mut lim = 2.0;
            let mut flagged: Vec<Vec<bool>> = x.iter().map(|c| vec![false; c.len()]).collect();
            let mut passes = 0;
            loop {
                passes += 1;
                let mut again = false;
                for j in 0..count {
                    let local = local_stats_user(&x[j], w, count == 1);
                    again |= mark_pass_user(&mut x[j], &local, lim, 3, &mut flagged[j]) != 0;
                }
                if again && passes < 10 {
                    lim += 0.1;
                } else {
                    break;
                }
            }
            assert!(passes > 2, "the fixture should need several passes");
            for (a, b) in got.iter().zip(&x) {
                assert!(same_bits(a, b));
            }
        }
    }

    #[test]
    fn reused_windows_give_the_bits_of_recomputing_every_pass() {
        let cols = cascading(3);
        let w = Windows {
            len: 3000,
            step: 100,
        };
        let (lims, max_run, max_passes, step) = (vec![2.0, 2.2, 1.8], 3, 10, 0.1);
        let got = despike_all(
            cols.clone(),
            &lims,
            w,
            max_run,
            true,
            max_passes,
            step,
            false,
        );
        // The definition: every pass recomputes every column's windows.
        let mut x = cols;
        let mut l = lims.clone();
        let mut flagged: Vec<Vec<bool>> = x.iter().map(|c| vec![false; c.len()]).collect();
        let (mut spikes, mut passes) = (vec![0u64; 3], 0u32);
        loop {
            passes += 1;
            let mut again = false;
            for j in 0..3 {
                let local = local_stats(&x[j], w);
                let c = mark_pass(&mut x[j], &local, l[j], max_run, true, &mut flagged[j]);
                spikes[j] += c.spikes;
                again |= c.spikes != 0;
            }
            if again && passes < max_passes {
                l.iter_mut().for_each(|v| *v += step);
            } else {
                break;
            }
        }
        assert!(passes > 2, "the fixture should need several passes");
        assert_eq!((got.passes, got.spikes.clone()), (passes, spikes));
        for (a, b) in got.data.iter().zip(&x) {
            assert!(same_bits(a, b));
        }
    }

    #[test]
    fn blocked_window_stats_match_the_passes() {
        let x: Vec<f64> = (0..18_000)
            .map(|i| {
                if i % 997 == 0 {
                    f64::NAN
                } else {
                    ((i * 31 % 113) as f64).sin() + 300.0
                }
            })
            .collect();
        let w = Windows {
            len: 3000,
            step: 100,
        };
        let (a, b) = (local_stats(&x, w), local_stats_blocked(&x, w));
        for i in 0..x.len() {
            assert!((a.mean[i] - b.mean[i]).abs() < 1e-11);
            assert!((a.sd[i] - b.sd[i]).abs() < 1e-11 * a.sd[i].max(1.0));
        }
    }

    fn series(n: usize) -> Vec<f64> {
        (0..n).map(|i| ((i * 7919) % 1013) as f64 * 1e-3).collect()
    }

    #[test]
    fn a_single_outlier_is_one_spike_and_is_interpolated() {
        let mut x = series(3000);
        x[1500] = 100.0;
        let w = Windows {
            len: 600,
            step: 100,
        };
        let local = local_stats(&x, w);
        let mut flagged = vec![false; x.len()];
        let c = mark_pass(&mut x, &local, 3.5, 3, true, &mut flagged);
        assert_eq!(
            c,
            PassCounts {
                spikes: 1,
                samples: 1
            }
        );
        assert!(flagged[1500]);
        assert!((x[1500] - (x[1499] + x[1501]) / 2.0).abs() < 1e-12);
    }

    #[test]
    fn runs_longer_than_the_limit_are_not_spikes() {
        let mut x = series(3000);
        for v in &mut x[1500..1510] {
            *v = 100.0;
        }
        let w = Windows {
            len: 600,
            step: 100,
        };
        let local = local_stats(&x, w);
        let mut flagged = vec![false; x.len()];
        let c = mark_pass(&mut x, &local, 3.5, 3, true, &mut flagged);
        assert_eq!(c.spikes, 0);
    }

    #[test]
    fn pairwise_equals_numpy_rule_on_small_inputs() {
        let v: Vec<f64> = (1..=20).map(|i| i as f64 * 0.1).collect();
        let direct: f64 = v.iter().sum();
        assert!((pairwise_sum(&v) - direct).abs() < 1e-12);
    }
}
