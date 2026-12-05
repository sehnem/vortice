// SPDX-License-Identifier: AGPL-3.0-or-later
//! Period statistics: means, covariances, moments and quantiles over per-variable
//! contiguous columns.
//!
//! `Sequential` numerics reproduce the reference implementation's arithmetic exactly:
//! every sum runs left to right over the samples, a covariance is the single-pass
//! `Σxy/n − x̄ȳ` over the rows where both variables are valid (population
//! denominator), and the mean gets a second-pass residual correction. Changing any of
//! these orders changes the last bits and breaks the oracle comparison at 1e-10
//! (master plan §8, D1/D2 for the `compensated` alternatives).

/// Sums of one variable pair over the rows where both are valid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairSums {
    pub n: f64,
    pub sum_x: f64,
    pub sum_y: f64,
    pub sum_xy: f64,
}

impl PairSums {
    /// Single-pass covariance `Σxy/n − x̄ȳ`; NaN when no row is valid.
    pub fn covariance(&self) -> f64 {
        if self.n > 0.0 {
            let mean_x = self.sum_x / self.n;
            let mean_y = self.sum_y / self.n;
            self.sum_xy / self.n - mean_x * mean_y
        } else {
            f64::NAN
        }
    }
}

/// Left-to-right pair sums. Several pairs can be accumulated in one sweep with
/// [`pair_sums_many`]; each accumulator still sees its samples in order, so the result
/// is the same bits either way.
pub fn pair_sums(x: &[f64], y: &[f64]) -> PairSums {
    let mut s = PairSums::default();
    for (&a, &b) in x.iter().zip(y) {
        if !a.is_nan() && !b.is_nan() {
            s.sum_x += a;
            s.sum_y += b;
            s.sum_xy += a * b;
            s.n += 1.0;
        }
    }
    s
}

/// Pair sums for many pairs in one sweep over the samples. Independent accumulators
/// advance together, which keeps the CPU busy without reordering any single sum.
///
/// The sweeps run over zero-filled columns with 0/1 validity weights: `Σx` is
/// `Σ x·m_y`, `n` is `Σ m_x·m_y`. The bits are those of skipping the invalid rows,
/// because a sum starts at +0, is never −0, and adding ±0 to it changes nothing. That
/// needs finite values (`∞·0` is NaN); with an infinity the rows are tested one by one.
///
/// A pair whose columns miss the same samples needs only its `Σxy`: its `n`, `Σx` and
/// `Σy` are each column's own left-to-right sums over its valid samples.
pub fn pair_sums_many(cols: &[&[f64]], pairs: &[(usize, usize)]) -> Vec<PairSums> {
    let finite = cols
        .iter()
        .all(|c| c.iter().all(|v| v.is_finite() || v.is_nan()));
    if !finite || cols.is_empty() {
        return pair_sums_general(cols, pairs);
    }
    let n = cols[0].len();
    let gaps: Vec<Vec<usize>> = cols
        .iter()
        .map(|c| (0..n).filter(|&k| c[k].is_nan()).collect())
        .collect();
    let (same, other): (Vec<usize>, Vec<usize>) =
        (0..pairs.len()).partition(|&p| gaps[pairs[p].0] == gaps[pairs[p].1]);
    let mut used = vec![false; cols.len()];
    for &(i, j) in pairs {
        used[i] = true;
        used[j] = true;
    }
    // Zero-filled copies only of the columns with gaps; the others are used as they are.
    let filled: Vec<Vec<f64>> = (0..cols.len())
        .map(|j| {
            if used[j] && !gaps[j].is_empty() {
                cols[j][..n]
                    .iter()
                    .map(|&v| if v.is_nan() { 0.0 } else { v })
                    .collect()
            } else {
                Vec::new()
            }
        })
        .collect();
    let z: Vec<&[f64]> = (0..cols.len())
        .map(|j| {
            if gaps[j].is_empty() {
                &cols[j][..n]
            } else {
                &filled[j][..]
            }
        })
        .collect();
    let mut out = vec![PairSums::default(); pairs.len()];

    let (mut sum, mut cnt) = (vec![0.0_f64; cols.len()], vec![0.0_f64; cols.len()]);
    let mut summed = vec![false; cols.len()];
    for &p in &same {
        for j in [pairs[p].0, pairs[p].1] {
            if !summed[j] {
                summed[j] = true;
                for &v in cols[j][..n].iter() {
                    if !v.is_nan() {
                        sum[j] += v;
                        cnt[j] += 1.0;
                    }
                }
            }
        }
    }
    for group in same.chunks(4) {
        let pick = |q: usize| pairs[group[q.min(group.len() - 1)]];
        let a: [&[f64]; 4] = std::array::from_fn(|q| &z[pick(q).0][..n]);
        let b: [&[f64]; 4] = std::array::from_fn(|q| &z[pick(q).1][..n]);
        let mut sxy = [0.0_f64; 4];
        for k in 0..n {
            sxy[0] += a[0][k] * b[0][k];
            sxy[1] += a[1][k] * b[1][k];
            sxy[2] += a[2][k] * b[2][k];
            sxy[3] += a[3][k] * b[3][k];
        }
        for (q, &p) in group.iter().enumerate() {
            let (i, j) = pairs[p];
            out[p] = PairSums {
                n: cnt[i],
                sum_x: sum[i],
                sum_y: sum[j],
                sum_xy: sxy[q],
            };
        }
    }

    if !other.is_empty() {
        let ones = vec![1.0_f64; n];
        let gappy: Vec<Vec<f64>> = (0..cols.len())
            .map(|j| {
                if used[j] && !gaps[j].is_empty() {
                    cols[j][..n]
                        .iter()
                        .map(|&v| if v.is_nan() { 0.0 } else { 1.0 })
                        .collect()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let m: Vec<&[f64]> = (0..cols.len())
            .map(|j| {
                if gaps[j].is_empty() {
                    &ones[..]
                } else {
                    &gappy[j][..]
                }
            })
            .collect();
        for group in other.chunks(2) {
            let pick = |q: usize| pairs[group[q.min(group.len() - 1)]];
            let za: [&[f64]; 2] = std::array::from_fn(|q| &z[pick(q).0][..n]);
            let zb: [&[f64]; 2] = std::array::from_fn(|q| &z[pick(q).1][..n]);
            let ma: [&[f64]; 2] = std::array::from_fn(|q| &m[pick(q).0][..n]);
            let mb: [&[f64]; 2] = std::array::from_fn(|q| &m[pick(q).1][..n]);
            let mut acc = [PairSums::default(); 2];
            for k in 0..n {
                for q in 0..2 {
                    acc[q].sum_x += za[q][k] * mb[q][k];
                    acc[q].sum_y += zb[q][k] * ma[q][k];
                    acc[q].sum_xy += za[q][k] * zb[q][k];
                    acc[q].n += ma[q][k] * mb[q][k];
                }
            }
            for (q, &p) in group.iter().enumerate() {
                out[p] = acc[q];
            }
        }
    }
    out
}

/// [`pair_sums_many`] for any columns: every pair's four sums in one sweep.
fn pair_sums_general(cols: &[&[f64]], pairs: &[(usize, usize)]) -> Vec<PairSums> {
    let n = cols.first().map_or(0, |c| c.len());
    let mut acc = vec![PairSums::default(); pairs.len()];
    // `k` is the sample index into every column; samples outer, pairs inner.
    #[allow(clippy::needless_range_loop)]
    for k in 0..n {
        for (s, &(i, j)) in acc.iter_mut().zip(pairs) {
            let a = cols[i][k];
            let b = cols[j][k];
            if !a.is_nan() && !b.is_nan() {
                s.sum_x += a;
                s.sum_y += b;
                s.sum_xy += a * b;
                s.n += 1.0;
            }
        }
    }
    acc
}

/// Per-variable moments of a period.
#[derive(Clone, Debug, PartialEq)]
pub struct Moments {
    /// Valid samples per variable.
    pub n: Vec<usize>,
    /// Mean with the second-pass residual correction.
    pub mean: Vec<f64>,
    /// Variance `Σx²/n − x̄²` (population), from the first pass.
    pub variance: Vec<f64>,
    /// `Σd³ / (σ³ (n−1))` with `d` the residual from the first-pass mean.
    pub skewness: Vec<f64>,
    /// `Σd⁴ / (σ⁴ (n−1))`.
    pub kurtosis: Vec<f64>,
}

/// Means, variances, skewness and kurtosis of every column.
///
/// `center = false` takes the samples as fluctuations already (the moments use `x`,
/// not `x − x̄`), as the fluctuation-stage statistics do.
pub fn moments(cols: &[&[f64]], center: bool) -> Moments {
    let m = cols.len();
    let mut n = vec![0usize; m];
    let mut mean = vec![f64::NAN; m];
    let mut variance = vec![f64::NAN; m];
    let mut skewness = vec![f64::NAN; m];
    let mut kurtosis = vec![f64::NAN; m];
    for (j, col) in cols.iter().enumerate() {
        let s = pair_sums(col, col);
        if s.n == 0.0 {
            continue;
        }
        let raw_mean = s.sum_x / s.n;
        let var = s.covariance();
        n[j] = s.n as usize;
        variance[j] = var;
        // Second pass: the residual sum corrects the mean, and the residuals (or the
        // raw values when `center` is false) give the third and fourth moments.
        let (mut corr, mut sum3, mut sum4) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &x in col.iter() {
            if x.is_nan() {
                continue;
            }
            let residual = x - raw_mean;
            corr += residual;
            let d = if center { residual } else { x };
            let d2 = d * d;
            sum3 += d2 * d;
            sum4 += d2 * d2;
        }
        mean[j] = raw_mean + corr / s.n;
        let sd = if var >= 0.0 { var.sqrt() } else { f64::NAN };
        if n[j] >= 2 && !sd.is_nan() && sd != 0.0 {
            let denom = (n[j] - 1) as f64;
            let sd2 = sd * sd;
            skewness[j] = sum3 / (sd2 * sd * denom);
            kurtosis[j] = sum4 / (sd2 * sd2 * denom);
        }
    }
    Moments {
        n,
        mean,
        variance,
        skewness,
        kurtosis,
    }
}

/// Leaf size of the blocked summation (D1).
const BLOCK: usize = 64;

/// Blocked summation (master plan D1): left-to-right within blocks of 64 terms, the
/// block sums combined pairwise. The rounding error grows with log2(n / 64) instead
/// of n.
pub fn blocked_sum(terms: &[f64]) -> f64 {
    if terms.len() <= BLOCK {
        return terms.iter().sum();
    }
    let mid = (terms.len() / BLOCK).div_ceil(2) * BLOCK;
    blocked_sum(&terms[..mid]) + blocked_sum(&terms[mid..])
}

/// Two-pass covariance (master plan D2) over the rows where both are valid: blocked
/// means, then the blocked sum of centered products over n (population). Returns
/// `(cov, n)`; NaN without a valid row.
pub fn covariance_compensated(x: &[f64], y: &[f64]) -> (f64, usize) {
    let (xs, ys): (Vec<f64>, Vec<f64>) = x
        .iter()
        .zip(y)
        .filter(|(a, b)| !a.is_nan() && !b.is_nan())
        .map(|(&a, &b)| (a, b))
        .unzip();
    let n = xs.len();
    if n == 0 {
        return (f64::NAN, 0);
    }
    let mx = blocked_sum(&xs) / n as f64;
    let my = blocked_sum(&ys) / n as f64;
    let prods: Vec<f64> = xs
        .iter()
        .zip(&ys)
        .map(|(a, b)| (a - mx) * (b - my))
        .collect();
    (blocked_sum(&prods) / n as f64, n)
}

/// [`moments`] with compensated numerics (D1, D2): blocked sums, the variance from
/// centered squares, the same definitions otherwise.
pub fn moments_compensated(cols: &[&[f64]], center: bool) -> Moments {
    let m = cols.len();
    let mut n = vec![0usize; m];
    let mut mean = vec![f64::NAN; m];
    let mut variance = vec![f64::NAN; m];
    let mut skewness = vec![f64::NAN; m];
    let mut kurtosis = vec![f64::NAN; m];
    for (j, col) in cols.iter().enumerate() {
        let v: Vec<f64> = col.iter().copied().filter(|x| !x.is_nan()).collect();
        if v.is_empty() {
            continue;
        }
        let nn = v.len() as f64;
        let mu = blocked_sum(&v) / nn;
        let resid: Vec<f64> = v.iter().map(|x| x - mu).collect();
        let mu = mu + blocked_sum(&resid) / nn;
        let d: Vec<f64> = v.iter().map(|x| if center { x - mu } else { *x }).collect();
        let sq: Vec<f64> = v.iter().map(|x| (x - mu) * (x - mu)).collect();
        let var = blocked_sum(&sq) / nn;
        n[j] = v.len();
        mean[j] = mu;
        variance[j] = var;
        let sd = var.sqrt();
        if v.len() >= 2 && sd > 0.0 {
            let cube: Vec<f64> = d.iter().map(|x| x * x * x).collect();
            let quad: Vec<f64> = d.iter().map(|x| (x * x) * (x * x)).collect();
            let denom = (v.len() - 1) as f64;
            skewness[j] = blocked_sum(&cube) / (var * sd * denom);
            kurtosis[j] = blocked_sum(&quad) / (var * var * denom);
        }
    }
    Moments {
        n,
        mean,
        variance,
        skewness,
        kurtosis,
    }
}

/// Quantiles of one column by the rule `a = m·q`, `ib = ⌊a⌋`: the average of the
/// order statistics `ib−1` and `ib` when `a` is an integer (within 1e-8), else the
/// order statistic `ib`. NaN for fewer than two valid values.
///
/// Uses selection instead of a full sort: the order statistics, and so the results,
/// are the same (plan 16, P4).
pub fn quantiles(col: &[f64], qs: &[f64]) -> Vec<f64> {
    let mut valid: Vec<f64> = col.iter().copied().filter(|x| !x.is_nan()).collect();
    let m = valid.len();
    let mut out = vec![f64::NAN; qs.len()];
    if m <= 1 {
        return out;
    }
    for (o, &q) in out.iter_mut().zip(qs) {
        let a = m as f64 * q;
        let ib = a as usize;
        let b = a - ib as f64;
        if b.abs() <= 1e-8 && ib > 0 && ib < m {
            let hi = *valid.select_nth_unstable_by(ib, f64::total_cmp).1;
            // After selection every element left of `ib` is ≤ the pivot, so the
            // largest of them is the order statistic `ib − 1`.
            let lo = valid[..ib]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            *o = (hi + lo) / 2.0;
        } else if ib < m {
            *o = *valid.select_nth_unstable_by(ib, f64::total_cmp).1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_pairs_give_the_bits_of_one_pair_at_a_time() {
        let n = 2000;
        let col = |seed: usize, gaps: &dyn Fn(usize) -> bool| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    if gaps(i) {
                        f64::NAN
                    } else if i % 97 == 3 {
                        -0.0
                    } else {
                        (((i * 7919 + seed * 31) % 1013) as f64 - 506.0) * 1e-3
                            + 300.0 * (seed % 2) as f64
                    }
                })
                .collect()
        };
        let shared = |i: usize| i % 211 == 0;
        let mut cols: Vec<Vec<f64>> = (0..5).map(|s| col(s, &shared)).collect();
        cols.push(col(5, &|i| i % 211 == 0 || i % 53 == 7));
        cols.push(col(6, &|_| false));
        cols.push(col(7, &|_| true));
        let pairs: Vec<(usize, usize)> = (0..8).flat_map(|i| (i..8).map(move |j| (i, j))).collect();
        let mut with_inf = cols.clone();
        with_inf[2][100] = f64::NEG_INFINITY;
        for set in [&cols, &with_inf] {
            let refs: Vec<&[f64]> = set.iter().map(|c| &c[..]).collect();
            let many = pair_sums_many(&refs, &pairs);
            for (p, &(i, j)) in pairs.iter().enumerate() {
                let one = pair_sums(refs[i], refs[j]);
                for (a, b) in [
                    (many[p].n, one.n),
                    (many[p].sum_x, one.sum_x),
                    (many[p].sum_y, one.sum_y),
                    (many[p].sum_xy, one.sum_xy),
                ] {
                    assert_eq!(a.to_bits(), b.to_bits(), "pair {i},{j}");
                }
            }
        }
    }

    fn sorted_rule(col: &[f64], q: f64) -> f64 {
        let mut v: Vec<f64> = col.iter().copied().filter(|x| !x.is_nan()).collect();
        v.sort_by(f64::total_cmp);
        let m = v.len();
        let a = m as f64 * q;
        let ib = a as usize;
        let b = a - ib as f64;
        if b.abs() <= 1e-8 && ib > 0 {
            (v[ib] + v[ib - 1]) / 2.0
        } else if ib < m {
            v[ib]
        } else {
            f64::NAN
        }
    }

    #[test]
    fn blocked_sum_is_exact_on_integers_and_close_on_floats() {
        let v: Vec<f64> = (1..=10_000).map(|i| i as f64).collect();
        assert_eq!(blocked_sum(&v), 50_005_000.0);
        let w: Vec<f64> = (0..100_000).map(|i| 0.1 + (i % 7) as f64 * 1e-3).collect();
        let exact: f64 = 100_000.0 * 0.1 + (0..100_000).map(|i| (i % 7) as f64).sum::<f64>() * 1e-3;
        assert!((blocked_sum(&w) - exact).abs() / exact < 1e-14);
    }

    #[test]
    fn two_pass_covariance_keeps_digits_over_large_means() {
        // Fluctuations of +-1e-3 on means of 1e4: the single pass loses ~8 digits.
        let x: Vec<f64> = (0..18_000)
            .map(|i| 1e4 + ((i % 10) as f64 - 4.5) * 1e-3)
            .collect();
        let y = x.clone();
        let exact = 8.25e-6; // population variance of (k - 4.5) e-3, k = 0..9
        let (c, n) = covariance_compensated(&x, &y);
        assert_eq!(n, 18_000);
        assert!((c - exact).abs() / exact < 1e-9);
        let single = pair_sums(&x, &y).covariance();
        assert!((single - exact).abs() / exact > (c - exact).abs() / exact);
    }

    #[test]
    fn compensated_moments_agree_with_sequential_ones() {
        let x: Vec<f64> = (0..5_000)
            .map(|i| ((i * 37 % 101) as f64).sin() * 3.0 + 2.0)
            .collect();
        let a = moments(&[&x], true);
        let b = moments_compensated(&[&x], true);
        for (p, q) in [(a.mean[0], b.mean[0]), (a.variance[0], b.variance[0])] {
            assert!((p - q).abs() <= 1e-12 * p.abs().max(1.0));
        }
        assert!((a.skewness[0] - b.skewness[0]).abs() < 1e-10);
        assert!((a.kurtosis[0] - b.kurtosis[0]).abs() < 1e-10);
    }

    #[test]
    fn covariance_of_known_pairs() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [2.0, 4.0, 6.0, 8.0];
        assert!((pair_sums(&x, &y).covariance() - 2.5).abs() < 1e-15);
    }

    #[test]
    fn covariance_skips_rows_missing_in_either() {
        let x = [1.0, f64::NAN, 3.0, 4.0];
        let y = [2.0, 4.0, f64::NAN, 8.0];
        let s = pair_sums(&x, &y);
        assert_eq!(s.n, 2.0);
        assert_eq!(s.sum_x, 5.0);
    }

    #[test]
    fn many_pairs_equal_single_pairs_bitwise() {
        let a: Vec<f64> = (0..1000)
            .map(|i| (i as f64 * 0.37).sin() * 1e3 + 400.0)
            .collect();
        let b: Vec<f64> = (0..1000).map(|i| (i as f64 * 0.11).cos()).collect();
        let c: Vec<f64> = (0..1000)
            .map(|i| {
                if i % 97 == 0 {
                    f64::NAN
                } else {
                    i as f64 * 1e-3
                }
            })
            .collect();
        let cols = [&a[..], &b[..], &c[..]];
        let pairs = [(0, 1), (1, 2), (0, 2), (2, 2)];
        let many = pair_sums_many(&cols, &pairs);
        for (s, &(i, j)) in many.iter().zip(&pairs) {
            assert_eq!(*s, pair_sums(cols[i], cols[j]));
        }
    }

    #[test]
    fn empty_and_all_missing_are_nan() {
        let m = moments(&[&[f64::NAN, f64::NAN][..], &[][..]], true);
        assert!(m.mean.iter().all(|x| x.is_nan()));
        assert_eq!(m.n, vec![0, 0]);
    }

    #[test]
    fn symmetric_series_has_zero_skewness() {
        let x = [-2.0, -1.0, 0.0, 1.0, 2.0];
        let m = moments(&[&x[..]], true);
        assert_eq!(m.mean[0], 0.0);
        assert_eq!(m.variance[0], 2.0);
        assert_eq!(m.skewness[0], 0.0);
    }

    #[test]
    fn selection_matches_sorting_rule() {
        let col: Vec<f64> = (0..1001)
            .map(|i| ((i * 7919) % 1009) as f64 * 0.5 - 3.0)
            .collect();
        for n in [2usize, 3, 4, 8, 1000, 1001] {
            for q in [0.25, 0.5, 0.75] {
                let got = quantiles(&col[..n], &[q])[0];
                assert_eq!(
                    got.to_bits(),
                    sorted_rule(&col[..n], q).to_bits(),
                    "n={n} q={q}"
                );
            }
        }
    }
}
