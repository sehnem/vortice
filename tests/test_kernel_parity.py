# SPDX-License-Identifier: AGPL-3.0-or-later
"""The side-by-side kernels against their definition, one lag or one pair at a time,
through the Python binding (plan 16, P3): in sequential numerics they must give the
same bits, not merely close values.

The reference sums are plain Python loops, strictly left to right over the valid
samples (`sum` and NumPy reductions use other orders). Signals: white noise `w` and a
copy delayed by 5 samples with added noise, with and without scattered gaps, over
several seeds."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vortice import _core
from vortice.stages.rotation import _matrix

N = 1200


def _pair(seed: int, gaps: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(N)
    x = np.roll(w, 5) + rng.standard_normal(N) * 0.5
    if gaps:
        w[rng.integers(0, N, size=30)] = np.nan
        x[rng.integers(0, N, size=30)] = np.nan
    return np.ascontiguousarray(w), np.ascontiguousarray(x)


def _sums(x, y) -> tuple[float, float, float, float]:
    """`n, Σx, Σy, Σxy` over the rows where both are valid, left to right."""
    n = sx = sy = sxy = 0.0
    for a, b in zip(x.tolist(), y.tolist(), strict=True):
        if not (math.isnan(a) or math.isnan(b)):
            n += 1.0
            sx += a
            sy += b
            sxy += a * b
    return n, sx, sy, sxy


def _cov(x, y) -> float:
    n, sx, sy, sxy = _sums(x, y)
    return math.nan if n == 0.0 else sxy / n - (sx / n) * (sy / n)


def _lagged(x, y, lag: int) -> float:
    """Covariance of `x[t]` and `y[t + lag]`."""
    return _cov(x[: len(x) - lag], y[lag:])


def _cross_correlation(w, x, max_lag: int) -> list[float]:
    seq = [math.nan] * (max_lag + 1)
    c0 = _lagged(w, x, 0)
    if math.isnan(c0) or c0 == 0.0:
        return seq
    seq[0] = 1.0
    for lag in range(1, min(max_lag, len(w) - 1) + 1):
        seq[lag] = _lagged(w, x, lag) / c0
    return seq


def _finkelstein_sims(w, x, m: int) -> tuple[float, int]:
    """Finkelstein & Sims (2001, eq. 8) summed over lags −m..m, and the lags skipped."""
    ww0, xx0, wx0 = _lagged(w, w, 0), _lagged(x, x, 0), _lagged(w, x, 0)
    var = 0.0 if math.isnan(ww0 + xx0 + wx0) else ww0 * xx0 + wx0 * wx0
    skipped = 0
    for lag in range(1, m + 1):
        if lag >= len(w):
            skipped += 1
            continue
        g = (_lagged(w, w, lag), _lagged(x, x, lag), _lagged(w, x, lag), _lagged(x, w, lag))
        if any(math.isnan(v) for v in g):
            skipped += 1
        else:
            var += 2.0 * g[0] * g[1] + 2.0 * g[2] * g[3]
    return var, skipped


def _bits(values) -> list[int]:
    return [int(v) for v in np.asarray(values, dtype=np.float64).view(np.int64)]


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cross_correlation_is_the_lag_by_lag_definition(seed: int, gaps: bool):
    w, x = _pair(seed, gaps)
    got = _core.cross_correlation(w, x, 40)
    assert got[0] == 1.0
    assert _bits(got) == _bits(_cross_correlation(w, x, 40))


def test_cross_correlation_without_valid_pairs_is_all_nan():
    w = np.full(N, np.nan)
    assert np.isnan(_core.cross_correlation(w, w.copy(), 10)).all()


def test_stopping_at_the_crossing_keeps_every_lag_up_to_it():
    w, x = _pair(4, gaps=True)
    full = _core.cross_correlation(w, x, 60)
    cut = 1.0 / math.e
    early = _core.cross_correlation(w, x, 60, cut)
    stop = next((k for k, r in enumerate(full) if math.isnan(r) or r < cut), len(full) - 1)
    assert 0 < stop < 60
    assert _bits(early[: stop + 1]) == _bits(full[: stop + 1])


@pytest.mark.parametrize("gaps", [False, True])
def test_finkelstein_sims_is_the_lag_by_lag_definition(gaps: bool):
    w, x = _pair(5, gaps)
    for m in (0, 1, 7, 30):
        var, skipped = _core.finkelstein_sims(w, x, m)
        ref = _finkelstein_sims(w, x, m)
        assert (_bits([var]), skipped) == (_bits([ref[0]]), ref[1]), m


def test_finkelstein_sims_counts_lags_beyond_the_series_as_skipped():
    w, x = _pair(6, gaps=False)
    w, x = np.ascontiguousarray(w[:40]), np.ascontiguousarray(x[:40])
    var, skipped = _core.finkelstein_sims(w, x, 55)
    ref = _finkelstein_sims(w, x, 55)
    assert skipped == ref[1] == 55 - 39
    assert _bits([var]) == _bits([ref[0]])


def test_scalars_sharing_w_give_the_bits_of_separate_calls():
    w, x = _pair(7, gaps=True)
    xs = np.ascontiguousarray(np.stack([x, np.roll(x, 3), x * 2.0]))
    ms = [12, 0, 30]
    many = _core.finkelstein_sims_many(w, xs, ms)
    for row, m, (var, skipped) in zip(xs, ms, many, strict=True):
        one = _core.finkelstein_sims(w, np.ascontiguousarray(row), m)
        assert (_bits([var]), skipped) == (_bits([one[0]]), one[1])


def _columns(seed: int) -> np.ndarray:
    """Columns missing the same records, one missing some of its own, one complete
    and one empty: every case of the pair sweep."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((6, N)) + np.arange(6)[:, None] * 100.0
    shared = rng.integers(0, N, size=25)
    data[:4, shared] = np.nan
    data[3, rng.integers(0, N, size=10)] = np.nan
    data[5] = np.nan
    return np.ascontiguousarray(data)


@pytest.mark.parametrize("infinite", [False, True])
def test_covariances_are_the_pair_by_pair_definition(infinite: bool):
    data = _columns(8)
    if infinite:
        data[2, 17] = np.inf
    pairs = [(i, j) for i in range(6) for j in range(i, 6)]
    cov, n = _core.covariances(data, pairs)
    for k, (i, j) in enumerate(pairs):
        assert _bits([cov[k]]) == _bits([_cov(data[i], data[j])]), (i, j)
        assert n[k] == int(_sums(data[i], data[j])[0])


def _differences(x: np.ndarray) -> np.ndarray:
    d = np.full(len(x), np.nan)
    ok = ~np.isnan(x[1:]) & ~np.isnan(x[:-1])
    d[1:][ok] = x[1:][ok] - x[:-1][ok]
    return d


def _max_covariance_lag(x, y, lo: int, hi: int, stochastic: bool) -> int:
    """The lag in [lo, hi] (y delayed against x) of largest |covariance|, the first on a
    tie, 0 when none is positive; with `stochastic`, of the first differences taken
    within each lag's overlap (its first pair has none)."""
    n = len(x)
    if stochastic:
        x, y = _differences(x), _differences(y)
    s = 1 if stochastic else 0
    best, lag = 0.0, 0
    for i in range(lo, hi + 1):
        m = n - abs(i)
        if m <= 0:
            continue
        a, k = abs(i), min(s, m)
        c = _cov(x[a + k : a + m], y[k:m]) if i < 0 else _cov(x[k:m], y[a + k : a + m])
        c = 0.0 if math.isnan(c) else c
        if abs(c) > best:
            best, lag = abs(c), i
    return lag


@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("seed", [10, 11, 12, 13, 14])
def test_covariance_maximum_is_the_lag_by_lag_definition(seed: int, gaps: bool, stochastic: bool):
    w, x = _pair(seed, gaps)
    got = _core.max_covariance_lag(w, x, -20, 20, stochastic)
    assert got == _max_covariance_lag(w, x, -20, 20, stochastic)
    if not stochastic:
        assert got == 5  # x is w delayed by 5 samples


def test_a_single_lag_window_returns_that_lag_or_0():
    w, x = _pair(15, gaps=False)
    assert _core.max_covariance_lag(w, x, 0, 0, False) == 0
    assert _core.max_covariance_lag(w, x, 3, 3, False) == 3
    nan = np.full(N, np.nan)
    assert _core.max_covariance_lag(nan, x, -5, 5, False) == 0


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize(("axis", "angle"), [(2, 37.5), (1, -4.2), (0, 1.3)])
def test_rotation_is_the_matrix_product_per_sample(seed: int, axis: int, angle: float):
    """R·(u, v, w) per sample, each component r0·u + r1·v + r2·w left to right; a
    sample missing any component is left as it is."""
    rng = np.random.default_rng(seed)
    uvw = rng.normal([[2.0], [0.5], [0.1]], [[1.0], [0.5], [0.3]], (3, 500))
    uvw[0, 17] = uvw[2, 40] = np.nan
    r = _matrix(axis, angle)
    got = _core.rotate(np.ascontiguousarray(uvw), r)
    m = np.asarray(r).reshape(3, 3)
    ok = ~np.isnan(uvw).any(axis=0)
    want = uvw.copy()
    for k in range(3):
        want[k, ok] = m[k, 0] * uvw[0, ok] + m[k, 1] * uvw[1, ok] + m[k, 2] * uvw[2, ok]
    assert _bits(got.ravel()) == _bits(want.ravel())
