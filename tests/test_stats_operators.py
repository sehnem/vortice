# SPDX-License-Identifier: AGPL-3.0-or-later
"""Period statistics kernels: the prototype's known answers (plan 18, TST-2) and the
moments against their definition, bit for bit.

Variables are rows (variables × samples). Means carry the second-pass residual
correction; variances and covariances are population (over n); skewness and kurtosis
are Σd³/(σ³(n−1)) and Σd⁴/(σ⁴(n−1)), d the residual from the first-pass mean."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vortice import _core


def _rows(*cols) -> np.ndarray:
    return np.ascontiguousarray(np.array(cols, dtype=np.float64))


def _moments(data: np.ndarray):
    n, mean, var, skw, kur = _core.moments(np.ascontiguousarray(data))
    return n, mean, var, skw, kur


def _definition(x: np.ndarray) -> tuple[int, float, float, float, float]:
    """The moments of one variable, left to right over its valid samples."""
    v = [a for a in x.tolist() if not math.isnan(a)]
    n = len(v)
    if n == 0:
        return 0, math.nan, math.nan, math.nan, math.nan
    s = s2 = 0.0
    for a in v:
        s += a
        s2 += a * a
    raw = s / n
    var = s2 / n - raw * raw
    corr = s3 = s4 = 0.0
    for a in v:
        d = a - raw
        corr += d
        d2 = d * d
        s3 += d2 * d
        s4 += d2 * d2
    sd = math.sqrt(var) if var >= 0.0 else math.nan
    skw = kur = math.nan
    if n >= 2 and not math.isnan(sd) and sd != 0.0:
        sd2 = sd * sd
        skw = s3 / (sd2 * sd * (n - 1))
        kur = s4 / (sd2 * sd2 * (n - 1))
    return n, raw + corr / n, var, skw, kur


def _bits(values) -> list[int]:
    return [int(b) for b in np.asarray(values, dtype=np.float64).view(np.int64)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_moments_are_their_definition(seed: int):
    rng = np.random.default_rng(seed)
    data = rng.uniform(-10, 10, (14, 1000)) + np.arange(14)[:, None] * 300.0
    data[3, rng.integers(0, 1000, 40)] = np.nan
    data[5] = np.nan
    data[7, 1:] = np.nan
    got = _moments(data)
    for j in range(14):
        want = _definition(data[j])
        assert int(got[0][j]) == want[0]
        assert _bits([got[k][j] for k in range(1, 5)]) == _bits(want[1:]), j


def test_means_known_values():
    _, mean, *_ = _moments(_rows([1.0, 3.0, 5.0], [2.0, 4.0, 6.0]))
    assert mean.tolist() == [3.0, 4.0]
    assert _moments(_rows([7.0]))[1][0] == 7.0
    assert _moments(_rows([1.0, np.nan, 3.0]))[1][0] == 2.0


def test_without_valid_samples_everything_is_nan():
    n, mean, var, skw, kur = _moments(np.full((2, 3), np.nan))
    assert n.tolist() == [0, 0]
    assert np.isnan(np.concatenate([mean, var, skw, kur])).all()


def test_the_variance_is_population():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert _moments(_rows(x))[2][0] == pytest.approx((x**2).mean() - x.mean() ** 2, rel=1e-14)


def test_symmetric_samples_have_no_skewness():
    assert _moments(_rows([-2.0, -1.0, 0.0, 1.0, 2.0]))[3][0] == pytest.approx(0.0, abs=1e-14)


def test_without_spread_skewness_and_kurtosis_are_nan():
    _, _, var, skw, kur = _moments(_rows([0.0, 0.0, 0.0]))
    assert var[0] == 0.0 and math.isnan(skw[0]) and math.isnan(kur[0])


def test_a_single_sample_has_no_skewness():
    assert math.isnan(_moments(_rows([5.0]))[3][0])


def test_normal_samples_have_kurtosis_near_3():
    x = np.random.default_rng(7).normal(0, 1, 10000)
    assert 2.5 < _moments(_rows(x))[4][0] < 3.5


def _cov_matrix(data: np.ndarray) -> np.ndarray:
    m = len(data)
    pairs = [(i, j) for i in range(m) for j in range(m)]
    cov, _ = _core.covariances(np.ascontiguousarray(data), pairs)
    return np.asarray(cov).reshape(m, m)


def test_the_covariance_matrix_is_symmetric():
    data = np.random.default_rng(0).uniform(0, 100, (6, 500))
    c = _cov_matrix(data)
    assert _bits(c.ravel()) == _bits(c.T.ravel())


def test_the_covariance_diagonal_is_the_population_variance():
    data = np.random.default_rng(1).uniform(0, 10, (4, 200))
    c = _cov_matrix(data)
    for j in range(4):
        x = data[j]
        assert abs(c[j, j] - ((x**2).mean() - x.mean() ** 2)) < 1e-12


def test_a_variable_without_values_has_no_covariance():
    c = _cov_matrix(_rows([1.0, 2.0, 3.0], [np.nan] * 3))
    assert np.isnan([c[0, 1], c[1, 0], c[1, 1]]).all() and not np.isnan(c[0, 0])


def test_a_single_variable_covariance_is_its_variance():
    x = np.random.default_rng(2).normal(3.0, 2.0, 300)
    cov, n = _core.covariances(_rows(x), [(0, 0)])
    assert _bits(cov) == _bits([_moments(_rows(x))[2][0]]) and n.tolist() == [300]


def test_quantiles_known_values():
    q = _core.quantiles(_rows([3.0, 1.0, 4.0, 2.0]), [0.5])
    assert q[0, 0] == 2.5
    assert math.isnan(_core.quantiles(_rows([5.0]), [0.5])[0, 0])
    assert np.isnan(_core.quantiles(np.full((2, 5), np.nan), [0.5])).all()


def test_directions_known_values():
    mean, sd = _core.direction_stats(np.full(3, 90.0))
    assert mean == pytest.approx(90.0, abs=1e-10) and sd == pytest.approx(0.0, abs=1e-6)
    mean, sd = _core.direction_stats(np.full(4, np.nan))
    assert math.isnan(mean) and math.isnan(sd)
