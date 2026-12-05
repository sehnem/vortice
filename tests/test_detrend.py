# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detrending kernels against their definitions, bit for bit (plan 18, TST-2): the
prototype's cases, without gaps, with gaps, over several seeds, and with a period
shorter than the window. Variables are rows.

Running mean and exponential average (Rannik & Vesala 1999; McMillen 1988) start
with the cumulative mean of the first `window` samples; a missing sample carries the
previous trend forward. The linear detrend fits each chunk by least squares on the
valid samples, the abscissa counting valid samples only."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vortice import _core


def _data(seed: int, gaps: bool, n: int = 3000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    data = np.array(
        [
            5.0 + 0.002 * t + rng.normal(0, 1, n),
            300.0 + np.sin(t / 200.0) + rng.normal(0, 0.1, n),
            rng.normal(0, 3, n),
        ]
    )
    if gaps:
        data[0, rng.integers(0, n, 60)] = np.nan
        data[1, 100:130] = np.nan
        data[2, :7] = np.nan  # missing before the first valid sample
    return np.ascontiguousarray(data)


def _fluct(x: list[float], trend: list[float]) -> list[float]:
    return [
        math.nan if math.isnan(v) or math.isnan(t) else v - t for v, t in zip(x, trend, strict=True)
    ]


def _warmup(x: list[float], window: int) -> list[float]:
    trend = [math.nan] * len(x)
    s, c = 0.0, 0
    for i, v in enumerate(x[:window]):
        if not math.isnan(v):
            s, c = s + v, c + 1
        trend[i] = s / c if c else math.nan
    return trend


def _previous(trend: list[float], i: int, window: int) -> int | None:
    return next((i - b for b in range(1, window + 1) if not math.isnan(trend[i - b])), None)


def _running_mean(x: list[float], window: int) -> list[float]:
    trend = _warmup(x, window)
    for i in range(window, len(x)):
        xi, old = x[i], x[i - window]
        if not math.isnan(xi) and not math.isnan(old):
            r = _previous(trend, i, window)
            trend[i] = math.nan if r is None else trend[r] + (xi - old) / window
        else:
            trend[i] = trend[i - 1]
    return _fluct(x, trend)


def _exponential(x: list[float], window: int, b: float) -> list[float]:
    trend = _warmup(x, window)
    for i in range(window, len(x)):
        if math.isnan(x[i]):
            trend[i] = trend[i - 1]
        elif (r := _previous(trend, i, window)) is not None:
            trend[i] = b * trend[r] + (1.0 - b) * x[i]
    return _fluct(x, trend)


def _linear(x: list[float], chunk: int) -> list[float]:
    n = len(x)
    out = [math.nan] * n
    bounds = [(0, n)] if n < chunk else []
    k = 0
    while n >= chunk:
        k += 1
        lo = (k - 1) * chunk
        hi = k * chunk if n - k * chunk >= chunk else n
        bounds.append((lo, hi))
        if hi == n:
            break
    for lo, hi in bounds:
        sx1 = sx2 = st = st2 = 0.0
        nn = 0
        for v in x[lo:hi]:
            if not math.isnan(v):
                t = float(nn)
                sx1, sx2, st, st2, nn = sx1 + v * t, sx2 + v, st + t, st2 + t * t, nn + 1
        if nn == 0:
            continue
        mean = sx2 / nn
        b = (sx1 - sx2 * st / nn) / (st2 - st * st / nn) if nn > 1 else math.nan
        for m, i in enumerate(range(lo, hi)):
            trend = mean + b * (m - st / nn)
            if not math.isnan(x[i]) and not math.isnan(trend):
                out[i] = x[i] - trend
    return out


def _bits(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64).view(np.int64)


def _check(got: np.ndarray, rows: list[list[float]]) -> None:
    for j, want in enumerate(rows):
        assert (_bits(got[j]) == _bits(want)).all(), j


SEEDS = [0, 1, 2, 3, 4]


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_running_mean_is_its_definition(seed: int, gaps: bool):
    data = _data(seed, gaps)
    _check(_core.running_mean_detrend(data, 250), [_running_mean(r, 250) for r in data.tolist()])


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_exponential_average_is_its_definition(seed: int, gaps: bool):
    data = _data(seed, gaps)
    b = math.exp(-0.1 / 25.0)
    got = _core.exponential_detrend(data, 250, b)
    _check(got, [_exponential(r, 250, b) for r in data.tolist()])


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_linear_detrend_is_its_definition(seed: int, gaps: bool):
    data = _data(seed, gaps)
    for chunk in (3000, 1000, 700):  # one chunk, whole chunks, a longer last chunk
        _check(_core.linear_detrend(data, chunk), [_linear(r, chunk) for r in data.tolist()])


def test_a_period_shorter_than_the_window():
    data = _data(5, gaps=True, n=120)
    _check(_core.running_mean_detrend(data, 250), [_running_mean(r, 250) for r in data.tolist()])
    b = math.exp(-0.1 / 25.0)
    _check(
        _core.exponential_detrend(data, 250, b), [_exponential(r, 250, b) for r in data.tolist()]
    )
    _check(_core.linear_detrend(data, 250), [_linear(r, 250) for r in data.tolist()])


def test_a_variable_without_values_has_no_fluctuations():
    data = _data(6, gaps=False)
    data[1] = np.nan
    for got in (
        _core.running_mean_detrend(data, 250),
        _core.exponential_detrend(data, 250, 0.99),
        _core.linear_detrend(data, 1000),
    ):
        assert np.isnan(got[1]).all() and not np.isnan(got[0]).any()


def test_a_linear_trend_leaves_only_the_noise():
    t = np.arange(2000, dtype=np.float64)
    x = np.ascontiguousarray([3.0 + 0.01 * t])
    assert np.abs(_core.linear_detrend(x, 2000)).max() < 1e-9
