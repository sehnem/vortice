# SPDX-License-Identifier: AGPL-3.0-or-later
"""Despiking (Vickers & Mahrt 1997) against its definition, and the user-variable
despiking's known answers (plan 18, TST-2 and TST-3).

The main despiking is compared bit for bit with a plain implementation of the
method: windows of `len` samples every `step` samples, each window's mean
(residual-corrected) and N−1 standard deviation from left-to-right sums, applied to
the `step` rows around its centre; a run of at most `max_run` samples beyond the
limits is a spike, replaced by linear interpolation; passes repeat with the limits
raised while any variable had a new spike. Inputs are the prototype's (standard
normal columns, five samples per column multiplied by 20).

The user-variable cases are the prototype's known answers, same seeds and inputs,
same expected checksums and samples, same tolerances."""

from __future__ import annotations

import numpy as np
import pytest

from vortice import _core

N, NN, STEP = 6000, 3000, 100  # 10 min at 10 Hz, 5-min windows
LIMITS = [3.5, 3.5, 5.0, 3.5, 3.5, 3.5, 3.5]  # u, v, w, then scalars
MAX_RUN = 3


def _data(seed: int) -> np.ndarray:
    """Columns as rows (the kernel's layout), with injected spikes."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((N, len(LIMITS)))
    for j in range(len(LIMITS)):
        data[rng.integers(10, N - 10, size=5), j] *= 20.0
    return np.ascontiguousarray(data.T)


def _sum(v: np.ndarray) -> float:
    """Strictly left to right."""
    return float(np.add.accumulate(v)[-1]) if v.size else 0.0


def _mean_sd(w: np.ndarray) -> tuple[float, float]:
    ok = ~np.isnan(w)
    n = float(ok.sum())
    raw = _sum(np.where(ok, w, 0.0)) / n if n else np.nan
    mean = raw + _sum(np.where(ok, w - raw, 0.0)) / n if n else np.nan
    if np.isnan(mean) or n < 2:
        return mean, np.nan
    d = np.where(ok, w - mean, 0.0)
    return mean, float(np.sqrt(_sum(d * d) / (n - 1.0)))


def _local(x: np.ndarray, length: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Each row's window mean and standard deviation (0 and 0 without a window)."""
    n = len(x)
    mean, sd = np.zeros(n), np.zeros(n)
    count = 0 if n <= length else (n - length) // step + 1
    for k in range(count):
        m, s = _mean_sd(x[k * step : k * step + length])
        imin = length // 2 - step // 2 + k * step
        imax = length // 2 + step // 2 - 1 + k * step
        mean[max(imin - 1, 0) : max(min(imax, n), 0)] = m
        sd[max(imin - 1, 0) : max(min(imax, n), 0)] = s
        if k == 0:
            mean[: max(min(imin, n), 0)], sd[: max(min(imin, n), 0)] = m, s
        if k == count - 1:
            mean[max(imax - 1, 0) :], sd[max(imax - 1, 0) :] = m, s
    return mean, sd


def _pass(x, mean, sd, lim, max_run, replace, flagged) -> tuple[int, int]:
    """One marking pass; `x` and `flagged` change in place. Returns (spikes, samples)."""
    spikes = samples = 0
    hi0, lo0 = mean[0] + lim * sd[0], mean[0] - lim * sd[0]
    if not np.isnan(x[0]) and (x[0] > hi0 or x[0] < lo0):
        x[0] = hi0 if x[0] > hi0 else lo0
        if not flagged[0]:
            spikes, samples, flagged[0] = 1, 1, True
    cnt = 0
    for i in range(1, len(x)):
        v = x[i]
        if np.isnan(v):
            cnt += cnt != 0
        elif v > mean[i] + lim * sd[i] or v < mean[i] - lim * sd[i]:
            cnt += 1
        elif 0 < cnt <= max_run:
            if not flagged[i - cnt : i].any():
                spikes, samples = spikes + 1, samples + cnt
            flagged[i - cnt : i] = True
            prev = i - cnt - 1
            if replace and prev >= 0 and not np.isnan(x[prev]):
                m = (x[i] - x[prev]) / (cnt + 1)
                for k in range(1, cnt + 1):
                    x[prev + k] = m * k + x[prev]
            cnt = 0
        elif cnt > max_run:
            cnt = 0
    return spikes, samples


def _despike(data, limits, length, step, max_run, replace, max_passes, lim_step):
    data = data.copy()
    lims = list(limits)
    flagged = np.zeros(data.shape, bool)
    spikes = np.zeros(len(data), np.uint64)
    samples = np.zeros(len(data), np.uint64)
    passes = 0
    while True:
        passes += 1
        again = False
        for j, x in enumerate(data):
            c = _pass(x, *_local(x, length, step), lims[j], max_run, replace, flagged[j])
            spikes[j] += c[0]
            samples[j] += c[1]
            again |= c[0] != 0
        if not (again and passes < max_passes):
            return data, spikes, samples, passes
        lims = [lim + lim_step for lim in lims]


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.int64)


@pytest.mark.parametrize("replace", [True, False])
@pytest.mark.parametrize("seed", [1, 10, 11, 12, 13, 14])
def test_despiking_is_its_definition(seed: int, replace: bool):
    data = _data(seed)
    data[3, 2000:2004] = np.nan  # a gap inside a run's reach
    got = _core.despike(data, LIMITS, NN, STEP, MAX_RUN, replace, 10, 0.1)
    want = _despike(data, LIMITS, NN, STEP, MAX_RUN, replace, 10, 0.1)
    assert (_bits(got[0]) == _bits(want[0])).all()
    assert got[1].tolist() == want[1].tolist()
    assert got[2].tolist() == want[2].tolist()
    assert got[3] == want[3]
    assert sum(want[1]) > 0  # the injected spikes were found


def test_the_first_sample_is_clipped_to_the_window_limits():
    data = _data(2)
    data[0, 0] = 80.0
    data[1, 0] = -80.0
    got = _core.despike(data, LIMITS, NN, STEP, MAX_RUN, True, 10, 0.1)
    want = _despike(data, LIMITS, NN, STEP, MAX_RUN, True, 10, 0.1)
    assert (_bits(got[0]) == _bits(want[0])).all()
    # Clipped, not interpolated (a later pass may clip it again to its own limits),
    # and counted once.
    assert 0.0 < got[0][0, 0] < 80.0 and -80.0 < got[0][1, 0] < 0.0
    assert got[1].tolist() == want[1].tolist()


def test_runs_longer_than_the_limit_are_kept():
    data = _data(3)
    data[0, 3000:3004] = 50.0  # four samples: longer than MAX_RUN
    got = _core.despike(data, LIMITS, NN, STEP, MAX_RUN, True, 10, 0.1)
    assert (got[0][0, 3000:3004] == 50.0).all()


def test_a_period_shorter_than_a_window_clips_only_the_first_sample():
    """With no complete window every row's statistics are 0 and 0: the first sample of
    each variable is clipped to 0 (one spike each), and no run can end, since no
    other sample is within the limits."""
    data = _data(4)[:, : NN - 1].copy()
    out, spikes, samples, passes = _core.despike(data, LIMITS, NN, STEP, MAX_RUN, True, 10, 0.1)
    assert (out[:, 0] == 0.0).all() and (_bits(out[:, 1:]) == _bits(data[:, 1:])).all()
    assert spikes.tolist() == samples.tolist() == [1] * len(LIMITS) and passes == 2


# User variables: one shared limit 3.5 raised by 0.1 per pass, up to 10 passes, runs of
# up to 4 samples, 5-min windows (300 samples at 1 Hz) every 100 samples.


def _despike_user(arr: np.ndarray) -> np.ndarray:
    return _core.despike_user(np.ascontiguousarray(arr.T), 3.5, 300, 100, 4, 10, 0.1).T


def test_user_despiking_known_answer_two_columns():
    rng = np.random.default_rng(11)
    arr = rng.normal(1.0, 0.3, (3000, 2))
    arr[800:802, 0] = 40.0
    arr[1500, 1] = -30.0
    arr[200:203, 1] = np.nan
    out = _despike_user(arr)
    assert np.nansum(out) == pytest.approx(6030.744582641129, rel=0, abs=1e-9)
    np.testing.assert_allclose(
        out[800], [0.921939677242963, 0.9133711388192348], rtol=0, atol=1e-12
    )


def test_user_despiking_known_answer_wider_spread():
    rng = np.random.default_rng(21)
    arr = rng.normal(2.0, 0.4, (4000, 2))
    arr[1000:1002, 0] = 30.0
    arr[2500, 1] = -20.0
    arr[300:303, 1] = np.nan
    out = _despike_user(arr)
    assert np.nansum(out) == pytest.approx(16024.212179423563, rel=0, abs=1e-9)
    np.testing.assert_allclose(
        out[1000], [2.102764899645688, 2.4793401370383243], rtol=0, atol=1e-12
    )


def test_user_despiking_known_answer_single_column():
    """One user variable: window sums are pairwise (the single-column rule)."""
    rng = np.random.default_rng(22)
    arr = rng.normal(1.5, 0.25, (4000, 1))
    arr[1800:1802, 0] = 25.0
    arr[500:503, 0] = np.nan
    out = _despike_user(arr)
    assert np.nansum(out) == pytest.approx(6001.496067352581, rel=0, abs=1e-9)
    np.testing.assert_allclose(out[1800], [1.3543361615454907], rtol=0, atol=1e-12)


def test_user_despiking_cleans_an_excursion_next_to_a_gap():
    """A gap does not shift the window baseline: the excursion is still removed."""
    rng = np.random.default_rng(7)
    arr = rng.normal(2.0, 0.05, (3000, 1))
    arr[1490:1494, 0] = np.nan
    arr[1500:1503, 0] = 500.0
    out = _despike_user(arr)
    assert abs(np.nanmean(out) - 2.0) < 0.1
    assert np.isnan(out[1490:1494, 0]).all()
