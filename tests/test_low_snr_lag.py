# SPDX-License-Identifier: AGPL-3.0-or-later
"""Low signal-to-noise lags (Langford et al. 2015; plan 08, COR-13): on a weak channel
with a known lag, plain covariance maximization lands on noise peaks while the
significance rule falls back to the prescribed lag; a strong channel keeps its found
lag."""

from __future__ import annotations

import numpy as np

from vortice import _core
from vortice.config.processing import LowSnr
from vortice.stages.timelag import cross_covariance, significant_lag

N, FREQ, LAG, LO, HI = 18000, 10.0, 20, 0, 60


def _pair(seed: int, a: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 1.0, N)
    x = rng.normal(0.0, 1.0, N)
    x[LAG:] += a * w[: N - LAG]  # x lags w by LAG samples
    return w, x


def test_cross_covariance_matches_the_direct_sum():
    w, x = _pair(0, 0.5)
    lags = np.array([-5, 0, LAG, 33])
    c = cross_covariance(w, x, lags)
    for lag, v in zip(lags, c, strict=True):
        a, b = (w[: N - lag], x[lag:]) if lag >= 0 else (w[-lag:], x[: N + lag])
        assert (
            v == np.float64(np.mean((a - w.mean()) * (b - x.mean()))).round(12)
            or abs(v - np.mean((a - w.mean()) * (b - x.mean()))) < 1e-12
        )


def test_weak_channel_falls_back_strong_channel_keeps_its_lag():
    opt = LowSnr(enabled=True)
    plain_right = rule_right = 0
    for seed in range(20):
        w, x = _pair(seed, 0.008)
        plain = _core.max_covariance_lag(w, x, LO, HI, False)
        rl, snr = significant_lag(w, x, LO, HI, FREQ, opt)
        used = rl if snr >= opt.threshold_sd else LAG  # LAG is the nominal lag here
        plain_right += plain == LAG
        rule_right += used == LAG
    # A 3-SD rule over 61 candidate lags still lets ~1 in 10 noise peaks through.
    assert plain_right <= 5 and rule_right >= 17
    w, x = _pair(99, 0.3)
    rl, snr = significant_lag(w, x, LO, HI, FREQ, opt)
    assert rl == LAG and snr > 10.0


def test_smoothing_keeps_a_strong_peak():
    # A box of 2m + 1 lags flattens a one-lag peak into a plateau that wide.
    w, x = _pair(5, 0.3)
    rl, _snr = significant_lag(w, x, LO, HI, FREQ, LowSnr(enabled=True, smooth_lags=2))
    assert abs(rl - LAG) <= 2
