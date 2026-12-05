# SPDX-License-Identifier: AGPL-3.0-or-later
"""FFT lagged covariances agree with the direct lag sums (master plan D7)."""

from __future__ import annotations

import numpy as np
import pytest

from vortice import _core
from vortice.physics import correlation


def _series(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = np.convolve(rng.normal(size=6000), np.ones(20) / 20, mode="same")
    x = 0.6 * np.roll(w, 7) + 0.3 * rng.normal(size=6000)
    w[rng.choice(6000, 150, replace=False)] = np.nan
    x[300:340] = np.nan
    return w - np.nanmean(w), x - np.nanmean(x)


def test_cross_correlation_matches():
    w, x = _series(0)
    direct = _core.cross_correlation(w, x, 200)
    fft = correlation.cross_correlation(w, x, 200)
    assert np.allclose(fft, direct, rtol=1e-9, atol=1e-12)


def test_finkelstein_sims_matches():
    w, x = _series(1)
    v1, s1 = _core.finkelstein_sims(w, x, 150)
    v2, s2 = correlation.finkelstein_sims(w, x, 150)
    assert s1 == s2
    assert v2 == pytest.approx(v1, rel=1e-9)
