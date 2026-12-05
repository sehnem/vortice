# SPDX-License-Identifier: AGPL-3.0-or-later
"""Analyzer noise and flux limit of detection (plan 11, QC-10)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vortice.stages.detection import random_error_cov, white_noise_sd

N = 18000


def _turbulence(seed: int) -> np.ndarray:
    """A series with an f^(-5/3) spectrum (structure function ~ tau^(2/3)), unit SD."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(N, d=0.1)
    amp = np.zeros_like(f)
    amp[1:] = f[1:] ** (-5.0 / 6.0)
    x = np.fft.irfft(amp * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)), N)
    return x / x.std()


@pytest.mark.parametrize(("sd", "rel"), [(0.1, 0.15), (0.3, 0.05)])
def test_added_white_noise_is_recovered(sd: float, rel: float):
    # Noise well below the signal's lag-1 increments (~0.05 here) is not resolved.
    for seed in range(3):
        x = _turbulence(seed) + np.random.default_rng(100 + seed).normal(0.0, sd, N)
        assert white_noise_sd(x, 5) == pytest.approx(sd, rel=rel)


def test_a_smooth_signal_has_almost_no_noise():
    x = np.sin(2 * np.pi * (np.arange(N) / 10.0) / 600.0)
    est = white_noise_sd(x, 5)
    assert math.isnan(est) or est < 0.01 * x.std()


def test_random_error_of_independent_series():
    rng = np.random.default_rng(5)
    errs = []
    for _ in range(5):
        w, x = rng.normal(0.0, 1.0, N), rng.normal(0.0, 2.0, N)
        errs.append(random_error_cov(w, x, (1500, 1800)))
    # Independent white series: the cross-covariance's SD is sigma_w sigma_x / sqrt(n).
    assert np.mean(errs) == pytest.approx(2.0 / math.sqrt(N), rel=0.15)
