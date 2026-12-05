# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ogive convergence check (Moncrieff et al. 2004; plan 10, SPC-10)."""

from __future__ import annotations

import numpy as np
import pytest

from vortice.stages.ogive import low_fraction, ogive

N = 18000  # 30 min at 10 Hz


def test_the_ogive_ends_at_the_covariance():
    rng = np.random.default_rng(0)
    w = rng.normal(size=N)
    x = 0.5 * w + rng.normal(size=N)
    w, x = w - w.mean(), x - x.mean()
    assert ogive(w, x)[0] == pytest.approx(float(np.mean(w * x)), rel=1e-12)


def test_turbulence_levels_off_a_slow_shared_wave_does_not():
    rng = np.random.default_rng(1)
    w = rng.normal(size=N)
    x = 0.5 * w + rng.normal(size=N)
    assert abs(low_fraction(w - w.mean(), x - x.mean(), 4)) < 0.05
    # A shared wave longer than the period (45 min) that 30 min can't resolve.
    t = np.arange(N) / 10.0
    wave = np.sin(2 * np.pi * t / 2700.0)
    w2, x2 = w + 0.8 * wave, x + 0.8 * wave
    frac = low_fraction(w2 - w2.mean(), x2 - x2.mean(), 4)
    assert frac > 0.2
