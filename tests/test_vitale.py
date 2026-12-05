# SPDX-License-Identifier: AGPL-3.0-or-later
"""Robust cleaning (Vitale et al. 2020; plan 11, QC-11)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vortice.physics import vitale as vt

N = 18000
RNG = np.random.default_rng


def test_qn_estimates_the_gaussian_sd():
    assert vt.qn(RNG(0).normal(0.0, 2.0, 1500)) == pytest.approx(2.0, rel=0.08)


def test_missing_records():
    x = np.zeros(N)
    x[100:1100] = np.nan  # 100 s at 10 Hz, 5.6 %
    statement, fmr, lgd = vt.missing(x, 0.1)
    assert fmr == pytest.approx(1000 / N * 100.0) and lgd == pytest.approx(100.0)
    assert statement == vt.MOD
    x[5000:7000] = np.nan  # 200 s gap
    assert vt.missing(x, 0.1)[0] == vt.SEV


def test_extremes_and_kurtosis():
    g = RNG(1).normal(size=N)
    assert vt.extremes(g - g.mean(), g)[0] == vt.NO
    assert vt.kurtosis_of_differences(g)[0] == vt.NO
    spiky = g.copy()
    spiky[::40] += 40.0  # 2.5 % of the samples far out
    assert vt.extremes(spiky - spiky.mean(), spiky)[0] == vt.SEV
    # Rare spikes are what the kurtosis of the differences catches.
    rare = g.copy()
    rare[::500] += 40.0
    assert vt.kurtosis_of_differences(rare)[0] == vt.SEV


def test_low_signal_resolution():
    rng = RNG(2)
    w = rng.normal(size=N)
    smooth = np.cumsum(rng.normal(size=N)) * 0.01 + 0.3 * w
    assert vt.low_signal_resolution(w, smooth)[0] == vt.NO
    coarse = np.round(smooth / 0.5) * 0.5  # few resolution steps: many repeats
    s_fine = vt.low_signal_resolution(w, smooth)[1]
    s_coarse = vt.low_signal_resolution(w, coarse)[1]
    assert s_coarse < s_fine


def test_m98_stationarity():
    rng = RNG(3)
    w = rng.normal(size=N)
    x = 0.5 * w + rng.normal(size=N)
    assert vt.stationarity_m98(w, x)[1] < 3.0
    y = x.copy()
    y[N // 2 :] = -0.5 * w[N // 2 :] + rng.normal(size=N // 2)  # the flux flips sign
    assert vt.stationarity_m98(w, y)[0] == vt.SEV


def test_outliers_of_a_diurnal_series():
    rng = RNG(4)
    n = 48 * 30
    t = np.arange(n)
    y = 200.0 * np.clip(np.sin(2 * math.pi * (t % 48 - 12) / 48.0), 0.0, None)
    y = y + 0.5 * t / 48.0 + rng.normal(0.0, 10.0, n)
    bad = [100, 400, 777, 1001, 1300]
    y[bad] += 300.0
    out = vt.outliers(y, 48)
    assert all(out[bad])
    assert out.sum() <= len(bad) + 0.01 * n
