# SPDX-License-Identifier: AGPL-3.0-or-later
"""Median/MAD despiking (Mauder et al. 2013; plan 07, SCR-10)."""

from __future__ import annotations

import numpy as np

from vortice.stages.screening import mauder_13


def test_spikes_found_and_interpolated():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, (1, 18000))
    x[0, 100] = 50.0
    x[0, 5000:5003] = -40.0
    out, spikes, replaced = mauder_13(x, 7.0, True)
    assert spikes[0] == 4 and replaced[0] == 4
    assert out[0, 100] == (x[0, 99] + x[0, 101]) / 2.0
    assert np.abs(out[0]).max() < 7.0
    untouched = np.ones(18000, dtype=bool)
    untouched[[100, 5000, 5001, 5002]] = False
    assert np.array_equal(out[0, untouched], x[0, untouched])


def test_counting_only_and_nan():
    x = np.array([[0.0, 1.0, -1.0, 0.5, np.nan, 100.0, -0.5, 0.2]])
    out, spikes, replaced = mauder_13(x, 7.0, False)
    assert spikes[0] == 1 and replaced[0] == 0
    assert np.array_equal(out, x, equal_nan=True)
