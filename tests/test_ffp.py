# SPDX-License-Identifier: AGPL-3.0-or-later
"""Kljun et al. (2015) FFP 1-D distances (plan 11, QC-12)."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from vortice.physics.footprint import (
    _FFP_A,
    _FFP_B,
    _FFP_C,
    _FFP_D,
    boundary_layer_height,
    footprint,
    kljun_04,
    kljun_15,
)


def test_distances_are_ordered_and_scale_with_k_u_over_ustar():
    f = kljun_15(0.4, -50.0, 3.0, 2.5, 1000.0)
    xs = [f.offset, f.x10, f.x30, f.x50, f.x70, f.x80, f.x90]
    assert all(a < b for a, b in pairwise(xs))
    assert f.offset < f.peak < f.x50
    g = kljun_15(0.2, -50.0, 3.0, 2.5, 1000.0)
    assert g.x50 / f.x50 == pytest.approx(2.0, rel=1e-12)  # u/u* doubled
    scale = 2.5 * 0.4 * 3.0 / 0.4 / (1.0 - 2.5 / 1000.0)  # FFP's k = 0.4
    assert f.peak == pytest.approx((-_FFP_C / _FFP_B + _FFP_D) * scale, rel=1e-9)


def test_the_r_distances_hold_r_of_the_parameterized_footprint():
    x = np.linspace(_FFP_D + 1e-6, 2000.0, 4_000_000)
    f = _FFP_A * (x - _FFP_D) ** _FFP_B * np.exp(-_FFP_C / (x - _FFP_D))
    cum = np.cumsum(f)
    cum /= cum[-1]
    for r in (0.1, 0.5, 0.8):
        xr = -_FFP_C / math.log(r) + _FFP_D
        got = float(np.interp(xr, x, cum))
        # The fit's a and b are close to, not exactly, c and -2 (where it is exact).
        assert got == pytest.approx(r, abs=0.03)


def test_validity_and_boundary_layer_height():
    assert math.isnan(kljun_15(0.05, -50.0, 3.0, 2.5, 1000.0).x50)  # u* < 0.1
    assert math.isnan(kljun_15(0.4, -0.1, 3.0, 2.5, 1000.0).x50)  # zm/L < -15.5
    assert boundary_layer_height(-50.0, 0.4, -30.0) == 1000.0
    h = boundary_layer_height(100.0, 0.3, -30.0)
    assert 50.0 < h < 1000.0
    f = footprint("kljun_15", 0.1, 0.4, -0.05, 3.0, -50.0, 3.0, 0.5, 0.1, latitude_deg=-30.0)
    assert f.model == "kljun_15" and f.x90 > f.x10 > 0.0


# The 2004 parameterization and the model choice: the prototype's known answers
# (plan 18, TST-6).


def test_kljun_04_needs_a_large_enough_ustar():
    assert math.isnan(kljun_04(0.5, 0.1, -0.1, 2.5, 0.01).peak)


def test_kljun_04_needs_a_measurement_height_of_a_metre():
    assert math.isnan(kljun_04(0.5, 0.4, -0.1, 0.8, 0.01).peak)


def test_without_a_model_there_is_no_footprint():
    fp = footprint("none", 0.25, 0.4, -0.1, 3.0, -100.0, 3.0, 0.5, 0.01)
    assert fp.model == "none" and math.isnan(fp.peak)


def test_outside_its_validity_kljun_04_falls_back_to_kormann_meixner():
    fp = footprint("kljun_04", 0.01, 0.05, -0.1, 3.0, -100.0, 3.0, 0.5, 0.01)
    assert fp.model == "kormann_meixner_01" and not math.isnan(fp.peak)
    strict = footprint("kljun_04", 0.01, 0.05, -0.1, 3.0, -100.0, 3.0, 0.5, 0.01, strict=True)
    assert strict.model == "kljun_04" and math.isnan(strict.peak)
