# SPDX-License-Identifier: AGPL-3.0-or-later
"""Massman (2000, 2001) spectral correction factors: the prototype's known answers
(plan 18, TST-5). A 3 m sonic over 0.2 m displacement, 3 m s-1 wind, 30 min blocks."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from vortice.physics import spectral as sp

LI7500 = sp.MassmanAnalyzer(0.125, 0.0095, 0.2, True)


def _li7200(flow_lpm: float = 15.0) -> sp.MassmanAnalyzer:
    """An LI-7200 with a 0.71 m, 5.3 mm tube: Re ≈ 4000 at 15 L min-1, ≈ 270 at 1."""
    return sp.MassmanAnalyzer(0.125, 0.0127, 0.2, False, sp.TubeFlow(0.71, 0.0053, flow_lpm / 6e4))


def _factors(analyzer=LI7500, zl: float = -0.5, detrend: str = "block_average"):
    return sp.massman_factors(
        3.0, zl, 2.8, 1800.0, detrend, 0.0, 0.1, 0.058, {"co2": analyzer}, 293.15
    )


@pytest.mark.parametrize(
    ("re", "species", "want"),
    [(2300.0, "co2", 24.39), (5000.0, "h2o", 2.47), (20000.0, "ch4", 0.65)],
)
def test_lambda_at_the_table_nodes(re: float, species: str, want: float):
    assert sp.massman_tube_lambda(re, species) == want


def test_lambda_between_nodes_is_linear():
    assert sp.massman_tube_lambda(5500.0, "co2") == pytest.approx((2.97 + 2.37) / 2, rel=1e-12)


def test_laminar_flow_has_no_lambda():
    assert math.isnan(sp.massman_tube_lambda(2299.9, "co2"))


@pytest.mark.parametrize("re", [100000.0, 250000.0])
def test_beyond_the_table_lambda_is_the_last_node(re: float):
    assert sp.massman_tube_lambda(re, "co2") == 0.22


@pytest.mark.parametrize("zl", [-0.5, 0.0, 0.3])
def test_every_factor_is_above_one(zl: float):
    out = _factors(zl=zl)
    assert set(out) == {"u", "ts", "co2"}
    assert all(f > 1.0 for f in out.values())


def _attenuation(te: float, ws: float = 3.0, z: float = 2.8) -> float:
    fx, alpha = 0.085 * ws / z, 0.925
    a = (2 * math.pi * fx * 1e10) ** alpha
    b = (2 * math.pi * fx * 1800 / 2.8) ** alpha
    p = (2 * math.pi * fx * te) ** alpha
    att = (a * b / ((a + 1) * (b + 1))) * (a * b / ((a + p) * (b + p))) * (1 / (p + 1))
    return att * (1 + (p + 1) / (a + b))


def test_the_open_path_factor_is_its_closed_form():
    """One unstable case worked through Massman (2000, 2001) by hand."""
    ws = 3.0
    te = math.sqrt(
        (0.1 / (8.4 * ws)) ** 2
        + (0.2 / (1.1 * ws)) ** 2
        + (0.125 / (4.0 * ws)) ** 2
        + ((0.2 + 0.4 * 0.0095 / 0.125) * (0.125 / ws)) ** 2
        + 1e-10**2
        + 0.016**2
    )
    assert _factors()["co2"] == pytest.approx(1.0 / _attenuation(te), rel=1e-12)


def test_the_anemometric_factors_are_massmans():
    te = math.sqrt((0.058 / (2.8 * 3.0)) ** 2 + (0.1 / (5.7 * 3.0)) ** 2)
    out = _factors()
    assert out["u"] == pytest.approx(1.0 / _attenuation(te), rel=1e-12)
    assert out["ts"] == out["u"]


def test_a_turbulent_tube_adds_attenuation():
    closed, opened = _factors(_li7200()), _factors(replace(_li7200(), tube=None))
    assert closed["co2"] > opened["co2"] and closed["u"] == opened["u"]


def test_a_laminar_tube_adds_none():
    assert _factors(_li7200(1.0))["co2"] == _factors(replace(_li7200(1.0), tube=None))["co2"]


def test_a_tube_beyond_the_table_still_has_a_factor():
    """400 L min-1 through 5.3 mm: Re ≈ 1e5, past the table's last node."""
    assert _factors(_li7200(400.0))["co2"] > 1.0


def test_linear_detrending_lowers_the_cut_off():
    """Linear detrending removes more low-frequency covariance: a larger correction."""
    assert _factors(detrend="linear")["co2"] > _factors()["co2"]
