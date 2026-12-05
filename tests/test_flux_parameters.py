# SPDX-License-Identifier: AGPL-3.0-or-later
"""Period flux parameters: the prototype's known answers (plan 18, TST-5).

An RH above its plausible maximum (130 %) is missing, and so is everything computed
from it: the heat capacity of the moist air is not taken from a meaningless RH."""

from __future__ import annotations

import math

import pytest

from vortice.physics.thermo import flux_parameters


def _params(chi_h2o: float, measured: bool = True):
    return flux_parameters(289.0, 100000.0, 0.024, chi_h2o, 290.0, measured)


@pytest.mark.parametrize("measured", [True, False])
def test_an_implausible_rh_leaves_the_heat_capacity_missing(measured: bool):
    """35 mmol mol-1 at ~16 °C is an RH of about 190 %."""
    p = _params(35.0, measured)
    assert math.isnan(p.rh) and math.isnan(p.ambient.RhoCp)
    assert p.rho.w > 0.0


@pytest.mark.parametrize("measured", [True, False])
def test_a_plausible_rh_gives_the_heat_capacity(measured: bool):
    p = _params(10.0, measured)
    assert 0.0 < p.rh < 100.0
    assert math.isfinite(p.ambient.RhoCp) and p.ambient.RhoCp > 1000.0
