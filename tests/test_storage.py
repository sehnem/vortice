# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single-point storage: the prototype's known answers (plan 18, TST-6). The change
of temperature and concentration since the adjacent previous period, over the
measurement height."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from synthetic import period

from vortice.physics.thermo import GasMeans
from vortice.stages.fluxes import storage

T0 = datetime(2020, 6, 1, 12, 0)
T1 = datetime(2020, 6, 1, 12, 30)
T2 = datetime(2020, 6, 1, 13, 0)
VA = 0.02431944956479701


def _state(start: datetime, end: datetime, chi: dict[str, float], ta: float, removed=()):
    cols = {c: np.ones(4) for c in ("u", "v", "w", "ts", "co2", "h2o")}
    st = period(cols)
    air = SimpleNamespace(Ta=ta, Va=VA, RhoCp=1210.0, lambda_=2450000.0)
    products = {
        "air": air,
        "heights": (2.0, 0.0),
        "gas_means": GasMeans(chi={v: c for v, c in chi.items() if v not in removed}),
        "li7700": (1.0, 1.0, 1.0),
        "removed": dict.fromkeys(removed, "diagnostic"),
    }
    station = SimpleNamespace(positions={"irga": SimpleNamespace(height_m=2.0)})
    return st.evolve(
        frame=replace(st.frame, start=start, end=end), station=station, products=products
    )


# The reference's values for one CS_120 period, 2026-03-12 08:00–08:30.
NOW = {"co2": 0.0, "h2o": 23.833696269792185}
BEFORE = {"co2": 0.0, "h2o": 22.677126366164806}


def test_storage_from_the_previous_period():
    out, source = storage(_state(T1, T2, NOW, 293.15), _state(T0, T1, BEFORE, 291.5), 30)
    assert source == "single_point"
    assert out["h2o"] == pytest.approx(0.052841560713498555, rel=1e-9)
    assert out["H"] == pytest.approx(1210.0 * (293.15 - 291.5) * 2.0 / 1800.0, rel=1e-12)


def test_periods_that_are_not_adjacent_have_no_storage():
    out, _ = storage(_state(T1, T2, NOW, 293.15), _state(T0, T0, BEFORE, 291.5), 30)
    assert out == {}


def test_a_missing_concentration_has_no_gas_storage():
    nan = dict.fromkeys(NOW, math.nan)
    out, _ = storage(_state(T1, T2, nan, 293.15), _state(T0, T1, BEFORE, 291.5), 30)
    assert "co2" not in out and "h2o" not in out and "LE" not in out
    assert not math.isnan(out["H"])


def test_an_eliminated_gas_has_no_storage():
    now = _state(T1, T2, NOW, 293.15, removed=("h2o",))
    out, _ = storage(now, _state(T0, T1, BEFORE, 291.5), 30)
    assert "h2o" not in out and "LE" not in out and "ET" not in out
