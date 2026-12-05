# SPDX-License-Identifier: AGPL-3.0-or-later
"""Surface energy balance (plan 12, OUT-11; Foken 2008)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vortice.data.roles import Role
from vortice.engine.biomet import ROLE_KEY, BiometValues
from vortice.outputs.tables import energy_balance


def _state(rn: float | None, g: float | None):
    values = {k: v for k, v in (("rn", rn), ("g", g)) if v is not None}
    return SimpleNamespace(products={"biomet": BiometValues(values)})


def test_hand_computed():
    row = {"h": 150.0, "le": 250.0, "h_strg": 10.0, "le_strg": None}
    eb = energy_balance(_state(500.0, 40.0), row)
    assert eb["available_energy"] == 450.0  # 500 - 40 - 10 (no LE storage)
    assert eb["h_plus_le"] == 400.0
    assert eb["energy_balance_ratio"] == pytest.approx(400.0 / 450.0)
    assert eb["energy_balance_residual"] == 50.0


def test_without_soil_heat_flux_nothing_is_derived():
    eb = energy_balance(_state(500.0, None), {"h": 1.0, "le": 1.0})
    assert eb["net_radiation"] == 500.0
    assert eb["available_energy"] is None and eb["energy_balance_ratio"] is None


def test_roles_are_biomet_keys():
    assert ROLE_KEY[Role.NET_RADIATION] == "rn" and ROLE_KEY[Role.SOIL_HEAT_FLUX] == "g"
