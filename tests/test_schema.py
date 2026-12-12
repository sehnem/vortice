# SPDX-License-Identifier: AGPL-3.0-or-later
"""JSON Schema export (plan 03, CFG-6)."""

from __future__ import annotations

import json

from vortice.cli import main
from vortice.config.schema import schema


def test_station_schema_has_units_and_catalogs():
    s = schema("station")
    site = s["$defs"]["Site"]["properties"]
    assert site["latitude_deg"]["x-unit"] == "degree"
    assert site["altitude_m"]["x-unit"] == "m"
    assert s["$defs"]["Equipment"]["properties"]["model"]["x-catalog"] == "instrument_models"
    models = s["x-catalogs"]["instrument_models"]
    assert "li7500" in models
    # what a model still lacks is visible to a form: specifications ride along
    assert models["irgason"]["gas_head"] == "irgason_ga"
    assert models["li7200"]["diagnostics"] == "li7200"
    assert models["li7700"]["diagnostics"] == "li7700"
    assert models["irgason_ga"]["path_length_vertical_m"] == 0.0
    assert models["li7500"]["time_constant_s"] > 0.0
    assert "cutting" in s["x-catalogs"]["events"]


def test_processing_schema_and_cli(capsys):
    assert main(["schema", "processing"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["title"] == "Processing"
    assert out["$schema"].endswith("2020-12/schema")


def test_editor_units_are_supported_and_gas_quantities_are_separate():
    from vortice.data.units import Dimension, conversion

    choices = schema("station")["x-catalogs"]
    assert choices["role_dimensions"]["wind_u"] == "velocity"
    assert choices["role_dimensions"]["air_pressure"] == "pressure"
    assert "degC" in choices["units"]["temperature"]
    assert "kPa" in choices["units"]["pressure"]
    for dim, spellings in choices["units"].items():
        for unit in spellings:
            assert conversion(Dimension(dim), unit, "co2").unit == unit
    assert "mmol m-3" in choices["gas_units"]["molar_density"]
    assert "ppm" not in choices["gas_units"]["molar_density"]
    assert "ppm" in choices["gas_units"]["mole_fraction"]
    assert "mmol m-3" not in choices["gas_units"]["mixing_ratio"]
    assert set(choices["species"]) == {"co2", "h2o", "ch4", "n2o"}


def test_passthrough_unit_choices_do_not_imply_scale_conversions():
    from vortice.data.roles import ROLES, Role

    choices = schema("station")["x-catalogs"]["role_units"]
    assert set(choices) == {role.value for role, info in ROLES.items() if info.dimension is None}
    assert choices["relative_humidity"] == ["%"]
    for role in ("global_radiation", "net_radiation", "longwave_in", "soil_heat_flux"):
        assert choices[role] == ["W m-2"]
    assert choices["ppfd"] == ["umol m-2 s-1", "µmol m-2 s-1"]
    assert choices["precipitation"] == ["mm"]
    assert choices["wind_direction"] == ["deg"]
    for role in (Role.SOIL_WATER_CONTENT, Role.SIGNAL_STRENGTH, Role.DIAGNOSTIC, Role.USER):
        assert choices[role] == []
        assert ROLES[role].dimension is None
