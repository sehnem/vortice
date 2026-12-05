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
    assert "li7500" in s["x-catalogs"]["instrument_models"]
    assert "harvest" in s["x-catalogs"]["events"]


def test_processing_schema_and_cli(capsys):
    assert main(["schema", "processing"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["title"] == "Processing"
    assert out["$schema"].endswith("2020-12/schema")
