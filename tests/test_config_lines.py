# SPDX-License-Identifier: AGPL-3.0-or-later
"""Configuration errors name the file, the key path and the line (plan 03, CFG-2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from vortice.config.loader import ConfigError, line_of, load_station

TEXT = """schema_version = 1
kind = "station"
equipment = [
    { id = "s1", kind = "sonic", model = "csat3" },
    { id = "g1", kind = "gas_analyser", model = "li7500" },
]

[site]
name = "T"
latitude_deg = 95.0
longitude_deg = 0.0
altitude_m = 0.0

[[log]]
at = 2024-01-01T00:00:00

[[log]]
at = 2024-02-01T00:00:00
positions.irga = { unit = "g1", height_m = "tall" }
"""


def test_line_of():
    assert line_of(TEXT, ["site", "latitude_deg"]) == 10
    assert line_of(TEXT, ["equipment", 1, "kind"]) == 5
    assert line_of(TEXT, ["log", 1, "positions", "irga", "height_m"]) == 19
    assert line_of(TEXT, ["nowhere"]) is None


def test_errors_carry_lines(tmp_path: Path):
    p = tmp_path / "station.toml"
    p.write_text(TEXT)
    with pytest.raises(ConfigError) as e:
        load_station(p)
    msg = str(e.value)
    assert "site.latitude_deg (line 10)" in msg
    assert "equipment.1.kind (line 5)" in msg
    assert "(line 19)" in msg
