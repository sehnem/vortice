# SPDX-License-Identifier: AGPL-3.0-or-later
"""What would otherwise fail silently is an error when the station loads (plan 03,
CFG-8; U11-U13)."""

from __future__ import annotations

from pathlib import Path

import pytest

from vortice.config.loader import ConfigError, load_station

HEAD = """schema_version = 1
kind = "station"
equipment = [{ id = "g1", kind = "gas_analyzer", model = "li7500" }]

[site]
name = "T"
latitude_deg = 0.0
longitude_deg = 0.0
altitude_m = 0.0

[[streams]]
id = "hf"
format = "parquet"
files = ["hf.parquet"]
sampling = "10 Hz"

[[log]]
at = 2024-01-01T00:00:00
positions.irga = { unit = "g1", system = "ec" }

[log.variables.v]
stream = "hf"
column = "c"
position = "irga"
"""


def _load(tmp: Path, body: str):
    p = tmp / "station.toml"
    p.write_text(HEAD + body)
    return load_station(p)


def test_gas_without_quantity(tmp_path: Path):
    with pytest.raises(ConfigError, match=r"variables\.v: a gas needs `quantity`"):
        _load(tmp_path, 'role = "gas"\nspecies = "co2"\n')


def test_air_temperature_without_units(tmp_path: Path):
    with pytest.raises(ConfigError, match="air_temperature needs `units`"):
        _load(tmp_path, 'role = "air_temperature"\n')


@pytest.mark.parametrize("role", ["air_temperature", "air_pressure"])
def test_unrecognized_units(tmp_path: Path, role: str):
    with pytest.raises(ConfigError, match="unrecognized"):
        _load(tmp_path, f'role = "{role}"\nunits = "furlongs"\n')


def test_generic_model_without_a_time_constant(tmp_path: Path):
    body = 'role = "gas"\nspecies = "co2"\nquantity = "molar_density"\n'
    p = tmp_path / "station.toml"
    p.write_text(HEAD.replace('model = "li7500"', 'model = "generic_open_path"') + body)
    with pytest.raises(ConfigError, match="lacks"):
        load_station(p)


def test_a_complete_station_loads(tmp_path: Path):
    _load(tmp_path, 'role = "air_pressure"\nunits = "kPa"\n')
