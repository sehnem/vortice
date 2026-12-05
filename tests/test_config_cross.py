# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every id a processing config names exists in its station (plan 03, CFG-3); the
error names both files."""

from __future__ import annotations

from pathlib import Path

import pytest

from vortice.config.loader import ConfigError, load

STATION = """schema_version = 1
kind = "station"
equipment = [
    { id = "s1", kind = "sonic", model = "csat3" },
    { id = "g1", kind = "gas_analyzer", model = "li7500" },
]
series = [{ id = "canopy", quantity = "canopy_height", file = "canopy.csv" }]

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
positions.sonic = { unit = "s1", system = "ec" }
positions.irga = { unit = "g1", system = "ec" }
variables.u = { stream = "hf", column = "u", role = "wind_u", position = "sonic" }

[log.variables.co2]
stream = "hf"
column = "co2"
role = "gas"
species = "co2"
quantity = "molar_density"
position = "irga"
"""

CASES = {
    "systems.ec2": '[systems.ec2]\nwater = "biomet"\n',
    "systems.ec.primary.co2": '[systems.ec.primary]\nco2 = "co2_x"\n',
    "is not a h2o gas": '[systems.ec.primary]\nh2o = "co2"\n',
    "systems.ec.water": '[systems.ec]\nwater = "h2o_x"\n',
    "biomet.sources.ta": '[biomet.sources]\nta = ["t_missing"]\n',
    "processing.series.lai": '[processing.series.lai]\nmethod = "linear"\n',
    "reference_variable": '[processing.timelag]\nreference_variable = "nope"\n',
    "filters.records[0]": '[[filters.records]]\nvariable = "nope"\nthreshold = 1.0\n',
}


def _write(tmp: Path, body: str) -> Path:
    (tmp / "station.toml").write_text(STATION)
    p = tmp / "processing.toml"
    p.write_text('schema_version = 1\nkind = "processing"\nstation = "station.toml"\n' + body)
    return p


@pytest.mark.parametrize("key", sorted(CASES))
def test_each_unknown_id_is_an_error_naming_both_files(tmp_path: Path, key: str):
    with pytest.raises(ConfigError) as e:
        load(_write(tmp_path, CASES[key]))
    assert key in str(e.value)
    assert "processing.toml" in str(e.value) and "station.toml" in str(e.value)


def test_matching_ids_load(tmp_path: Path):
    load(_write(tmp_path, '[systems.ec.primary]\nco2 = "co2"\n[processing.series.canopy]\n'))
