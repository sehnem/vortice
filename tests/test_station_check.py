# SPDX-License-Identifier: AGPL-3.0-or-later
"""`vortice station check`, `history` and `show` (plan 04, STN-14): every rule has a
fixture that fails it, and the clean station passes all of them."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from vortice.cli import main
from vortice.config.loader import load
from vortice.station.check import check
from vortice.station.history import changes, history, show
from vortice.station.state import replay

BASE = """schema_version = 1
kind = "station"
equipment = [
    {{ id = "s1", kind = "sonic", model = "csat3" }},
    {{ id = "g1", kind = "gas_analyzer", model = "li7500" }},
    {{ id = "g2", kind = "gas_analyzer", model = "li7500" }},
]
{series}
[site]
name = "T"
latitude_deg = -30.0
longitude_deg = -53.0
altitude_m = 80.0

[[streams]]
id = "hf"
format = "parquet"
files = ["hf.parquet"]
sampling = "10 Hz"

[[log]]
at = 2024-01-01T00:00:00
event = "installation"
positions.sonic = {{ unit = "s1", system = "ec", height_m = 3.0 }}
positions.irga = {{ unit = "g1", system = "ec", height_m = 3.0 }}
variables.u = {{ stream = "hf", column = "u", role = "wind_u", position = "sonic" }}

[log.variables.co2]
stream = "hf"
column = "co2"
role = "gas"
species = "co2"
quantity = "molar_density"
position = "irga"
{extra}
"""


def _cfg(tmp: Path, extra: str = "", series: str = "", processing: str | None = None):
    pl.DataFrame(
        {
            "TIMESTAMP": [datetime(2024, 1, 1, 0, 0, 0, 100000), datetime(2024, 3, 15)],
            "u": [1.0, 1.0],
            "co2": [15.0, 15.0],
        }
    ).write_parquet(tmp / "hf.parquet")
    (tmp / "station.toml").write_text(BASE.format(extra=extra, series=series))
    if processing is None:
        return load(tmp / "station.toml")
    (tmp / "processing.toml").write_text(
        'schema_version = 1\nkind = "processing"\nstation = "station.toml"\n' + processing
    )
    return load(tmp / "processing.toml")


def _rules(cfg) -> set[str]:
    return {f.rule for f in check(cfg)}


def test_the_clean_station_passes(tmp_path: Path):
    assert check(_cfg(tmp_path)) == []


CASES = {
    "replay": """
[[log]]
at = 2024-02-01T00:00:00
positions.other = { unit = "g1", system = "ec" }
""",
    "variable_without_unit": """
[[log]]
at = 2024-02-01T00:00:00
positions.mast = { system = "ec" }
variables.t2 = { stream = "hf", column = "co2", role = "user", position = "mast" }
""",
    "variable_position": """
[[log]]
at = 2024-02-01T00:00:00
variables.t2 = { stream = "hf", column = "co2", role = "user", position = "nowhere" }
""",
    "ec_role_without_system": """
[[log]]
at = 2024-02-01T00:00:00
positions.spare = { unit = "g2" }

[log.variables.co2b]
stream = "hf"
column = "co2"
role = "gas"
quantity = "molar_density"
position = "spare"
""",
    "calibration_after_data": """
[[log]]
at = 2024-03-01T00:00:00
calibration.g1 = { certificate = "C-1" }
""",
    "open_flag": """
[[log]]
from = 2024-02-01T00:00:00
flag = { positions = ["irga"], reason = "spider_web" }
""",
    "sowing_without_boundary": """
[[log]]
at = 2024-02-01T00:00:00
event = "sowing"
crop = "maize"

[[log]]
at = 2024-03-01T00:00:00
event = "sowing"
crop = "soy"
""",
    "obstacle_redeclared": """
[[log]]
at = 2024-02-01T00:00:00
obstacles.shed = { from_deg = 10.0, to_deg = 20.0 }

[[log]]
at = 2024-03-01T00:00:00
obstacles.shed = { from_deg = 30.0, to_deg = 40.0 }
""",
    "integrated_separation": """
[[instrument_models]]
id = "check_ga"
base = "irgason_ga"
path_length_vertical_m = 0.15
path_length_horizontal_m = 0.01
time_constant_s = 0.1

[[log]]
at = 2024-02-01T00:00:00
positions.irga = { unit = "s1", separation_m = { north = 0.2 } }
equipment.s1 = { model = "irgason" }
""",
    "missing_column": """
[[log]]
at = 2024-02-01T00:00:00

[log.variables.h2o]
stream = "hf"
column = "h2o"
role = "gas"
species = "h2o"
quantity = "molar_density"
position = "irga"
""",
}


@pytest.mark.parametrize("rule", sorted(CASES))
def test_each_rule_has_a_failing_fixture(tmp_path: Path, rule: str):
    assert rule in _rules(_cfg(tmp_path, CASES[rule]))


def test_season_without_point(tmp_path: Path):
    (tmp_path / "canopy.csv").write_text("at,value\n2024-01-10T00:00:00,0.2\n")
    extra = """
[[log]]
at = 2024-02-01T00:00:00
event = "harvest"
"""
    series = 'series = [{ id = "canopy", quantity = "canopy_height", file = "canopy.csv" }]'
    assert "season_without_point" in _rules(_cfg(tmp_path, extra, series))
    # A processing default for the series settles it.
    proc = '[processing.series.canopy]\nmethod = "linear"\ndefault = 0.1\n'
    assert "season_without_point" not in _rules(_cfg(tmp_path, extra, series, proc))


def test_unknown_crop(tmp_path: Path):
    extra = """
[[log]]
at = 2024-02-01T00:00:00
event = "sowing"
crop = "sorghum"
"""
    proc = "[processing.roughness.by_crop.maize]\ndisplacement_ratio = 0.7\n"
    assert "unknown_crop" in _rules(_cfg(tmp_path, extra, processing=proc))


def test_history_shows_what_a_swap_changed(tmp_path: Path):
    cfg = _cfg(
        tmp_path,
        """
[[log]]
at = 2024-02-01T00:00:00
event = "swap"
note = "analyzer back from service"
positions.irga = { unit = "g2" }
""",
    )
    lines = list(history(cfg.station))
    i = lines.index("2024-02-01 00:00")
    assert lines[i + 1].strip() == "swap, analyzer back from service"
    assert any("positions.irga.unit: 'g1' → 'g2'" in x for x in lines[i + 2 :])
    tl = replay(cfg.station)
    assert changes(tl.states[0], tl.states[0]) == []
    assert tl.states[0].digest != tl.states[1].digest
    assert show(cfg.station, datetime(2024, 1, 15))["positions"]["irga"]["unit"] == "g1"
    assert show(cfg.station)["positions"]["irga"]["unit"] == "g2"


def test_cli_exit_codes(tmp_path: Path, capsys):
    _cfg(tmp_path)
    assert main(["station", "check", str(tmp_path / "station.toml")]) == 0
    _cfg(tmp_path, CASES["ec_role_without_system"])
    assert main(["station", "check", str(tmp_path / "station.toml")]) == 1
    assert "ec_role_without_system" in capsys.readouterr().out


def test_an_analyzer_shared_by_two_systems_is_refused(tmp_path: Path):
    extra = """
[[log]]
at = 2024-02-01T00:00:00
positions.sonic2 = { system = "ec2" }
positions.irga2 = { unit = "g1", system = "ec2" }
"""
    (found,) = [f for f in check(_cfg(tmp_path, extra)) if f.rule == "replay"]
    assert "can't serve systems" in found.message
