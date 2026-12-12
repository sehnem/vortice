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
variables.diag = {{ stream = "hf", column = "diag", role = "diagnostic", position = "sonic" }}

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
            "diag": [0, 0],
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
    "long_crop_overlap": """
[crops.maize]
name = "Maize"

[[plantings]]
id = "first"
crop = "maize"
planted = 2023-01-01
heights = [{ at = 2024-01-10, height_m = 0.2 }]

[[plantings]]
id = "second"
crop = "maize"
planted = 2024-02-01
heights = [{ at = 2024-03-01, height_m = 0.2 }]
""",
    "crop_without_height": """
[crops.maize]
name = "Maize"

[[plantings]]
id = "first"
crop = "maize"
planted = 2024-02-01
""",
    "canopy_near_sensor": """
[crops.maize]
name = "Maize"

[[plantings]]
id = "first"
crop = "maize"
planted = 2024-02-01
heights = [{ at = 2024-03-01, height_m = 2.5 }]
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
    "diagnostic_rejects_most": """
[[log]]
at = 2024-03-15T00:00:00
equipment.g1 = { model = "li7200" }
variables.diag = { stream = "hf", column = "diag", role = "diagnostic", position = "irga" }
""",
    "diagnostic_unmapped": """
[[log]]
at = 2024-02-01T00:00:00
remove = ["variables.diag"]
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


def test_a_diagnostic_word_that_passes_records_is_not_reported(tmp_path: Path):
    # A sonic or an IRGASON writes 0 when all is well.
    extra = """
[[log]]
at = 2024-03-15T00:00:00
variables.diag = { stream = "hf", column = "diag", role = "diagnostic", position = "sonic" }
"""
    assert "diagnostic_rejects_most" not in _rules(_cfg(tmp_path, extra))


def _counting_diagnostic(tmp_path: Path, model: str):
    """A station whose sonic's diagnostic column counts records (values 1..10)."""
    _cfg(tmp_path)
    pl.DataFrame(
        {
            "TIMESTAMP": [datetime(2024, 1, 1, 0, 0, 0, 100000 * i) for i in range(1, 10)]
            + [datetime(2024, 3, 15)],
            "u": [1.0] * 10,
            "co2": [15.0] * 10,
            "diag": list(range(1, 11)),
        }
    ).write_parquet(tmp_path / "hf.parquet")
    path = tmp_path / "station.toml"
    path.write_text(path.read_text().replace('model = "csat3"', f'model = "{model}"'))
    return [f for f in check(load(path)) if f.rule == "diagnostic_rejects_most"]


def test_a_csat3_record_counter_in_the_low_bits_is_not_a_fault(tmp_path: Path):
    # Only bits 12-15 of a CSAT3 word are flags.
    assert _counting_diagnostic(tmp_path, "csat3") == []


def test_a_counter_read_as_another_sonics_status_word_is_reported(tmp_path: Path):
    found = _counting_diagnostic(tmp_path, "hs_50")
    assert [f.severity for f in found] == ["warning"]
    assert "'diag'" in found[0].message and "status word" in found[0].message


def test_season_without_point(tmp_path: Path):
    (tmp_path / "canopy.csv").write_text("at,value\n2024-01-10T00:00:00,0.2\n")
    extra = """
[[log]]
at = 2024-02-01T00:00:00
event = "cutting"
"""
    series = 'series = [{ id = "canopy", quantity = "canopy_height", file = "canopy.csv" }]'
    assert "season_without_point" in _rules(_cfg(tmp_path, extra, series))
    # A processing default for the series settles it.
    proc = '[processing.series.canopy]\nmethod = "linear"\ndefault = 0.1\n'
    assert "season_without_point" not in _rules(_cfg(tmp_path, extra, series, proc))


def test_unknown_crop(tmp_path: Path):
    extra = """
[crops.sorghum]
name = "Sorghum"

[[plantings]]
id = "first"
crop = "sorghum"
planted = 2024-02-01
heights = [{ at = 2024-03-01, height_m = 0.2 }]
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
