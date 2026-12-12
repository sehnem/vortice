# SPDX-License-Identifier: AGPL-3.0-or-later
"""Instrument model tables and `[[instrument_models]]` (plan 04, STN-13)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from vortice.config.loader import ConfigError, load_station
from vortice.instruments import MODELS, model_info

LOCK = Path(__file__).parent / "data" / "instrument_models.lock.json"

HEAD = """schema_version = 1
kind = "station"

[site]
name = "T"
latitude_deg = 0.0
longitude_deg = 0.0
altitude_m = 0.0
"""


def _station(tmp: Path, body: str) -> Path:
    p = tmp / "station.toml"
    p.write_text(HEAD + body)
    return p


def test_built_in_values_are_locked():
    """A change to the model table is deliberate: update the lock with it."""
    locked = json.loads(LOCK.read_text())
    now = json.loads(json.dumps({k: asdict(v) for k, v in sorted(MODELS.items())}))
    assert now == locked


def test_a_user_model_from_a_base(tmp_path: Path):
    load_station(
        _station(
            tmp_path,
            """
[[equipment]]
id = "a1"
kind = "gas_analyzer"
model = "my_li840"

[[instrument_models]]
id = "my_li840"
base = "li840"
path_length_vertical_m = 0.14
path_length_horizontal_m = 0.0064
time_constant_s = 0.1
note = "LI-840A manual, table 2"
""",
        )
    )
    info = model_info("my_li840")
    assert info.kind == "gas_analyzer" and info.path_type == "closed"
    assert (info.path_length_vertical_m, info.time_constant_s) == (0.14, 0.1)


def test_a_generic_model_must_be_completed(tmp_path: Path):
    body = """
[[equipment]]
id = "a1"
kind = "gas_analyzer"
model = "generic_open_path"
"""
    with pytest.raises(ConfigError, match="base = 'generic_open_path'"):
        load_station(_station(tmp_path, body))


def test_an_incomplete_user_model_is_refused(tmp_path: Path):
    body = """
[[instrument_models]]
id = "half"
kind = "gas_analyzer"
path_type = "open"
path_length_vertical_m = 0.1
"""
    with pytest.raises(ConfigError, match="lacks path_length_horizontal_m, time_constant_s"):
        load_station(_station(tmp_path, body))


def test_an_integrated_sonics_gas_head_must_be_complete(tmp_path: Path):
    """The IRGASON's analyzer head ships without optics: a station using it declares
    them, and is refused (at load, not at the first run) until it does."""
    body = """
[[equipment]]
id = "ec"
kind = "sonic"
model = "irgason"
"""
    with pytest.raises(
        ConfigError, match=r"gas analyzer head .irgason_ga.*lacks path_length_vertical_m"
    ):
        load_station(_station(tmp_path, body))
    complete = """
[[instrument_models]]
id = "irgason_head"
base = "irgason_ga"
path_length_vertical_m = 0.1537
path_length_horizontal_m = 0.0095
time_constant_s = 0.1

[[instrument_models]]
id = "irgason_declared"
base = "irgason"
gas_head = "irgason_head"

[[equipment]]
id = "ec"
kind = "sonic"
model = "irgason_declared"
"""
    load_station(_station(tmp_path, complete))


def test_a_built_in_id_cannot_be_redeclared(tmp_path: Path):
    body = """
[[instrument_models]]
id = "li7500"
base = "li7500"
time_constant_s = 0.2
"""
    with pytest.raises(ConfigError, match="is built in"):
        load_station(_station(tmp_path, body))


def test_an_unknown_model_is_an_error():
    """The prototype left an unknown model with zero path lengths and time constant;
    here it is never processed silently."""
    with pytest.raises(KeyError, match="unknown_xx"):
        model_info("unknown_xx")


# The prototype's structural checks (plan 18, TST-8); the parameter values are the
# lock file's.


def _of(kind: str) -> dict:
    return {k: m for k, m in MODELS.items() if m.kind == kind}


def test_only_the_csat3_family_compensates_the_cross_wind_on_board():
    on_board = {k for k, m in _of("sonic").items() if m.cross_wind_on_board}
    assert on_board == {"csat3", "csat3b", "irgason"}  # the IRGASON's sonic is a CSAT3


def test_the_generic_sonic_has_no_physical_parameters():
    m = model_info("generic_sonic")
    assert m.firm == "other_sonic" and m.path_length_vertical_m == 0.0
    assert m.output_rate_hz is None


def test_open_and_closed_path_analyzers():
    analyzers = _of("gas_analyzer")
    assert {k for k, m in analyzers.items() if m.path_type == "open"} == {
        "irgason_ga",
        "li7500",
        "li7500a",
        "li7500rs",
        "li7500ds",
        "li7700",
        "generic_open_path",
        "open_path_krypton",
        "open_path_lyman",
    }
    assert all(m.path_type in ("open", "closed") for m in analyzers.values())


def test_only_krypton_and_lyman_hygrometers_take_the_oxygen_correction():
    kl = {k for k, m in MODELS.items() if m.krypton_lyman}
    assert kl == {
        "open_path_krypton",
        "closed_path_krypton",
        "open_path_lyman",
        "closed_path_lyman",
    }


def test_the_wm_time_constant_is_not_one_over_its_output_rate():
    m = model_info("wm")
    assert m.output_rate_hz is not None and m.tau != pytest.approx(1.0 / m.output_rate_hz)


def _corrections(model: str, cross_wind: str = "auto", aoa: str = "auto"):
    from types import SimpleNamespace as NS

    from vortice.engine.settings import _sonic_corrections

    cfg = NS(processing=NS(processing=NS(sonic=NS(cross_wind=cross_wind, angle_of_attack=aoa))))
    return _sonic_corrections(cfg, NS(model=model, sonic=None))  # type: ignore[arg-type]


def test_a_user_sonic_sets_its_frame_cross_wind_and_angle_of_attack(tmp_path: Path):
    load_station(
        _station(
            tmp_path,
            """
[[equipment]]
id = "s1"
kind = "sonic"
model = "my_sonic"

[[instrument_models]]
id = "my_sonic"
base = "r3_50"
frame = "gill_r2"
cross_wind_default = true
angle_of_attack = "nakai_12"
""",
        )
    )
    info = model_info("my_sonic")
    assert (info.frame, info.cross_wind_default, info.angle_of_attack) == (
        "gill_r2",
        True,
        "nakai_12",
    )
    sc = _corrections("my_sonic")
    assert sc.frame == "gill_r2" and sc.angle_of_attack == "nakai_12"
    assert sc.cross_wind is not None and sc.w_boost == "remove"
    with pytest.raises(ValueError, match="does not apply"):
        _corrections("my_sonic", aoa="nakai_06")


@pytest.mark.parametrize(
    ("model", "mode", "corrected"),
    [
        ("r2", "auto", True),  # the model's default
        ("r2", "off", False),
        ("wm", "auto", False),
        ("wm", "on", True),
        ("csat3", "on", False),  # compensated on board: never twice
        ("csat3", "auto", False),
    ],
)
def test_cross_wind_on_off_and_auto(model: str, mode: str, corrected: bool):
    assert (_corrections(model, mode, "none").cross_wind is not None) is corrected
