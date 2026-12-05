# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parameters from data (plan 04, STN-11)."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pytest

from vortice.config.loader import load
from vortice.engine.run import run
from vortice.stages.parameters import parameter_path

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START = END = datetime(2025, 1, 15, 12, 0)


def test_parameter_names():
    assert parameter_path("tube_flow_rate_lpm") == ("tube", "flow_rate_lpm")
    assert parameter_path("height_m") == ("height_m",)
    assert parameter_path("separation_m.north") == ("separation_m", "north")
    assert parameter_path("unit.gain") == ("unit", "gain")
    with pytest.raises(ValueError, match="not a numeric"):
        parameter_path("model")


def _with(tmp: Path, sonic_extra: str) -> Path:
    d = tmp
    shutil.copytree(SRC, d)
    st = d / "station.toml"
    text = st.read_text()
    anchor = "[log.positions.sonic]\n"
    st.write_text(text.replace(anchor, anchor + sonic_extra, 1))
    return d / "processing.toml"


def _states(proc: Path) -> dict:
    out = {}

    def sink(k, status, reason, state):
        out[k] = (status, reason, state)

    run(load(proc), start=START, end=END, sink=sink, block=1)
    return out


needs_data = pytest.mark.skipif(
    not SRC.exists(), reason="CS_120 scenario not translated on this machine"
)


@needs_data
def test_a_bound_height_equals_that_height_declared(tmp_path: Path):
    bound = _states(_with(tmp_path / "a", 'from_data = { height_m = "rssi_77" }\n'))
    status, _r, state = bound[START]
    assert status == "ok"
    origin, value = state.products["parameters"]["sonic.height_m"]
    assert origin == "data" and value > 0.0
    proc = _with(tmp_path / "b", "")
    st = proc.parent / "station.toml"
    st.write_text(st.read_text().replace("height_m = 3.0", f"height_m = {value!r}", 1))
    _s, _r, declared = _states(proc)[START]
    assert state.products["heights"] == declared.products["heights"]
    assert state.products["air"].zL == declared.products["air"].zL


@needs_data
def test_without_a_valid_mean_the_station_value_holds(tmp_path: Path):
    bound = _states(_with(tmp_path / "a", 'from_data = { height_m = "not_recorded" }\n'))
    _s, _r, state = bound[START]
    assert state.products["parameters"]["sonic.height_m"][0] == "fallback"
    assert state.products["heights"][0] == 3.0
