# SPDX-License-Identifier: AGPL-3.0-or-later
"""Concentration profiles and profile storage (plan 04, STN-12; plan 11, QC-5b)."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from vortice.config.loader import load
from vortice.config.station import Profile, ProfileLevel
from vortice.engine.run import run
from vortice.physics.profile import integral
from vortice.stages.profile import ProfileGas, period_means


def test_integral_by_hand():
    # 0-1 m: the lowest change holds (1); trapezoids 1-2 (1.5) and 2-4 (5); 4-5 m:
    # the highest holds (3).
    assert integral([2.0, 1.0, 4.0], [2.0, 1.0, 3.0], 5.0) == pytest.approx(10.5)
    # The top inside the profile: the change at 3 m is interpolated (2.5).
    assert integral([1.0, 2.0, 4.0], [1.0, 2.0, 3.0], 3.0) == pytest.approx(4.75)
    assert integral([1.0, 2.0], [1.0, float("nan")], 3.0) != integral([1.0], [1.0], 3.0)


def test_flush_and_levels():
    k = datetime(2025, 1, 1, 0, 0)
    ts = [k + timedelta(seconds=s) for s in range(1, 41)]
    valve = [1] * 20 + [2] * 20
    co2 = [10.0 if v == 1 else 20.0 for v in valve]
    co2[0] = co2[20] = 999.0  # inside the flush time after a switch
    df = pl.DataFrame({"TIMESTAMP": ts, "valve": valve, "co2": co2, "_k": [k] * 40})
    prof = Profile(
        position="p",
        valve_variable="valve",
        levels=[ProfileLevel(valve=1, height_m=1.0), ProfileLevel(valve=2, height_m=2.0)],
        flush_s=3.0,
    )
    gas = ProfileGas("c", "co2", "co2", "mole_fraction", None, None)
    m = period_means("p1", prof, [gas], df, "TIMESTAMP", "valve", k)
    # The first record counts as a switch: 3 s flushed at each valve.
    assert m.levels["co2"] == [(1.0, 10.0), (2.0, 20.0)]
    assert m.flushed == 6
    assert m.used == {1: 17, 2: 17}


SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
R = 2.0  # µmol mol-1 per period at every level
HEIGHTS = (0.5, 1.5, 2.5)


def _station(tmp: Path, method: str) -> Path:
    d = tmp / "cfg"
    shutil.copytree(SRC, d)
    t0 = datetime(2025, 1, 15, 5, 0)
    n = 4 * 3600
    t = [t0 + timedelta(seconds=s) for s in range(1, n + 1)]
    level = [((s - 1) // 60) % 3 + 1 for s in range(1, n + 1)]
    co2 = [400.0 + 5.0 * lv + R * s / 1800.0 for s, lv in zip(range(1, n + 1), level, strict=True)]
    pl.DataFrame({"TIMESTAMP": t, "valve": level, "co2": co2}).write_parquet(d / "prof.parquet")
    levels = ", ".join(f"{{ valve = {i + 1}, height_m = {h} }}" for i, h in enumerate(HEIGHTS))
    st = d / "station.toml"
    st.write_text(
        st.read_text()
        + f"""
[[streams]]
id = "prof"
format = "parquet"
files = ["prof.parquet"]
sampling = "1 Hz"

[streams.timestamp]
column = "TIMESTAMP"
reference = "end"
timezone = "UTC-03:00"

[[log]]
at = 2025-01-01T00:00:00
positions.profile = {{}}
variables.valve = {{ stream = "prof", column = "valve", role = "user" }}

[log.variables.prof_co2]
stream = "prof"
column = "co2"
role = "gas"
species = "co2"
quantity = "mole_fraction"
units = "umol/mol"
position = "profile"

[log.profiles.p1]
position = "profile"
valve_variable = "valve"
flush_s = 10.0
levels = [{levels}]
"""
    )
    proc = d / "processing.toml"
    proc.write_text(proc.read_text() + f'\n[processing.storage]\nmethod = "{method}"\n')
    return proc


def _states(proc: Path) -> dict:
    out = {}
    run(
        load(proc),
        start=datetime(2025, 1, 15, 6, 0),
        end=datetime(2025, 1, 15, 7, 0),
        sink=lambda k, status, reason, state: out.__setitem__(k, state),
    )
    return out


@pytest.mark.skipif(not SRC.exists(), reason="CS_120 scenario not translated on this machine")
def test_a_uniform_ramp_gives_the_hand_integrated_storage(tmp_path: Path):
    states = _states(_station(tmp_path, "auto"))
    assert states
    for state in states.values():
        assert state is not None
        assert state.products["storage_method"] == "profile:p1"
        va = state.products["air"].Va
        # Δc = R at every inlet, held from the top inlet to the sonic at 3 m.
        assert state.products["storage"]["co2"] == pytest.approx(R * 3.0 / va / 1800.0, rel=1e-9)
        # The profile analyzer is not an EC gas.
        assert "prof_co2" not in state.settings.sample_ids


@pytest.mark.skipif(not SRC.exists(), reason="CS_120 scenario not translated on this machine")
def test_single_point_when_asked(tmp_path: Path):
    states = _states(_station(tmp_path, "single_point"))
    for state in states.values():
        assert state.products["storage_method"] == "single_point"
