# SPDX-License-Identifier: AGPL-3.0-or-later
"""Logger clock correction (plan 04, STN-8; plan 05, IO-8)."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from vortice.engine.executor import run_parallel
from vortice.io.clock import Clock

D = datetime(2024, 1, 1)


def day(n: float) -> datetime:
    return D + timedelta(days=n)


CLOCK = Clock((day(0), day(10), day(20)), (2.0, 12.0, 4.0), (False, True, False))


def test_offsets_by_hand():
    assert CLOCK.offset_s(day(-5)) == 2.0  # before the first: the first holds
    assert CLOCK.offset_s(day(5)) == pytest.approx(7.0)  # drift 2 → 12
    assert CLOCK.offset_s(day(15)) == pytest.approx(2.0)  # synced at day 10: 0 → 4
    assert CLOCK.offset_s(day(30)) == 4.0  # after the last: the last holds


def test_correct_moves_logger_time_to_true_time():
    true = [day(5), day(15), day(30)]
    logger = [t + timedelta(seconds=CLOCK.offset_s(t)) for t in true]
    got = CLOCK.correct(pl.Series("ts", logger, dtype=pl.Datetime("us"))).to_list()
    assert got == true


SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"


@pytest.mark.skipif(not SRC.exists(), reason="CS_120 scenario not translated on this machine")
def test_a_constant_offset_of_one_period_moves_every_record_one_period(tmp_path: Path):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    station = d / "station.toml"
    # The logger ran 30 min fast all day: its records belong one period earlier.
    station.write_text(
        station.read_text()
        + """
[[log]]
at = 2025-01-14T00:00:00
clock.hf = { offset_s = 1800.0 }

[[log]]
at = 2025-01-16T00:00:00
clock.hf = { offset_s = 1800.0 }
"""
    )
    keys = [datetime(2025, 1, 15, h, m) for h in range(10, 13) for m in (0, 30)]
    plain = run_parallel(SRC / "processing.toml", keys, workers=1, block_size=8)
    moved = run_parallel(d / "processing.toml", keys, workers=1, block_size=8)
    a = {r["period_start"]: r for r in plain.fluxes}
    b = {r["period_start"]: r for r in moved.fluxes}
    for k in keys[:-1]:
        later = k + timedelta(minutes=30)
        for col in ("co2_flux", "h", "tau", "ustar"):
            assert b[k][col] == a[later][col], (k, col)
    offsets = {r["period_start"]: r["clock_offsets"] for r in moved.periods}
    assert all(v == "hf:+1800.000" for v in offsets.values())


def test_observations_are_ignored_when_not_applied(tmp_path: Path):
    from vortice.config.loader import load
    from vortice.io.clock import clock_for

    d = tmp_path / "cfg"
    shutil.copytree(Path(__file__).parent / "data/ci_cs120", d)
    station = d / "station.toml"
    station.write_text(
        station.read_text() + "\n[[log]]\nat = 2025-01-14T00:00:00\nclock.hf = { offset_s = 3.0 }\n"
    )
    proc = d / "processing.toml"
    clock = clock_for(load(proc), "hf")
    assert clock is not None and clock.offset_s(day(0)) == 3.0
    proc.write_text(proc.read_text() + "\n[processing.clock]\napply = false\n")
    assert clock_for(load(proc), "hf") is None
