# SPDX-License-Identifier: AGPL-3.0-or-later
"""Logbook flags (plan 11, QC-9): an interval over three periods gives exactly those
three periods its reason."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pytest

from vortice.engine.executor import run_parallel

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
KEYS = [datetime(2025, 1, 15, h, m) for h in range(5, 9) for m in (0, 30)]
COVERED = {datetime(2025, 1, 15, 6, 0), datetime(2025, 1, 15, 6, 30), datetime(2025, 1, 15, 7)}

pytestmark = pytest.mark.skipif(
    not SRC.exists(), reason="CS_120 scenario not translated on this machine"
)


def _config(tmp: Path, severity: str, invalid: str = "remove", suspect: str = "flag") -> Path:
    d = tmp / "cfg"
    shutil.copytree(SRC, d)
    station = d / "station.toml"
    # Partly covering 06:00-06:30 and 07:00-07:30 counts as covering them.
    station.write_text(
        station.read_text()
        + f"""
[[log]]
from = 2025-01-15T06:10:00
to = 2025-01-15T07:10:00
note = "spider web on the CO2/H2O analyzer"
flag = {{ positions = ["irga"], severity = "{severity}", reason = "spider_web" }}
"""
    )
    proc = d / "processing.toml"
    proc.write_text(
        proc.read_text() + f'\n[processing.logbook]\ninvalid = "{invalid}"\nsuspect = "{suspect}"\n'
    )
    return proc


def _by_start(rows: list[dict]) -> dict[datetime, dict]:
    return {r["period_start"]: r for r in rows}


def test_invalid_interval_removes_exactly_the_covered_periods(tmp_path: Path):
    res = run_parallel(_config(tmp_path, "invalid"), KEYS, workers=1, block_size=8)
    periods = _by_start(res.periods)
    hit = {k for k, r in periods.items() if "logbook_invalid:spider_web" in (r["removed"] or "")}
    assert hit == COVERED
    for k in COVERED:
        assert periods[k]["logbook"] == "invalid:spider_web:remove"
    fluxes = _by_start(res.fluxes)
    for k, row in fluxes.items():
        missing = row["co2_flux"] is None or row["co2_flux"] != row["co2_flux"]
        assert missing == (k in COVERED)


def test_flag_mode_keeps_fluxes_and_raises_their_flag(tmp_path: Path):
    plain = _by_start(
        run_parallel(_config(tmp_path, "invalid", "ignore"), KEYS, workers=1, block_size=8).fluxes
    )
    flagged = run_parallel(
        _config(tmp_path / "b", "invalid", "flag"), KEYS, workers=1, block_size=8
    )
    rows = _by_start(flagged.fluxes)
    for k, row in rows.items():
        assert row["co2_flux"] == plain[k]["co2_flux"]  # kept
        expected = 2 if k in COVERED else plain[k]["qc_co2_flux"]
        assert row["qc_co2_flux"] == expected


def test_suspect_adds_the_reason_and_at_least_flag_one(tmp_path: Path):
    res = run_parallel(_config(tmp_path, "suspect"), KEYS, workers=1, block_size=8)
    periods = _by_start(res.periods)
    assert {k for k, r in periods.items() if r["logbook"]} == COVERED
    rows = _by_start(res.fluxes)
    for k in COVERED:
        assert rows[k]["qc_co2_flux"] >= 1
