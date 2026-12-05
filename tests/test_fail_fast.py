# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stopping at the first period error, and the probed run (plan 14)."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pytest

import vortice
from vortice.cli import main

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
W = vortice.Periods(start=datetime(2025, 1, 15, 10, 0), end=datetime(2025, 1, 15, 12, 0))

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def _failing(tmp: Path) -> Path:
    d = tmp / "cfg"
    shutil.copytree(SRC, d)
    proc = d / "processing.toml"
    # A logistic canopy series needs four points; the CS_120 one has one, so every
    # period errors.
    proc.write_text(proc.read_text().replace('method = "step"', 'method = "logistic"'))
    return proc


def test_errors_are_statuses_by_default_and_stop_with_fail_fast(tmp_path: Path):
    cfg = vortice.load(_failing(tmp_path))
    r = vortice.run(cfg, periods=W, block=2)
    assert r.summary.errors == r.summary.periods == 5
    with pytest.raises(vortice.PeriodError, match="2025-01-15 10:00"):
        vortice.run(cfg, periods=W, block=2, fail_fast=True, output=tmp_path / "out")
    assert (
        main(
            [
                "run",
                str(tmp_path / "cfg" / "processing.toml"),
                "--fail-fast",
                "-o",
                str(tmp_path / "o2"),
                "--start",
                "2025-01-15T10:00",
                "--end",
                "2025-01-15T12:00",
            ]
        )
        == 2
    )


def test_probe(tmp_path: Path):
    store = tmp_path / "store"
    args = [
        "run",
        str(SRC / "processing.toml"),
        "-o",
        str(tmp_path / "out"),
        "--start",
        "2025-01-15T12:00",
        "--end",
        "2025-01-15T12:30",
        "--probe",
        str(store),
    ]
    assert main(args) == 0
    assert (store / "scalars.parquet").exists() and (tmp_path / "out" / "fluxes.parquet").exists()
