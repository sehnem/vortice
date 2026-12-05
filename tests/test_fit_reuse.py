# SPDX-License-Identifier: AGPL-3.0-or-later
"""A run's planar fit, written in the fit envelope, gives the same run when loaded
back (plan 03, CFG-9)."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pytest

from vortice.config.loader import load
from vortice.engine.executor import run_parallel

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_planar_fit"
START, END = datetime(2025, 1, 15, 10, 0), datetime(2025, 1, 15, 11, 0)

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def test_reuse(tmp_path: Path):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    proc = d / "processing.toml"
    first = run_parallel(proc, None, 2, 8, start=START, end=END)
    first.out = tmp_path / "out"
    first.config = load(proc)
    first.close({})
    fit = first.out / "planar_fit.toml"
    assert fit.exists()
    proc.write_text(
        proc.read_text().replace(
            "[processing.rotation.planar_fit]",
            f'[processing.rotation.planar_fit]\nfile = "{fit}"',
            1,
        )
    )
    assert "file =" in proc.read_text()
    again = run_parallel(proc, None, 2, 8, start=START, end=END)
    a = sorted(first.fluxes, key=lambda r: r["period_start"])
    b = sorted(again.fluxes, key=lambda r: r["period_start"])
    assert [r["h"] for r in a] == [r["h"] for r in b]
    assert [r["co2_flux"] for r in a] == [r["co2_flux"] for r in b]
