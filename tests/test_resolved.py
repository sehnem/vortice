# SPDX-License-Identifier: AGPL-3.0-or-later
"""`resolved.toml` (plan 03, CFG-4, CFG-5): written with every run, it loads back as a
processing config giving the same results, and says where each setting came from."""

from __future__ import annotations

import shutil
import tomllib
from datetime import datetime
from pathlib import Path

import pytest

from vortice.config.loader import load
from vortice.engine.executor import run_parallel

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START, END = datetime(2025, 1, 15, 10, 0), datetime(2025, 1, 15, 11, 0)

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def test_round_trip(tmp_path: Path):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    proc = d / "processing.toml"
    first = run_parallel(proc, None, 1, 8, start=START, end=END)
    first.out = tmp_path / "out"
    first.config = load(proc)
    first.close({})
    resolved = first.out / "resolved.toml"
    doc = tomllib.loads(resolved.read_text())
    meta = doc["resolved"]
    assert len(meta["station_sha256"]) == 64
    assert meta["origins"]["processing.averaging"] == "user"
    assert meta["origins"]["processing.max_missing_pct"] == "default"
    (dep,) = meta["deployments"]
    assert dep["system"] == "ec" and dep["sonic_model"] == {"value": "csat3", "origin": "unit"}
    assert dep["instrument_models"]["li7500"]["origin"] == "model_table"
    again = run_parallel(resolved, None, 1, 8, start=START, end=END)
    a = sorted(first.fluxes, key=lambda r: r["period_start"])
    b = sorted(again.fluxes, key=lambda r: r["period_start"])
    assert a == b
