# SPDX-License-Identifier: AGPL-3.0-or-later
"""A system without an H2O analyzer (plan 15, S14)."""

from __future__ import annotations

import shutil
import tomllib
from datetime import datetime
from pathlib import Path

import pytest
import tomli_w

from vortice.engine.executor import run_parallel

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START, END = datetime(2025, 1, 15, 11, 0), datetime(2025, 1, 15, 12, 0)

pytestmark = pytest.mark.skipif(
    not SRC.exists(), reason="CS_120 scenario not translated on this machine"
)


def _config(tmp: Path, water: str | None) -> Path:
    d = tmp / f"cfg_{water}"
    shutil.copytree(SRC, d)
    st = tomllib.loads((d / "station.toml").read_text())
    del st["log"][0]["variables"]["h2o"]
    (d / "station.toml").write_text(tomli_w.dumps(st))
    proc = d / "processing.toml"
    if water is not None:
        proc.write_text(proc.read_text() + f'\n[systems.ec]\nwater = "{water}"\n')
    return proc


def test_without_a_choice_each_period_says_what_to_set(tmp_path: Path):
    w = run_parallel(_config(tmp_path, None), None, 1, 4, start=START, end=END)
    assert {p["status"] for p in w.periods} == {"error"}
    assert 'water = "biomet"' in w.periods[0]["reason"]


def test_biomet_water_reduces_the_gas_quality(tmp_path: Path):
    w = run_parallel(_config(tmp_path, "biomet"), None, 1, 4, start=START, end=END)
    assert {p["status"] for p in w.periods} == {"ok"}
    assert {p["water_source"] for p in w.periods} == {"biomet"}
    for r in w.fluxes:
        assert r["le"] is None or r["le"] != r["le"]  # no H2O, no LE
        assert r["qc_co2_flux"] is None or r["qc_co2_flux"] >= 1
