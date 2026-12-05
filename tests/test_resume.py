# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run manifest and resume (plan 06, ENG-8)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

import vortice
from vortice.engine.executor import run_parallel

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day/processing.toml"
W = vortice.Periods(start=datetime(2025, 1, 15, 10, 0), end=datetime(2025, 1, 15, 12, 30))

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def test_an_interrupted_run_resumes_where_it_stopped(tmp_path: Path):
    cfg = vortice.load(SRC)
    out = tmp_path / "out"
    token = vortice.CancelToken()

    def stop(e):
        if isinstance(e, vortice.BlockFinished):
            token.cancel()

    # A crash after the first block: its parts and manifest stay, no output yet.
    run_parallel(
        SRC,
        None,
        1,
        2,
        start=W.start,
        end=W.end,
        on_event=stop,
        cancel=token,
        spill_dir=out / ".parts",
    )
    assert (out / ".parts" / "manifest.json").exists()
    seen = []
    result = vortice.run(cfg, periods=W, output=out, block=2, resume=True, on_event=seen.append)
    assert sum(isinstance(e, vortice.PeriodFinished) for e in seen) == 4  # 6 - 2 done
    assert result.summary.periods == 6
    fresh = tmp_path / "fresh"
    vortice.run(cfg, periods=W, output=fresh, block=2)
    for t in ("fluxes", "periods"):
        a = pl.read_parquet(out / f"{t}.parquet")
        b = pl.read_parquet(fresh / f"{t}.parquet")
        assert a.equals(b), t


def test_a_changed_config_starts_over(tmp_path: Path):
    import shutil

    d = tmp_path / "cfg"
    shutil.copytree(SRC.parent, d)
    proc = d / "processing.toml"
    out = tmp_path / "out"
    token = vortice.CancelToken()
    run_parallel(
        proc,
        None,
        1,
        2,
        start=W.start,
        end=W.end,
        cancel=token,
        spill_dir=out / ".parts",
        on_event=lambda e: isinstance(e, vortice.BlockFinished) and token.cancel(),
    )
    proc.write_text(proc.read_text() + "\n# edited\n")
    seen = []
    vortice.run(
        vortice.load(proc), periods=W, output=out, block=2, resume=True, on_event=seen.append
    )
    assert sum(isinstance(e, vortice.PeriodFinished) for e in seen) == 6
