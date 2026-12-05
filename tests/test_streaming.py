# SPDX-License-Identifier: AGPL-3.0-or-later
"""The streaming writer (plan 12, OUT-2): the same tables as the in-memory writer, and
memory that stays flat as blocks are added."""

from __future__ import annotations

import gc
import itertools
import shutil
import tomllib
import tracemalloc
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
import tomli_w

import vortice
from vortice.engine.executor import run_parallel
from vortice.outputs.tables import TableWriter

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START, END = datetime(2025, 1, 15, 6, 0), datetime(2025, 1, 15, 14, 0)


@pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")
@pytest.mark.parametrize("scheme", ["mauder_foken_04", "vitale_20"])
def test_streamed_tables_equal_in_memory_ones(tmp_path: Path, scheme: str):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    proc = d / "processing.toml"
    doc = tomllib.loads(proc.read_text())
    doc.setdefault("qc", {})["scheme"] = scheme
    doc.setdefault("output", {})["tables"] = ["statistics", "qc_tests"]
    proc.write_text(tomli_w.dumps(doc))
    cfg = vortice.load(proc)
    vortice.run(cfg, periods=vortice.Periods(START, END), output=tmp_path / "s", block=4)
    w = run_parallel(proc, None, 1, 4, start=START, end=END)
    w.out, w.config = tmp_path / "m", cfg
    w.close({})
    for t in ("fluxes", "periods", "statistics", "qc_tests"):
        a = pl.read_parquet(tmp_path / "s" / f"{t}.parquet")
        b = pl.read_parquet(tmp_path / "m" / f"{t}.parquet")
        assert a.columns == b.columns, t
        assert a.equals(b), t
    assert not (tmp_path / "s" / ".parts").exists()


def _rows(k: int, n: int) -> list[dict]:
    t0 = datetime(2024, 1, 1) + timedelta(minutes=30 * n * k)
    return [
        {
            "period_start": t0 + timedelta(minutes=30 * i),
            "period_end": t0 + timedelta(minutes=30 * (i + 1)),
            "system": "ec",
            **{f"c{j}": float(i * j) for j in range(150)},
        }
        for i in range(n)
    ]


def _held_per_block(blocks: int, tmp: Path) -> list[int]:
    w = TableWriter(tmp)
    w.spill_dir = tmp / ".parts"
    held = []
    tracemalloc.start()
    for k in range(blocks):
        w.fluxes += _rows(k, 48)
        w.periods += [
            {"period_start": r["period_start"], "status": "ok", "system": "ec"}
            for r in w.fluxes[-48:]
        ]
        w.spill()
        gc.collect()
        held.append(tracemalloc.get_traced_memory()[0])
    tracemalloc.stop()
    return held


def test_memory_stays_flat(tmp_path: Path):
    # What stays held after each block is spilled: the part file names, ~1 kB a block,
    # against ~1 MB of rows a block. The median growth per block is the measure: a
    # one-off step, such as an interpreter table (interned strings, Polars' cache)
    # doubling once, lands in a single block and cannot move it.
    _held_per_block(40, tmp_path / "warm")
    held = _held_per_block(160, tmp_path / "run")
    growth = sorted(b - a for a, b in itertools.pairwise(held[40:]))
    assert growth[len(growth) // 2] < 2048
