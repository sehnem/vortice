# SPDX-License-Identifier: AGPL-3.0-or-later
"""An analyzer on its own logger (plan 15, S3), validated by decomposition: the CS_120
day with the CO2/H2O columns moved to a second file set equals the one-stream run,
also when the second logger's clock runs ahead and the offset is declared."""

from __future__ import annotations

import math
import shutil
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
import tomli_w

from vortice.config.loader import load
from vortice.engine.executor import run_parallel
from vortice.io.stream import discover

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START, END = datetime(2025, 1, 15, 10, 0), datetime(2025, 1, 15, 11, 30)
MOVED = ("CO2", "H2O")

pytestmark = pytest.mark.skipif(
    not SRC.exists(), reason="CS_120 scenario not translated on this machine"
)


def _day(tmp: Path) -> pl.DataFrame:
    cfg = load(SRC / "processing.toml")
    stream = cfg.station.streams[0]
    files = discover(stream, cfg.resolve)
    ts = stream.timestamp.column
    lo, hi = START - timedelta(minutes=30), END + timedelta(minutes=30)
    return (
        pl.concat([pl.scan_parquet(f).filter(pl.col(ts).is_between(lo, hi)) for f in files])
        .collect()
        .sort(ts, maintain_order=True)
    )


def _config(tmp: Path, name: str, split: bool, ahead_s: float = 0.0) -> Path:
    d = tmp / name
    shutil.copytree(SRC, d)
    st = tomllib.loads((d / "station.toml").read_text())
    hf = st["streams"][0]
    ts = hf["timestamp"]["column"]
    day = _day(tmp)
    hf.pop("paths", None)
    hf.pop("pattern", None)
    if not split:
        day.write_parquet(d / "hf.parquet")
        hf["files"] = ["hf.parquet"]
    else:
        day.drop(MOVED).write_parquet(d / "hf.parquet")
        aux = day.select(ts, *MOVED).with_columns(pl.col(ts) + timedelta(seconds=ahead_s))
        aux.write_parquet(d / "aux.parquet")
        hf["files"] = ["hf.parquet"]
        st["streams"].append({**hf, "id": "aux", "files": ["aux.parquet"]})
        for vid in ("co2", "h2o"):
            st["log"][0]["variables"][vid]["stream"] = "aux"
        if ahead_s:
            for when in ("2025-01-14T00:00:00", "2025-01-16T00:00:00"):
                st["log"].append({"at": when, "clock": {"aux": {"offset_s": ahead_s}}})
    (d / "station.toml").write_text(tomli_w.dumps(st))
    return d / "processing.toml"


def _rows(proc: Path) -> dict:
    w = run_parallel(proc, None, 1, 8, start=START, end=END)
    return {r["period_start"]: r for r in w.fluxes}


def _eq(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))


@pytest.mark.parametrize("ahead_s", [0.0, 2.5])
def test_a_second_stream_equals_one_stream(tmp_path: Path, ahead_s: float):
    one = _rows(_config(tmp_path, "one", split=False))
    two = _rows(_config(tmp_path, "two", split=True, ahead_s=ahead_s))
    assert one.keys() == two.keys() and len(one) == 4
    for k, row in one.items():
        for col, v in row.items():
            assert _eq(two[k][col], v), (k, col, two[k][col], v)
