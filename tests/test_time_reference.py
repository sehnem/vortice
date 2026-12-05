# SPDX-License-Identifier: AGPL-3.0-or-later
"""Periods are built from the records' timestamps, never their position: a gap of
absent records gives the same results as the same moments recorded as missing values,
and the order records arrive in doesn't matter."""

from __future__ import annotations

import math
import shutil
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
import tomli_w

import vortice
from vortice.config.loader import load
from vortice.io.stream import discover

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START, END = datetime(2025, 1, 15, 10, 0), datetime(2025, 1, 15, 11, 30)
# Gaps inside a period, one across the 10:30 boundary, one long enough to matter.
GAPS = [
    (datetime(2025, 1, 15, 10, 5), timedelta(seconds=40)),
    (datetime(2025, 1, 15, 10, 29, 30), timedelta(seconds=75)),
    (datetime(2025, 1, 15, 11, 2), timedelta(seconds=100)),
]

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def _day() -> pl.DataFrame:
    cfg = load(SRC / "processing.toml")
    stream = cfg.station.streams[0]
    ts = stream.timestamp.column
    lo, hi = START - timedelta(minutes=30), END + timedelta(minutes=30)
    frames = [
        pl.scan_parquet(f).filter(pl.col(ts).is_between(lo, hi))
        for f in discover(stream, cfg.resolve)
    ]
    return pl.concat(frames).collect().sort(ts)


def _in_gaps(ts: pl.Expr) -> pl.Expr:
    out = pl.lit(False)
    for a, d in GAPS:
        out = out | ts.is_between(a, a + d, closed="left")
    return out


def _config(tmp: Path, name: str, df: pl.DataFrame) -> Path:
    d = tmp / name
    shutil.copytree(SRC, d)
    st = tomllib.loads((d / "station.toml").read_text())
    hf = st["streams"][0]
    hf.pop("paths", None)
    hf.pop("pattern", None)
    hf["files"] = ["hf.parquet"]
    df.write_parquet(d / "hf.parquet")
    (d / "station.toml").write_text(tomli_w.dumps(st))
    # The oracle's translation pins the reference's counting; these tests use the default.
    proc = d / "processing.toml"
    lines = proc.read_text().splitlines(keepends=True)
    proc.write_text("".join(x for x in lines if not x.startswith("missing_samples")))
    return proc


def _fluxes(proc: Path) -> dict:
    r = vortice.run(load(proc), periods=vortice.Periods(START, END), block=2)
    return {row["period_start"]: row for row in r.tables["fluxes"].iter_rows(named=True)}


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))


def test_absent_records_equal_missing_values_whatever_their_order(tmp_path: Path):
    day = _day()
    ts = pl.col("TIMESTAMP")
    absent = day.filter(~_in_gaps(ts))
    values = [c for c in day.columns if c != "TIMESTAMP"]
    nulls = day.with_columns(
        pl.when(_in_gaps(ts)).then(None).otherwise(pl.col(c)).alias(c) for c in values
    )
    shuffled = absent.sample(fraction=1.0, shuffle=True, seed=7)
    a = _fluxes(_config(tmp_path, "absent", absent))
    b = _fluxes(_config(tmp_path, "nulls", nulls))
    c = _fluxes(_config(tmp_path, "shuffled", shuffled))
    assert a.keys() == b.keys() == c.keys() and len(a) == 4
    for k in a:
        for col, v in a[k].items():
            assert _same(v, b[k][col]), (k, col, v, b[k][col])
            assert _same(v, c[k][col]), (k, col, v, c[k][col])


def test_a_variables_missing_share_counts_absent_records(tmp_path: Path):
    day = _day()
    ts = pl.col("TIMESTAMP")
    gap = ts.is_between(datetime(2025, 1, 15, 10, 10), datetime(2025, 1, 15, 10, 12))
    co2_out = ts.is_between(datetime(2025, 1, 15, 10, 20), datetime(2025, 1, 15, 10, 22))
    base = day.with_columns(pl.when(co2_out).then(None).otherwise(pl.col("CO2")).alias("CO2"))
    absent = base.filter(~gap)
    values = [c for c in day.columns if c != "TIMESTAMP"]
    nulls = base.with_columns(pl.when(gap).then(None).otherwise(pl.col(c)).alias(c) for c in values)
    period = datetime(2025, 1, 15, 10, 0)

    def removed(proc: Path) -> str | None:
        r = vortice.run(load(proc), periods=vortice.Periods(period, period), block=1)
        return r.tables["periods"].row(0, named=True)["removed"]

    # 4 of 30 minutes without CO2: over the 10 % allowance however the gap was left.
    assert "co2:too_many_missing" in (removed(_config(tmp_path, "a", absent)) or "")
    assert "co2:too_many_missing" in (removed(_config(tmp_path, "n", nulls)) or "")
    # The reference implementation's counting misses the absent records.
    proc = _config(tmp_path, "r", absent)
    proc.write_text(
        proc.read_text().replace("[processing]\n", '[processing]\nmissing_samples = "records"\n', 1)
    )
    assert "co2:too_many_missing" not in (removed(proc) or "")
