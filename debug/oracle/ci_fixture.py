# SPDX-License-Identifier: AGPL-3.0-or-later
"""The fast CI tier's fixture (plan 13, VAL-6): two hours of `cs120_day` (four periods,
12:00 to 13:30, and the period before them, which seeds the storage) as Parquet, the
translated config pointing at it, and the reference store's scalars for those four
periods. Written to ``tests/data/ci_cs120/`` and versioned, so ``make check`` compares
vortice with the reference without the warehouse or the reference implementation.

Rebuild it when the reference store changes (from ``debug/``, after ``make capture
S=cs120_day`` and translating the scenario):

    ../.venv/bin/python -m oracle.ci_fixture
"""

from __future__ import annotations

import glob
import json
import shutil
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import tomli_w

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "scenarios/generated/v/cs120_day"
REF = HERE / "stores/ref/cs120_day"
OUT = HERE.parent / "tests/data/ci_cs120"
FIRST, LAST = datetime(2025, 1, 15, 12, 0), datetime(2025, 1, 15, 13, 30)
STEP = timedelta(minutes=30)


def main() -> None:
    station = tomllib.loads((SRC / "station.toml").read_text())
    (hf,) = [s for s in station["streams"] if s["id"] == "hf"]
    assert hf["format"] == "parquet" and hf["timestamp"]["reference"] == "end"
    files = sorted(f for p in hf["paths"] for f in glob.glob(str(Path(p) / hf["pattern"])))
    lo, hi = FIRST - STEP, LAST + STEP  # end-stamped records (lo, hi]
    df = (
        pl.concat([pl.scan_parquet(f) for f in files], how="diagonal_relaxed")
        .filter((pl.col("TIMESTAMP") > lo) & (pl.col("TIMESTAMP") <= hi))
        .sort("TIMESTAMP")
        .collect()
    )
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "hf").mkdir(parents=True)
    df.write_parquet(OUT / "hf" / "cs120_2025-01-15.parquet", compression="zstd")
    hf.update(paths=["hf"], pattern="*.parquet")
    (OUT / "station.toml").write_text(tomli_w.dumps(station))
    for f in SRC.iterdir():
        if f.name != "station.toml" and f.is_file():
            shutil.copy(f, OUT / f.name)
    ref = OUT / "ref"
    ref.mkdir()
    keep = pl.col("period_start").is_between(FIRST, LAST)
    pl.read_parquet(REF / "periods.parquet").filter(keep).write_parquet(ref / "periods.parquet")
    pl.read_parquet(REF / "scalars.parquet").filter(keep).write_parquet(
        ref / "scalars.parquet", compression="zstd"
    )
    full = json.loads((REF / "manifest.json").read_text())
    manifest = {
        "format_version": full["format_version"],
        "writer": full["writer"],
        "commit": full.get("reference_commit") or full.get("commit"),
        "scenario": "cs120_day",
        "periods": f"{FIRST:%Y-%m-%dT%H:%M} to {LAST:%Y-%m-%dT%H:%M}",
    }
    (ref / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"{df.height} records, {size / 1e6:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
