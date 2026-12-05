# SPDX-License-Identifier: AGPL-3.0-or-later
"""Checkpoint store: the format both the prototype (through the capture adapter) and
vortice (through its probes) write, so that either can be diffed against the other.

A store is a directory:

    manifest.json        who wrote it, from what config, when
    periods.parquet      one row per period: status, error, record counts
    scalars.parquet      long format: period_start, stage, quantity, value
    series/<YYYYMMDDHHMM>/<stage>.parquet   optional per-sample arrays
    outputs/<table>.parquet                 optional final output tables

Only polars is imported here: vortice must be able to write a store without the prototype.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import polars as pl

FORMAT_VERSION = 1

PERIOD_SCHEMA = {
    "period_start": pl.Datetime("us"),
    "status": pl.String,  # ok | skipped | error
    "error": pl.String,
    "n_raw_records": pl.Int64,
    "used_records": pl.Int64,
}

SCALAR_SCHEMA = {
    "period_start": pl.Datetime("us"),
    "stage": pl.String,
    "quantity": pl.String,
    "value": pl.Float64,
}


def period_key(dt: datetime) -> str:
    return dt.strftime("%Y%m%d%H%M")


@dataclass
class PeriodRecord:
    period_start: datetime
    status: str
    error: str | None = None
    n_raw_records: int | None = None
    used_records: int | None = None


@dataclass
class StoreWriter:
    """Accumulates checkpoints in memory and writes them on ``close``.

    Writing part files (``part`` set) lets parallel workers write side by side;
    ``merge_parts`` joins them afterwards.
    """

    root: Path
    part: str | None = None
    _periods: list[PeriodRecord] = field(default_factory=list)
    _rows: dict[str, list] = field(
        default_factory=lambda: {k: [] for k in SCALAR_SCHEMA}  # column buffers
    )

    def __post_init__(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def period(self, rec: PeriodRecord) -> None:
        self._periods.append(rec)

    def scalar(self, period_start: datetime, stage: str, quantity: str, value: float) -> None:
        self._rows["period_start"].append(period_start)
        self._rows["stage"].append(stage)
        self._rows["quantity"].append(quantity)
        self._rows["value"].append(_as_float(value))

    def scalars(
        self, period_start: datetime, stage: str, items: Iterable[tuple[str, float]]
    ) -> None:
        for q, v in items:
            self.scalar(period_start, stage, q, v)

    def series(self, period_start: datetime, stage: str, frame: pl.DataFrame) -> None:
        d = self.root / "series" / period_key(period_start)
        d.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(d / f"{stage}.parquet")

    def output(self, table: str, frame: pl.DataFrame) -> None:
        d = self.root / "outputs"
        d.mkdir(parents=True, exist_ok=True)
        name = table if self.part is None else f"{table}.{self.part}"
        frame.write_parquet(d / f"{name}.parquet")

    def close(self) -> None:
        suffix = "" if self.part is None else f".{self.part}"
        periods = (
            pl.DataFrame([p.__dict__ for p in self._periods], schema=PERIOD_SCHEMA, orient="row")
            if self._periods
            else pl.DataFrame(schema=PERIOD_SCHEMA)
        )
        periods.write_parquet(self.root / f"periods{suffix}.parquet")
        pl.DataFrame(self._rows, schema=SCALAR_SCHEMA).write_parquet(
            self.root / f"scalars{suffix}.parquet"
        )


def _as_float(v: object) -> float:
    if v is None:
        return math.nan
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return math.nan


def write_manifest(root: Path, manifest: dict) -> None:
    manifest = {"format_version": FORMAT_VERSION, **manifest}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")


def merge_parts(root: Path) -> None:
    """Join ``periods.*.parquet`` / ``scalars.*.parquet`` / ``outputs/*.N.parquet`` parts."""
    for base in ("periods", "scalars"):
        parts = sorted(root.glob(f"{base}.*.parquet"))
        if not parts:
            continue
        df = pl.concat([pl.read_parquet(p) for p in parts]).sort(
            "period_start", maintain_order=True
        )
        df.write_parquet(root / f"{base}.parquet")
        for p in parts:
            p.unlink()
    out = root / "outputs"
    if out.is_dir():
        tables: dict[str, list[Path]] = {}
        for p in out.glob("*.*.parquet"):
            tables.setdefault(p.name.split(".")[0], []).append(p)
        for table, parts in tables.items():
            frames = [pl.read_parquet(p) for p in sorted(parts)]
            df = pl.concat(frames, how="diagonal_relaxed")
            if "period_start" in df.columns:
                df = df.sort("period_start")
            df.write_parquet(out / f"{table}.parquet")
            for p in parts:
                p.unlink()


@dataclass(frozen=True)
class Store:
    root: Path

    @property
    def manifest(self) -> dict:
        return json.loads((self.root / "manifest.json").read_text())

    def periods(self) -> pl.DataFrame:
        return pl.read_parquet(self.root / "periods.parquet")

    def scalars(self) -> pl.LazyFrame:
        return pl.scan_parquet(self.root / "scalars.parquet")

    def series(self, period_start: datetime, stage: str) -> pl.DataFrame | None:
        p = self.root / "series" / period_key(period_start) / f"{stage}.parquet"
        return pl.read_parquet(p) if p.exists() else None

    def output(self, table: str) -> pl.DataFrame | None:
        p = self.root / "outputs" / f"{table}.parquet"
        return pl.read_parquet(p) if p.exists() else None
