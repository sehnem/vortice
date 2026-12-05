# SPDX-License-Identifier: AGPL-3.0-or-later
"""The wide view (plan 12, OUT-6): every per-period native table of a run joined on
(system, period_start), for people used to one table."""

from __future__ import annotations

from pathlib import Path

import polars as pl

_TABLES = ("fluxes", "statistics", "qc_tests", "flux_levels", "biomet", "user_variables")


def wide(out: Path) -> pl.DataFrame:
    df = pl.read_parquet(out / "fluxes.parquet")
    for t in _TABLES[1:]:
        p = out / f"{t}.parquet"
        if not p.exists():
            continue
        other = pl.read_parquet(p)
        clash = [
            c for c in other.columns if c in df.columns and c not in ("system", "period_start")
        ]
        other = other.rename({c: f"{t}__{c}" for c in clash})
        df = df.join(other, on=["system", "period_start"], how="left")
    return df


def export(out: Path, target: Path) -> Path:
    df = wide(out)
    if target.suffix == ".csv":
        df.write_csv(target, null_value="")
    else:
        df.write_parquet(target)
    return target
