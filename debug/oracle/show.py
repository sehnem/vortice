# SPDX-License-Identifier: AGPL-3.0-or-later
"""Print what a checkpoint store holds for one period, optionally side by side with a
second store.

    python -m oracle.show STORE --period DT [--stage S ...] [--grep PATTERN] [--other STORE]
    python -m oracle.show STORE --summary
"""

from __future__ import annotations

import argparse
import fnmatch
from datetime import datetime
from pathlib import Path

import polars as pl

from .checkpoint import Store
from .names import STAGE_ORDER


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="oracle.show", description=__doc__.split("\n\n")[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--period", type=datetime.fromisoformat)
    ap.add_argument("--stage", action="append", default=[])
    ap.add_argument("--grep", help="quantity glob, e.g. 'cov.w.*'")
    ap.add_argument("--other", type=Path, help="a second store to show alongside")
    ap.add_argument("--summary", action="store_true", help="manifest and period counts")
    ap.add_argument("--nan", action="store_true", help="include NaN values")
    a = ap.parse_args(argv)

    pl.Config.set_tbl_rows(500)
    pl.Config.set_fmt_str_lengths(60)
    pl.Config.set_float_precision(12)
    s = Store(a.store)
    if a.summary or a.period is None:
        for k, v in s.manifest.items():
            print(f"{k:18s} {v}")
        print(s.periods()["status"].value_counts().sort("status"))
        return

    def load(store: Store) -> pl.DataFrame:
        lf = store.scalars().filter(pl.col("period_start") == a.period)
        if a.stage:
            lf = lf.filter(pl.col("stage").is_in(a.stage))
        df = lf.collect()
        if a.grep:
            df = df.filter(
                pl.col("quantity").map_elements(
                    lambda q: fnmatch.fnmatchcase(q, a.grep), return_dtype=pl.Boolean
                )
            )
        return df

    df = load(s)
    if a.other:
        df = df.join(
            load(Store(a.other)).rename({"value": "other"}),
            on=["period_start", "stage", "quantity"],
            how="full",
            coalesce=True,
        ).with_columns(diff=pl.col("other") - pl.col("value"))
    if not a.nan:
        df = df.filter(pl.col("value").is_not_nan() | pl.col("value").is_null())
    df = df.with_columns(o=pl.col("stage").replace_strict(STAGE_ORDER, default=99))
    print(df.sort("o", "quantity").drop("o", "period_start"))


if __name__ == "__main__":
    main()
