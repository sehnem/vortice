# SPDX-License-Identifier: AGPL-3.0-or-later
"""End to end (plan 13, VAL-12): the reference's final table against vortice's
tables through the column map (oracle.output_map).

    ../.venv/bin/python -m oracle.compare_outputs stores/ref/S stores/cand/S
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import polars as pl

from .output_map import MAP, PACKED, PERIOD_FLAGS, UNMAPPED, _pack

RTOL = 1e-10


def _tables(cand: Path) -> dict[str, pl.DataFrame]:
    return {p.stem: pl.read_parquet(p) for p in (cand / "outputs").glob("*.parquet")}


def _same(a, b) -> bool:
    if a is None or b is None:
        na = a is None or (isinstance(a, float) and math.isnan(a))
        nb = b is None or (isinstance(b, float) and math.isnan(b))
        return na and nb
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b or abs(a - b) <= RTOL * max(abs(a), abs(b))


def compare(ref_store: Path, cand_store: Path) -> pl.DataFrame:
    ref = pl.read_parquet(ref_store / "outputs" / "full_output.parquet")
    tabs = _tables(cand_store)
    rules: dict[str, tuple[str, pl.Expr]] = dict(MAP)
    qc_cols = tabs["qc_tests"].columns if "qc_tests" in tabs else []
    for name, spec in PACKED.items():
        test, slots, width, *absent = spec
        ran = any(c.startswith(f"{test}_") for c in qc_cols)
        # A test that did not run is all 9s; a slot the station lacks, its absent code.
        rules[name] = _pack(test, slots, width, absent[0] if absent and ran else 9)
    for name, test in PERIOD_FLAGS.items():
        rules[name] = ("qc_tests", 80 + pl.col(test).fill_null(9).cast(pl.Int64))
    rows = []
    keys = ref.select("period_start")
    for name in ref.columns:
        if name in UNMAPPED:
            continue
        rv = ref[name]
        if name not in rules:
            all_missing = rv.is_null().all() or (rv.dtype.is_float() and rv.is_nan().all())
            status = "absent slot" if all_missing else "no rule"
            rows.append(
                {"column": name, "status": status, "n": rv.len(), "fail": 0, "max_rel": None}
            )
            continue
        table, expr = rules[name]
        t = tabs.get(table)
        cv: list
        if t is None:
            cv = [None] * rv.len()
        else:
            # A column a table doesn't have (a test that did not run) reads as missing.
            need = [c for c in expr.meta.root_names() if c not in t.columns]
            t2 = t.with_columns(pl.lit(None).alias(c) for c in need)
            got = t2.select(pl.col("period_start"), expr.alias("_v"))
            cv = keys.join(got, on="period_start", how="left")["_v"].to_list()
        fails, worst = 0, 0.0
        for a, b in zip(rv.to_list(), cv, strict=True):
            if not _same(a, b):
                fails += 1
                try:
                    worst = max(worst, abs(float(a) - float(b)) / max(abs(float(a)), abs(float(b))))
                except (TypeError, ValueError, ZeroDivisionError):
                    worst = math.inf
        rows.append(
            {
                "column": name,
                "status": "fail" if fails else "pass",
                "n": rv.len(),
                "fail": fails,
                "max_rel": worst or None,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ref", type=Path)
    ap.add_argument("cand", type=Path)
    a = ap.parse_args(argv)
    d = compare(a.ref, a.cand)
    with pl.Config(tbl_rows=200, tbl_width_chars=160):
        bad = d.filter(pl.col("status").is_in(["fail", "no rule"]))
        if bad.height:
            print(bad)
    counts = dict(d.group_by("status").len().iter_rows())
    print(
        f"{d.height} columns: {counts.get('pass', 0)} pass, {counts.get('fail', 0)} fail, "
        f"{counts.get('absent slot', 0)} absent slots, {counts.get('no rule', 0)} without rule, "
        f"{len(UNMAPPED)} not compared by design"
    )


if __name__ == "__main__":
    main()
