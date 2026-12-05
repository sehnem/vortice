# SPDX-License-Identifier: AGPL-3.0-or-later
"""Diff two checkpoint stores: a reference (the prototype) and a candidate (vortice, or the prototype
again for a determinism check).

    python -m oracle.compare REF CAND [--tolerances FILE] [--known FILE]
                             [--stage S] [--period DT] [--series DT] [--report FILE]

What it reports, in the order to read it:

1. **Period status** differences (processed by one side, skipped by the other).
2. **First divergent stage per period**: the earliest stage, in ``names.STAGES``
   order, holding a failing quantity. Fix the most common one first; later
   failures are usually its consequences.
3. A per-stage summary and the worst quantities.
4. With ``--series DT``: per-sample arrays of one period, column by column, with the
   first sample index that differs.

A quantity passes when both sides are NaN, or ``|a-b| <= atol`` or
``|a-b| / max(|a|,|b|) <= rtol``. Tolerances come from ``tolerances.toml`` (first
matching rule wins). Accepted, explained differences come from
``known_differences.toml`` and are reported as *known*, not as failures.

Exit status: 0 when nothing fails and the candidate covers every reference
quantity; 1 otherwise.
"""

from __future__ import annotations

import argparse
import fnmatch
import sys
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from .checkpoint import Store
from .names import STAGE_ORDER

HERE = Path(__file__).resolve().parent.parent
# Per-sample arrays: relative difference above which a sample counts as differing.
SERIES_RTOL = 1e-12


@dataclass(frozen=True)
class Rule:
    stage: str
    quantity: str
    rtol: float
    atol: float


def load_rules(path: Path) -> list[Rule]:
    doc = tomllib.loads(path.read_text())
    return [
        Rule(r.get("stage", "*"), r.get("quantity", "*"), float(r["rtol"]), float(r["atol"]))
        for r in doc["rule"]
    ]


@dataclass(frozen=True)
class Known:
    stage: str
    quantity: str
    periods: tuple[datetime, ...]  # empty: every period
    reason: str
    missing_only: bool = False  # only where the candidate has no such quantity


def load_known(path: Path) -> list[Known]:
    if not path.exists():
        return []
    doc = tomllib.loads(path.read_text())
    out = []
    for k in doc.get("difference", []):
        if not k.get("reason"):
            raise SystemExit(f"{path}: every known difference needs a reason")
        periods = tuple(datetime.fromisoformat(str(p)) for p in k.get("periods", []))
        out.append(
            Known(
                k.get("stage", "*"),
                k.get("quantity", "*"),
                periods,
                k["reason"],
                bool(k.get("missing_only", False)),
            )
        )
    return out


def _keys_table(pairs: pl.DataFrame, rules: list[Rule]) -> pl.DataFrame:
    rtol, atol = [], []
    for stage, quantity in pairs.iter_rows():
        for r in rules:
            if fnmatch.fnmatchcase(stage, r.stage) and fnmatch.fnmatchcase(quantity, r.quantity):
                rtol.append(r.rtol)
                atol.append(r.atol)
                break
        else:
            raise SystemExit(f"no tolerance rule matches {stage}/{quantity}; add a catch-all")
    return pairs.with_columns(rtol=pl.Series(rtol), atol=pl.Series(atol))


def diff_scalars(
    ref: pl.LazyFrame, cand: pl.LazyFrame, rules: list[Rule], known: list[Known]
) -> pl.DataFrame:
    j = (
        ref.join(
            cand,
            on=["period_start", "stage", "quantity"],
            how="full",
            coalesce=True,
            suffix="_cand",
        )
        .rename({"value": "ref", "value_cand": "cand"})
        .collect()
    )
    j = j.with_columns(
        present_ref=pl.col("ref").is_not_null(), present_cand=pl.col("cand").is_not_null()
    )
    pairs = j.select("stage", "quantity").unique()
    j = j.join(_keys_table(pairs, rules), on=["stage", "quantity"], how="left")
    a, b = pl.col("ref"), pl.col("cand")
    abs_diff = (a - b).abs()
    rel_diff = abs_diff / pl.max_horizontal(a.abs(), b.abs())
    both_nan = a.is_nan() & b.is_nan()
    close = (abs_diff <= pl.col("atol")) | (rel_diff <= pl.col("rtol")) | (a == b)
    j = j.with_columns(abs_diff=abs_diff, rel_diff=rel_diff).with_columns(
        # the prototype carries absent variables as NaN in fixed slots; vortice doesn't emit
        # them. Absent on one side and NaN on the other is agreement.
        result=pl.when(~pl.col("present_cand") & a.is_nan())
        .then(pl.lit("pass"))
        .when(~pl.col("present_cand"))
        .then(pl.lit("missing_cand"))
        .when(~pl.col("present_ref"))
        .then(pl.lit("only_cand"))
        .when(both_nan | close)
        .then(pl.lit("pass"))
        .otherwise(pl.lit("fail"))
    )
    if known:
        is_known = pl.lit(False)
        for k in known:
            cond = pl.col("stage").map_elements(
                lambda s, k=k: fnmatch.fnmatchcase(s, k.stage), return_dtype=pl.Boolean
            ) & pl.col("quantity").map_elements(
                lambda q, k=k: fnmatch.fnmatchcase(q, k.quantity), return_dtype=pl.Boolean
            )
            if k.periods:
                cond = cond & pl.col("period_start").is_in(list(k.periods))
            if k.missing_only:
                cond = cond & (pl.col("result") == "missing_cand")
            is_known = is_known | cond
        j = j.with_columns(
            result=pl.when(pl.col("result").is_in(["fail", "missing_cand"]) & is_known)
            .then(pl.lit("known"))
            .otherwise(pl.col("result"))
        )
    return j.with_columns(
        stage_order=pl.col("stage").replace_strict(STAGE_ORDER, default=len(STAGE_ORDER))
    )


def diff_periods(ref: Store, cand: Store) -> pl.DataFrame:
    return (
        ref.periods()
        .select("period_start", pl.col("status").alias("ref"))
        .join(
            cand.periods().select("period_start", pl.col("status").alias("cand")),
            on="period_start",
            how="full",
            coalesce=True,
        )
        .filter(pl.col("ref").fill_null("absent") != pl.col("cand").fill_null("absent"))
        .sort("period_start")
    )


def first_divergence(d: pl.DataFrame) -> pl.DataFrame:
    return (
        d.filter(pl.col("result") == "fail")
        .group_by("period_start")
        .agg(pl.col("stage").sort_by("stage_order").first().alias("first_stage"))
        .group_by("first_stage")
        .agg(pl.len().alias("periods"), pl.col("period_start").min().alias("example_period"))
        .sort("periods", descending=True)
    )


def stage_summary(d: pl.DataFrame) -> pl.DataFrame:
    return (
        d.group_by("stage", "stage_order")
        .agg(
            pl.len().alias("n"),
            (pl.col("result") == "fail").sum().alias("fail"),
            (pl.col("result") == "known").sum().alias("known"),
            (pl.col("result") == "missing_cand").sum().alias("missing_cand"),
            (pl.col("result") == "only_cand").sum().alias("only_cand"),
            pl.col("rel_diff").filter(pl.col("rel_diff").is_finite()).max().alias("max_rel"),
            pl.col("abs_diff").filter(pl.col("abs_diff").is_finite()).max().alias("max_abs"),
        )
        .sort("stage_order")
        .drop("stage_order")
    )


def worst(d: pl.DataFrame, n: int) -> pl.DataFrame:
    return (
        d.filter(pl.col("result") == "fail")
        .group_by("stage", "quantity")
        .agg(
            pl.len().alias("periods"),
            pl.col("rel_diff").max().alias("max_rel"),
            pl.col("abs_diff").max().alias("max_abs"),
            pl.col("period_start")
            .sort_by("rel_diff", descending=True)
            .first()
            .alias("worst_period"),
        )
        .sort(["periods", "max_rel"], descending=True)
        .head(n)
    )


def diff_series(ref: Store, cand: Store, period: datetime) -> pl.DataFrame:
    rows = []
    stages = sorted(
        {p.stem for s in (ref, cand) for p in (s.root / "series").glob(f"{period:%Y%m%d%H%M}/*")}
    )
    for stage in stages:
        a, b = ref.series(period, stage), cand.series(period, stage)
        if a is None or b is None:
            rows.append({"stage": stage, "column": "*", "note": "missing on one side"})
            continue
        if a.height != b.height:
            rows.append({"stage": stage, "column": "*", "note": f"rows {a.height} vs {b.height}"})
            continue
        for c in a.columns:
            if c not in b.columns:
                rows.append({"stage": stage, "column": c, "note": "missing in candidate"})
                continue
            x = a[c].cast(pl.Float64).to_numpy()
            y = b[c].cast(pl.Float64).to_numpy()
            nan_mismatch = np.isnan(x) != np.isnan(y)
            delta = np.nan_to_num(np.abs(x - y), nan=0.0)
            scale = np.nan_to_num(np.maximum(np.abs(x), np.abs(y)), nan=1.0)
            idx = np.flatnonzero(nan_mismatch | (delta > SERIES_RTOL * scale))
            rows.append(
                {
                    "stage": stage,
                    "column": c,
                    "max_abs": float(delta.max()) if delta.size else 0.0,
                    "nan_mismatch": int(nan_mismatch.sum()),
                    "differing_samples": int(idx.size),
                    "first_diff_sample": int(idx[0]) if idx.size else None,
                    "note": "",
                }
            )
    return pl.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="oracle.compare", description=__doc__.split("\n\n")[0])
    ap.add_argument("ref", type=Path)
    ap.add_argument("cand", type=Path)
    ap.add_argument("--tolerances", type=Path, default=HERE / "tolerances.toml")
    ap.add_argument("--known", type=Path, default=HERE / "known_differences.toml")
    ap.add_argument("--stage", action="append", default=[], help="restrict to these stages")
    ap.add_argument("--period", type=datetime.fromisoformat, help="restrict to one period")
    ap.add_argument("--series", type=datetime.fromisoformat, help="diff one period's arrays")
    ap.add_argument("--worst", type=int, default=25)
    ap.add_argument("--report", type=Path, help="also write the report here (Markdown)")
    a = ap.parse_args(argv)

    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_fmt_str_lengths(60)
    ref, cand = Store(a.ref), Store(a.cand)
    out: list[str] = []

    def emit(title: str, df: pl.DataFrame | str) -> None:
        text = df if isinstance(df, str) else str(df)
        out.append(f"## {title}\n\n```\n{text}\n```\n")
        print(f"\n== {title}\n{text}")

    if a.series is not None:
        emit(f"series {a.series}", diff_series(ref, cand, a.series))
        return 0

    rs, cs = ref.scalars(), cand.scalars()
    if a.stage:
        rs, cs = (
            rs.filter(pl.col("stage").is_in(a.stage)),
            cs.filter(pl.col("stage").is_in(a.stage)),
        )
    if a.period is not None:
        rs = rs.filter(pl.col("period_start") == a.period)
        cs = cs.filter(pl.col("period_start") == a.period)

    d = diff_scalars(rs, cs, load_rules(a.tolerances), load_known(a.known))
    status = diff_periods(ref, cand)
    emit("period status differences", status if status.height else "none")
    fd = first_divergence(d)
    emit("first divergent stage per period", fd if fd.height else "none")
    emit("per stage", stage_summary(d))
    w = worst(d, a.worst)
    emit("worst quantities", w if w.height else "none")
    if a.period is not None:
        emit(
            f"failing quantities in {a.period}",
            d.filter(pl.col("result") != "pass")
            .sort("stage_order", "quantity")
            .select("stage", "quantity", "ref", "cand", "abs_diff", "rel_diff", "result"),
        )

    n_fail = int((d["result"] == "fail").sum())
    n_missing = int((d["result"] == "missing_cand").sum())
    verdict = (
        f"{d.height} values compared: {n_fail} fail, {n_missing} missing in candidate, "
        f"{int((d['result'] == 'known').sum())} known, {status.height} period status differences"
    )
    emit("verdict", verdict)
    if a.report:
        header = (
            f"# Oracle comparison\n\n- reference: `{a.ref}` ({ref.manifest.get('writer')}, "
            f"commit {ref.manifest.get('reference_commit') or ref.manifest.get('commit')})\n"
            f"- candidate: `{a.cand}` ({cand.manifest.get('writer')})\n\n"
        )
        a.report.write_text(header + "\n".join(out))
    return 1 if (n_fail or n_missing or status.height) else 0


if __name__ == "__main__":
    sys.exit(main())
