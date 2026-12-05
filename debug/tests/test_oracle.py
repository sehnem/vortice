# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the oracle tooling itself: a comparison tool that cannot fail is worse
than none. These need only polars and numpy (no prototype, no data):

    ../../vortice-prototype/.venv/bin/python -m pytest -q -p no:cacheprovider tests   # from debug/
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oracle import compare  # noqa: E402
from oracle.checkpoint import PeriodRecord, Store, StoreWriter, merge_parts, write_manifest  # noqa: E402

T0 = datetime(2025, 1, 15)
PERIODS = [T0 + timedelta(minutes=30 * i) for i in range(4)]
DEBUG = Path(__file__).resolve().parent.parent


def make_store(
    root: Path, perturb: dict | None = None, drop: set | None = None, skip: set | None = None
) -> Path:
    perturb, drop, skip = perturb or {}, drop or set(), skip or set()
    w = StoreWriter(root)
    for i, p in enumerate(PERIODS):
        if p in skip:
            w.period(PeriodRecord(p, "skipped"))
            continue
        w.period(PeriodRecord(p, "ok", None, 18000, 17990))
        values = {
            ("raw_stats", "mean.co2"): 15.0 + i,
            ("rotated_stats", "cov.w.ts"): 0.1 * (i + 1),
            ("screening", "spikes.co2"): float(i),
            ("flux_l3", "H"): 100.0 + i,
            ("flux_l3", "ch4"): math.nan,
        }
        for (stage, q), v in values.items():
            if (p, stage, q) in drop:
                continue
            w.scalar(p, stage, q, perturb.get((p, stage, q), v))
    w.close()
    write_manifest(root, {"writer": "test"})
    return root


def run(ref: Path, cand: Path, tmp: Path, known: str = "") -> int:
    k = tmp / "known.toml"
    k.write_text(known)
    return compare.main(
        [str(ref), str(cand), "--tolerances", str(DEBUG / "tolerances.toml"), "--known", str(k)]
    )


def diff(ref: Path, cand: Path, known: list | None = None):
    return compare.diff_scalars(
        Store(ref).scalars(),
        Store(cand).scalars(),
        compare.load_rules(DEBUG / "tolerances.toml"),
        known or [],
    )


def test_identical_stores_pass(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    b = make_store(tmp_path / "b")
    assert run(a, b, tmp_path) == 0


def test_nan_on_both_sides_passes_nan_on_one_fails(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    b = make_store(tmp_path / "b", perturb={(PERIODS[1], "flux_l3", "ch4"): 1.0})
    d = diff(a, b)
    assert d.filter(pl_eq(d, "flux_l3", "ch4", PERIODS[1]))["result"].to_list() == ["fail"]
    assert d.filter(pl_eq(d, "flux_l3", "ch4", PERIODS[0]))["result"].to_list() == ["pass"]


def test_relative_tolerance(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    tiny = make_store(
        tmp_path / "tiny", perturb={(PERIODS[0], "flux_l3", "H"): 100.0 * (1 + 1e-12)}
    )
    big = make_store(tmp_path / "big", perturb={(PERIODS[0], "flux_l3", "H"): 100.0 * (1 + 1e-6)})
    assert run(a, tiny, tmp_path) == 0
    assert run(a, big, tmp_path) == 1


def test_counts_must_match_exactly(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    b = make_store(tmp_path / "b", perturb={(PERIODS[2], "screening", "spikes.co2"): 3.0})
    assert run(a, b, tmp_path) == 1


def test_first_divergent_stage_is_the_earliest(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    b = make_store(
        tmp_path / "b",
        perturb={
            (PERIODS[1], "flux_l3", "H"): 50.0,
            (PERIODS[1], "rotated_stats", "cov.w.ts"): 9.0,
        },
    )
    fd = compare.first_divergence(diff(a, b))
    assert fd["first_stage"].to_list() == ["rotated_stats"]


def test_missing_in_candidate_fails_extra_in_candidate_does_not(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    b = make_store(tmp_path / "b", drop={(PERIODS[0], "flux_l3", "H")})
    assert run(a, b, tmp_path) == 1
    assert run(b, a, tmp_path) == 0  # the candidate has more than the reference


def test_nan_in_reference_absent_in_candidate_passes(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    b = make_store(tmp_path / "b", drop={(p, "flux_l3", "ch4") for p in PERIODS})
    assert run(a, b, tmp_path) == 0


def test_period_status_difference_fails(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    b = make_store(tmp_path / "b", skip={PERIODS[3]})
    assert run(a, b, tmp_path) == 1


def test_known_difference_is_reported_not_failed(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    b = make_store(tmp_path / "b", perturb={(PERIODS[2], "screening", "spikes.co2"): 3.0})
    known = (
        '[[difference]]\nstage = "screening"\nquantity = "spikes.*"\n'
        'periods = [2025-01-15T01:00:00]\nreason = "threshold tie"\n'
    )
    assert run(a, b, tmp_path, known) == 0


def test_known_difference_covers_a_quantity_the_candidate_does_not_report(
    tmp_path: Path,
) -> None:
    a = make_store(tmp_path / "a")
    b = make_store(tmp_path / "b", drop={(p, "flux_l3", "H") for p in PERIODS})
    assert run(a, b, tmp_path) == 1
    known = '[[difference]]\nstage = "flux_l3"\nquantity = "H"\nreason = "reported elsewhere"\n'
    assert run(a, b, tmp_path, known) == 0


def test_known_difference_needs_a_reason(tmp_path: Path) -> None:
    a = make_store(tmp_path / "a")
    with pytest.raises(SystemExit):
        run(a, a, tmp_path, '[[difference]]\nstage = "qc"\n')


def test_parts_merge_in_period_order(tmp_path: Path) -> None:
    root = tmp_path / "s"
    for part, periods in (("001", PERIODS[2:]), ("000", PERIODS[:2])):
        w = StoreWriter(root, part=part)
        for p in periods:
            w.period(PeriodRecord(p, "ok"))
            w.scalar(p, "flux_l3", "H", 1.0)
        w.close()
    merge_parts(root)
    write_manifest(root, {"writer": "test"})
    assert Store(root).periods()["period_start"].to_list() == PERIODS
    assert not list(root.glob("*.0*.parquet"))


def pl_eq(d, stage: str, q: str, p: datetime):
    import polars as pl

    return (pl.col("stage") == stage) & (pl.col("quantity") == q) & (pl.col("period_start") == p)
