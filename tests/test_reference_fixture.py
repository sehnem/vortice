# SPDX-License-Identifier: AGPL-3.0-or-later
"""The fast tier of the oracle (plan 13, VAL-6): four CS_120 periods checked stage by
stage against the reference's scalars, both versioned in `tests/data/ci_cs120`
(`debug/oracle/ci_fixture.py` writes them). Needs neither the warehouse nor the
reference implementation, with the oracle's own tolerances and known differences."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests/data/ci_cs120"
sys.path.insert(0, str(ROOT / "debug"))

from oracle.checkpoint import Store  # noqa: E402
from oracle.compare import diff_periods, diff_scalars, load_known, load_rules  # noqa: E402


def test_four_periods_match_the_reference(tmp_path: Path):
    from vortice.config.loader import load
    from vortice.engine.checkpoint import CheckpointProbe
    from vortice.engine.run import run

    probe = CheckpointProbe(tmp_path / "cand")
    summary = run(
        load(DATA / "processing.toml"),
        probe=probe,
        start=datetime(2025, 1, 15, 12, 0),
        end=datetime(2025, 1, 15, 13, 30),
    )
    probe.close({"scenario": "ci_cs120"})
    assert summary.periods == 4
    ref, cand = Store(DATA / "ref"), Store(tmp_path / "cand")
    d = diff_scalars(
        ref.scalars(),
        cand.scalars(),
        load_rules(ROOT / "debug/tolerances.toml"),
        load_known(ROOT / "debug/known_differences.toml"),
    )
    assert d.height > 5000
    bad = d.filter(pl.col("result").is_in(["fail", "missing_cand"]))
    assert bad.height == 0, bad.select("period_start", "stage", "quantity", "ref", "cand", "result")
    assert diff_periods(ref, cand).height == 0
