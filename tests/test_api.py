# SPDX-License-Identifier: AGPL-3.0-or-later
"""The public API (plan 14, API-1 to API-4)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

import vortice

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day/processing.toml"
W = vortice.Periods(start=datetime(2025, 1, 15, 10, 0), end=datetime(2025, 1, 15, 11, 30))

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


@pytest.fixture(scope="module")
def cfg():
    return vortice.load(SRC)


def test_check_and_plan(cfg):
    report = vortice.check(cfg, data=False)
    assert report.ok and report.systems == ("ec",) and report.files["hf"] >= 1
    assert report.periods["ec"] > 0 and len(report.deployments) == 1 and report.fits == ()
    (p,) = vortice.plan(cfg)
    assert p.system == "ec" and "qc" in p.stages and p.settings.sonic_model == "csat3"


def test_run_in_memory_with_events(cfg):
    seen = []
    result = vortice.run(cfg, periods=W, on_event=seen.append, block=2)
    kinds = [type(e).__name__ for e in seen]
    assert kinds[0] == "PlanReady" and kinds[-1] == "RunFinished"
    assert kinds.count("PeriodFinished") == 4 and kinds.count("BlockFinished") == 2
    assert result.summary.ok == 4 and not result.summary.cancelled
    assert result.tables["fluxes"].height == 4


def test_cancel_stops_after_the_running_block(cfg, tmp_path: Path):
    token = vortice.CancelToken()

    def handler(e):
        if isinstance(e, vortice.BlockFinished):
            token.cancel()

    result = vortice.run(
        cfg, periods=W, on_event=handler, cancel=token, block=1, output=tmp_path / "out"
    )
    assert result.summary.cancelled and result.summary.periods == 1
    assert (tmp_path / "out" / "fluxes.parquet").exists()


def test_timeline_and_explain(cfg):
    tl = vortice.timeline(cfg, W.start, W.end)
    assert tl.height == 4 and set(tl["system"]) == {"ec"}
    assert set(tl["canopy_height_origin"].drop_nulls()) <= {"point", "extrapolated"}
    ex = vortice.explain(cfg, datetime(2025, 1, 15, 12, 0))
    assert ex.status == "ok" and "qc" in ex.stages and "H" in ex.products["flux_l3"]


def test_fit(cfg):
    pf = vortice.fit(
        cfg, "planar_fit", window=(datetime(2025, 1, 15), datetime(2025, 1, 15, 23, 30))
    )
    assert pf is not None and "sector" in pf.to_doc()
