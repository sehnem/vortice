# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every column of the native tables is in the registry (columns.json is complete)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from vortice.engine.executor import run_parallel
from vortice.outputs.columns import FLUX_COLUMNS, PERIOD_COLUMNS, gas_columns

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"


@pytest.mark.skipif(not SRC.exists(), reason="CS_120 scenario not translated on this machine")
def test_rows_match_the_registry():
    t = datetime(2025, 1, 15, 12, 0)
    w = run_parallel(SRC / "processing.toml", [t], 1, 1)
    period_keys = {k for k in w.periods[0] if k != "_ids"} | {"not_deployed"}
    assert period_keys == {c.name for c in PERIOD_COLUMNS}
    known = {c.name for c in (*FLUX_COLUMNS, *gas_columns(w.gas_ids))}
    assert set(w.fluxes[0]) - known == set()


def test_specific_optional_column_units_precede_catch_all_patterns():
    from vortice.outputs.columns import describe

    assert describe("biomet", "coverage_rain").unit == "%"
    assert describe("biomet", "period_start").unit == ""
    assert describe("qc_tests", "st_diff_co2").unit == "%"
    assert describe("biomet", "rain").unit == "unit of the variable"
