# SPDX-License-Identifier: AGPL-3.0-or-later
"""Results must not depend on the worker count or block size (AGENTS rule 6)."""

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from vortice.engine.executor import run_parallel

CONFIG = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day/processing.toml"


@pytest.mark.skipif(not CONFIG.exists(), reason="CS_120 scenario not translated on this machine")
def test_workers_and_blocks_do_not_change_results() -> None:
    keys = [datetime(2025, 1, 15, h, m) for h in range(6, 9) for m in (0, 30)]
    one = run_parallel(CONFIG, keys, workers=1, block_size=6)
    two = run_parallel(CONFIG, keys, workers=2, block_size=2)
    a = pl.DataFrame(sorted(one.fluxes, key=lambda r: r["period_start"]))
    b = pl.DataFrame(sorted(two.fluxes, key=lambda r: r["period_start"]))
    assert a.equals(b)
