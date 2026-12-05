# SPDX-License-Identifier: AGPL-3.0-or-later
"""The robust cleaning scheme through a run (plan 11, QC-11)."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from vortice.config.loader import load
from vortice.engine.executor import run_parallel

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def test_both_stages(tmp_path: Path):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    proc = d / "processing.toml"
    proc.write_text(proc.read_text() + '\n[qc]\nscheme = "vitale_20"\n')
    w = run_parallel(
        proc, None, 2, 12, start=datetime(2025, 1, 15, 0, 0), end=datetime(2025, 1, 15, 23, 30)
    )
    w.out, w.config = tmp_path / "out", load(proc)
    w.close({})
    fl = pl.read_parquet(w.out / "fluxes.parquet")
    assert set(fl["vitale_h"].drop_nulls()) <= {"SevEr", "ModEr", "NoEr"}
    assert set(fl["qc_h"].drop_nulls()) <= {0, 2}
    assert fl["vitale_outlier_h"].drop_nulls().len() > 0
    # A SevEr statement always rejects; NoEr never does.
    for row in fl.iter_rows(named=True):
        for st, qc in (("vitale_h", "qc_h"), ("co2_vitale", "qc_co2_flux")):
            if row[st] == "SevEr" and row[qc] is not None:
                assert row[qc] == 2
            if row[st] == "NoEr" and row[qc] is not None:
                assert row[qc] == 0
