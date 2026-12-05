# SPDX-License-Identifier: AGPL-3.0-or-later
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from vortice.io.grid import assemble

T0 = datetime(2025, 1, 1)


def frame(offsets_ms: list[int], values: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {"TIMESTAMP": [T0 + timedelta(milliseconds=m) for m in offsets_ms], "x": values}
    )


def test_end_stamped_slots_and_padding() -> None:
    g = assemble(frame([100, 200, 400], [1.0, 2.0, 4.0]), "TIMESTAMP", T0, 100_000, 4, True, ["x"])
    assert np.array_equal(g.columns["x"], [1.0, 2.0, np.nan, 4.0], equal_nan=True)
    assert g.padding.tolist() == [False, False, True, False]


def test_first_record_of_a_slot_wins_and_off_grid_samples_fill_their_slot() -> None:
    g = assemble(frame([176, 150, 276], [1.0, 9.0, 2.0]), "TIMESTAMP", T0, 100_000, 3, True, ["x"])
    assert np.array_equal(g.columns["x"], [np.nan, 1.0, 2.0], equal_nan=True)


def test_the_last_record_of_a_slot_can_win() -> None:
    f = frame([176, 150, 276, 200], [1.0, 9.0, 2.0, 7.0])
    g = assemble(f, "TIMESTAMP", T0, 100_000, 3, True, ["x"], "last")
    assert np.array_equal(g.columns["x"], [np.nan, 7.0, 2.0], equal_nan=True)


def test_shared_slots_can_fail_the_period() -> None:
    f = frame([100, 200, 200], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="1 records share a sample slot"):
        assemble(f, "TIMESTAMP", T0, 100_000, 3, True, ["x"], "fail")
    g = assemble(frame([100, 200], [1.0, 2.0]), "TIMESTAMP", T0, 100_000, 3, True, ["x"], "fail")
    assert g.columns["x"][:2].tolist() == [1.0, 2.0]


def test_a_shared_slot_fails_only_its_period(tmp_path):
    """With `duplicates = "fail"`, a duplicated record is its period's error; the run
    goes on."""
    import shutil
    from pathlib import Path

    import vortice

    d = tmp_path / "d"
    shutil.copytree(Path(__file__).parent / "data/ci_cs120", d)
    hf = next((d / "hf").glob("*.parquet"))
    df = pl.read_parquet(hf)
    dup = df.filter(pl.col("TIMESTAMP") == datetime(2025, 1, 15, 12, 40))
    pl.concat([df, dup]).sort("TIMESTAMP", maintain_order=True).write_parquet(hf)
    proc = d / "processing.toml"
    proc.write_text(
        proc.read_text().replace("[processing]\n", '[processing]\nduplicates = "fail"\n')
    )
    w = vortice.Periods(datetime(2025, 1, 15, 12, 0), datetime(2025, 1, 15, 13, 30))
    r = vortice.run(vortice.load(proc), periods=w)
    status = r.tables["periods"].select("period_start", "status", "reason").rows()
    assert [s for _, s, _ in status] == ["ok", "error", "ok", "ok"]
    assert "share a sample slot" in status[1][2]
