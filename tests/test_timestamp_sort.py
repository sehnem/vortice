# SPDX-License-Identifier: AGPL-3.0-or-later
"""External timestamp sorting retains the exact multiset and every repeated time."""

from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from vortice.io._timestamp_sort import sorted_steps

SOURCE = Path(__file__).parent / "data/ci_cs120/hf/cs120_2025-01-15.parquet"


@pytest.mark.parametrize("run_rows,merge_rows", [(7, 11), (20, 40), (10000, 10000)])
def test_external_counts_equal_the_full_sort_across_merge_levels(run_rows, merge_rows):
    values = pl.read_parquet(SOURCE, n_rows=600)["TIMESTAMP"].dt.epoch("us").to_numpy()
    values = np.concatenate([values[::-1], values[::3], values[:50]])
    first, last, counts = sorted_steps(
        iter(values[i : i + 5] for i in range(0, len(values), 5)),
        run_rows=run_rows,
        merge_rows=merge_rows,
    )
    ordered = np.sort(values)
    assert (first, last) == (int(ordered[0]), int(ordered[-1]))
    assert counts == Counter(int(v) for v in np.diff(ordered))
    assert sum(counts.values()) == len(values) - 1


def test_equal_timestamp_runs_never_need_an_unbounded_equal_value_array():
    value = pl.read_parquet(SOURCE, n_rows=1)["TIMESTAMP"].dt.epoch("us")[0]
    first, last, counts = sorted_steps(
        iter(np.full(100, value, dtype=np.int64) for _ in range(5)), run_rows=100, merge_rows=7
    )
    assert first == last == value and counts == {0: 499}


def test_empty_and_single_record_sources_have_no_invented_step():
    empty = np.array([], dtype=np.int64)
    assert sorted_steps(iter([empty])) == (None, None, Counter())
    value = pl.read_parquet(SOURCE, n_rows=1)["TIMESTAMP"].dt.epoch("us")[0]
    assert sorted_steps(iter([np.array([value], dtype=np.int64)])) == (value, value, Counter())
