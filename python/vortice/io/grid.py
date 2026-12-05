# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sample-grid assembly (plan 05, IO-8): each record fills the slot it falls in, the
first record of a slot wins (in file order) unless `duplicates` says otherwise, and
empty slots become padding rows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt
import polars as pl


@dataclass(frozen=True)
class Grid:
    columns: dict[str, npt.NDArray[np.float64]]
    padding: npt.NDArray[np.bool_]
    n_records: int


def assemble(
    part: pl.DataFrame,
    ts_column: str,
    start: datetime,
    interval_us: int,
    n_slots: int,
    end_stamped: bool,
    columns: list[str],
    duplicates: str = "first",
) -> Grid:
    """Place a period's rows on its sample grid. Records sharing a slot: the first
    (in file order) or the `last` fills it, or the period fails (`fail`)."""
    pad = np.ones(n_slots, dtype=bool)
    out = {c: np.full(n_slots, np.nan) for c in columns}
    if part.is_empty():
        return Grid(out, pad, 0)
    since = (
        part.select(
            (pl.col(ts_column) - pl.lit(start).cast(part.schema[ts_column])).dt.total_microseconds()
        )
        .to_series()
        .to_numpy()
    )
    # End-stamped: (start, end] in slots 1..N; start-stamped: [start, end) in 0..N-1.
    slot = (since + interval_us - 1) // interval_us - 1 if end_stamped else since // interval_us
    keep = (slot >= 0) & (slot < n_slots)
    slot = slot[keep]
    if duplicates == "last":
        uniq, back = np.unique(slot[::-1], return_index=True)
        pick = len(slot) - 1 - back
    else:
        uniq, pick = np.unique(slot, return_index=True)
        if duplicates == "fail" and len(uniq) < len(slot):
            raise ValueError(
                f"{len(slot) - len(uniq)} records share a sample slot with another "
                f"(duplicated or off-grid timestamps; processing.duplicates = 'fail')"
            )
    rows = np.flatnonzero(keep)[pick]
    pad[uniq] = False
    for c in columns:
        if c in part.columns:
            values = part[c].cast(pl.Float64).to_numpy(allow_copy=True)
            out[c][uniq] = values[rows]
    return Grid(out, pad, len(part))
