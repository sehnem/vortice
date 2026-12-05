# SPDX-License-Identifier: AGPL-3.0-or-later
"""Logger clock correction (plan 04, STN-8; plan 05, IO-8).

`clock.<stream> = { offset_s, synced }` in the log records that the logger was
`offset_s` ahead of true time when observed, and with `synced` that it was set right
after. Between observations the offset is interpolated linearly (drift); after a sync
it restarts from zero; after the last observation the last offset holds, and before
the first the first one does. A stream without observations is never shifted.

The correction happens as records are read, before period assignment: true time is
logger time minus the offset at that time.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ..config.loader import Config

_US = 1_000_000


@dataclass(frozen=True)
class Clock:
    """A stream's clock offsets: (true time, offset s, synced) by time."""

    times: tuple[datetime, ...]
    offsets: tuple[float, ...]
    synced: tuple[bool, ...]

    def offset_s(self, t: datetime) -> float:
        """Logger minus true time at true time `t`, s."""
        i = bisect_right(self.times, t) - 1
        if i < 0:
            return self.offsets[0]
        start = 0.0 if self.synced[i] else self.offsets[i]
        if i == len(self.times) - 1:
            return start
        f = (t - self.times[i]) / (self.times[i + 1] - self.times[i])
        return start + f * (self.offsets[i + 1] - start)

    def _offsets_us(self, t_us: np.ndarray) -> np.ndarray:
        """offset_s, vectorized over µs since the epoch, in µs."""
        knots = np.array(
            [(t - datetime(1970, 1, 1)) // timedelta(microseconds=1) for t in self.times],
            dtype=np.int64,
        )
        out = np.empty(len(t_us), dtype=np.float64)
        i = np.searchsorted(knots, t_us, side="right") - 1
        offs = np.array(self.offsets) * _US
        start = np.where(np.array(self.synced), 0.0, offs)
        before = i < 0
        out[before] = offs[0]
        last = i == len(knots) - 1
        out[last] = start[-1]
        mid = ~before & ~last
        j = i[mid]
        f = (t_us[mid] - knots[j]) / (knots[j + 1] - knots[j])
        out[mid] = start[j] + f * (offs[j + 1] - start[j])
        return out

    def correct(self, ts: pl.Series) -> pl.Series:
        """True time of records stamped `ts` (logger time). The offset is a function
        of true time; two fixed-point steps settle it (offsets are seconds, the
        observations days apart)."""
        logger = ts.dt.epoch("us").to_numpy().astype(np.int64)
        true = logger - np.rint(self._offsets_us(logger)).astype(np.int64)
        true = logger - np.rint(self._offsets_us(true)).astype(np.int64)
        return pl.Series(ts.name, true, dtype=pl.Int64).cast(pl.Datetime("us"))


def clock_for(config: Config, stream_id: str) -> Clock | None:
    """The stream's clock from the log, or None (no observation, or not applied)."""
    if not config.processing.processing.clock.apply:
        return None
    obs = sorted(
        (
            (e.time, o)
            for e in config.station.log
            for sid, o in e.clock.items()
            if sid == stream_id and e.from_ is None
        ),
        key=lambda x: x[0],
    )
    if not obs:
        return None
    return Clock(
        tuple(t for t, _ in obs), tuple(o.offset_s for _, o in obs), tuple(o.synced for _, o in obs)
    )
