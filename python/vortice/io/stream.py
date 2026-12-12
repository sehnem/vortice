# SPDX-License-Identifier: AGPL-3.0-or-later
"""File discovery, the span index, and block reading of one stream (plan 05, IO-7).

A worker reads each file once per block of periods and slices it into periods
(plan 16, P8). Rows keep the files' order (files sorted by first timestamp, then by
name), which decides which record wins a duplicated sample slot.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from ..config.station import Stream
from .readers import Reader, reader_for

if TYPE_CHECKING:
    from .clock import Clock
from .timing import floor_to

_ONE_US = timedelta(microseconds=1)


@dataclass(frozen=True)
class FileSpan:
    path: Path
    first: datetime
    last: datetime


def ordered(found: Iterable[FileSpan | None]) -> list[FileSpan]:
    """The index: files with records, by first timestamp, ties in discovery order."""
    return sorted((s for s in found if s is not None), key=lambda s: s.first)


def discover(stream: Stream, resolve: Callable[[str], Path]) -> list[Path]:
    """Files of a stream: explicit `files`, or each path globbed with `pattern`."""
    if stream.files:
        return [resolve(f) for f in stream.files]
    out: list[Path] = []
    for p in stream.paths:
        root = resolve(p)
        out += sorted(root.glob(stream.pattern)) if stream.pattern else [root]
    return out


def polars_zone(tz: str) -> str:
    """A time zone as Polars takes it: IANA names as they are, `UTC±HH:MM` as an
    offset."""
    t = tz.strip()
    if t.upper().startswith("UTC") and len(t) > 3:
        return t[3:]
    return t


def to_zone(ts: pl.Series, source: str, target: str) -> pl.Series:
    """Timestamps recorded in `source` time, as `target` time (naive)."""
    if polars_zone(source) == polars_zone(target):
        return ts
    return (
        ts.dt.replace_time_zone(polars_zone(source), ambiguous="earliest", non_existent="null")
        .dt.convert_time_zone(polars_zone(target))
        .dt.replace_time_zone(None)
    )


class StreamSource:
    """One stream's files, indexed by time span, read a block of periods at a time.
    Timestamps are taken to `zone` (the site's) from the stream's own."""

    def __init__(
        self,
        stream: Stream,
        files: list[Path],
        period: timedelta,
        spans: list[FileSpan] | None = None,
        zone: str | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.stream = stream
        self.zone = zone or stream.timestamp.timezone
        self.clock = clock
        zoned = _Zoned(reader_for(stream), stream.timestamp.timezone, self.zone)
        self.reader: Reader = zoned if clock is None else _Clocked(zoned, clock)
        self.period = period
        self._period_us = period // _ONE_US
        self.ts = stream.timestamp.column
        self.end_stamped = stream.timestamp.reference == "end"
        if spans is None:
            spans = ordered([self.span_of(f) for f in files])
        self.spans = spans

    def span_of(self, path: Path) -> FileSpan | None:
        span = self.reader.span(path)
        return None if span is None else FileSpan(path, *span)

    def _key(self, t: datetime) -> datetime:
        # An end-stamped record exactly on a boundary belongs to the period it closes.
        return floor_to(t - _ONE_US if self.end_stamped else t, self._period_us)

    def period_keys(self) -> list[datetime]:
        """Every period between the first and the last record, empty ones included."""
        if not self.spans:
            return []
        first = self._key(min(s.first for s in self.spans))
        last = self._key(max(s.last for s in self.spans))
        n = (last - first) // self.period + 1
        return [first + i * self.period for i in range(n)]

    def _overlapping(self, start: datetime, end: datetime) -> list[FileSpan]:
        if self.end_stamped:
            return [s for s in self.spans if s.first <= end and s.last > start]
        return [s for s in self.spans if s.first < end and s.last >= start]

    def read_block(
        self, keys: Iterable[datetime], columns: list[str]
    ) -> dict[datetime, pl.DataFrame]:
        """The rows of each period in `keys`, each file read once."""
        keys = sorted(keys)
        if not keys:
            return {}
        start, end = keys[0], keys[-1] + self.period
        files = self._overlapping(start, end)
        if not files:
            return {k: pl.DataFrame() for k in keys}
        frames = [self.reader.read_window(s.path, columns, start, end) for s in files]
        closed = "right" if self.end_stamped else "left"
        df = pl.concat(frames, how="diagonal_relaxed").filter(
            pl.col(self.ts).is_between(start, end, closed=closed)
        )
        shift = _ONE_US if self.end_stamped else timedelta(0)
        df = df.with_columns(
            (pl.col(self.ts) - shift).dt.truncate(f"{self._period_us}us").alias("_key")
        )
        out = {k: pl.DataFrame() for k in keys}
        for part in df.partition_by("_key", maintain_order=True, include_key=True):
            k = part["_key"][0]
            if k in out:
                out[k] = part.drop("_key")
        return out


class _Clocked:
    """A reader whose timestamps come out corrected for the logger's clock (after
    the time zone)."""

    def __init__(self, inner: Reader, clock: Clock) -> None:
        self.inner, self.clock = inner, clock
        self.ts = inner.ts

    def span(self, path: Path) -> tuple[datetime, datetime] | None:
        span = self.inner.span(path)
        if span is None:
            return None
        z = self.clock.correct(pl.Series(list(span), dtype=pl.Datetime("us")))
        return z[0], z[1]

    def read_window(
        self, path: Path, columns: list[str], start: datetime, end: datetime
    ) -> pl.DataFrame:
        return self.read(path, columns)  # a correction may move records far

    def read(self, path: Path, columns: list[str]) -> pl.DataFrame:
        df = self.inner.read(path, columns)
        return df.with_columns(self.clock.correct(df[self.ts]).alias(self.ts))


class _Zoned:
    """A reader whose timestamps come out in another time zone."""

    def __init__(self, inner: Reader, source: str, target: str) -> None:
        self.inner, self.source, self.target = inner, source, target
        self.ts = inner.ts

    def span(self, path: Path) -> tuple[datetime, datetime] | None:
        span = self.inner.span(path)
        if span is None or polars_zone(self.source) == polars_zone(self.target):
            return span
        z = to_zone(pl.Series(list(span), dtype=pl.Datetime("us")), self.source, self.target)
        return z[0], z[1]

    def read_window(
        self, path: Path, columns: list[str], start: datetime, end: datetime
    ) -> pl.DataFrame:
        if polars_zone(self.source) == polars_zone(self.target):
            return self.inner.read_window(path, columns, start, end)
        # Two days cover any difference between zones, daylight saving included.
        margin = timedelta(days=2)
        return self._converted(self.inner.read_window(path, columns, start - margin, end + margin))

    def read(self, path: Path, columns: list[str]) -> pl.DataFrame:
        return self._converted(self.inner.read(path, columns))

    def _converted(self, df: pl.DataFrame) -> pl.DataFrame:
        if polars_zone(self.source) == polars_zone(self.target):
            return df
        return df.with_columns(to_zone(df[self.ts], self.source, self.target).alias(self.ts))
