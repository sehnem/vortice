# SPDX-License-Identifier: AGPL-3.0-or-later
"""File readers of the stream formats (plan 05, IO-1..IO-4): Parquet, Campbell
Scientific TOA5 and TOB1/2/3 binaries, delimited text and LI-COR GHG archives.

Every reader gives a file's time span (for the index) and its rows: the timestamp
column, then the requested columns as Float64. Text records are kept exactly as
recorded or dropped whole: a record with the wrong number of fields, or a field that
is not a number nor a missing-value token, is left out and counted, never guessed at.
A column in which no field is a number is a text column (a label, a status string):
it is kept as text, takes no part in that check, and cannot be read as a variable.
"""

from __future__ import annotations

import csv
import io
import re
import warnings
import zipfile
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl

from ..config.station import Stream

# Missing-value tokens of loggers and LI-COR files; a stream's `missing` adds to them.
DEFAULT_MISSING = ["NAN", "NaN", "nan", "", "INF", "-INF", "-9999", "-9999.0"]
_TOA5_TS = "%Y-%m-%d %H:%M:%S%.f"


@dataclass(frozen=True)
class ParseIssue:
    record: int
    column: str | None
    raw: str
    message: str


class MalformedRecords(ValueError):
    def __init__(self, message: str, issues: tuple[ParseIssue, ...]) -> None:
        super().__init__(message)
        self.issues = issues


def _prefix(path: Path, count: int, budget: int = 1 << 20) -> bytes:
    out = bytearray()
    with path.open("rb") as f:
        for _ in range(count):
            line = f.readline(budget - len(out) + 1)
            if not line:
                break
            out.extend(line)
            if len(out) > budget:
                raise ValueError("Preview exceeds the 1 MiB sample budget")
    return bytes(out)


class Reader(Protocol):
    ts: str

    def span(self, path: Path) -> tuple[datetime, datetime] | None: ...

    def read(self, path: Path, columns: list[str]) -> pl.DataFrame: ...

    def read_window(
        self, path: Path, columns: list[str], start: datetime, end: datetime
    ) -> pl.DataFrame:
        """The records from `start` to `end`; it may return more, never fewer."""
        ...


def reader_for(stream: Stream) -> Reader:
    fmt = stream.format
    if fmt == "parquet":
        return ParquetReader(stream)
    if fmt == "toa5":
        return Toa5Reader(stream)
    if fmt == "csv":
        return CsvReader(stream)
    if fmt == "ghg":
        return GhgReader(stream)
    if fmt == "ghg_biomet":
        return GhgBiometReader(stream)
    if fmt == "tob":
        return TobReader(stream)
    raise ValueError(f"unknown stream format {fmt!r}")


def _span_of(df: pl.DataFrame, ts: str) -> tuple[datetime, datetime] | None:
    if df.height == 0:
        return None
    lo, hi = df.select(pl.col(ts).min(), pl.col(ts).max().alias("_hi")).row(0)
    if lo is None:
        return None
    return lo.replace(tzinfo=None), hi.replace(tzinfo=None)


@lru_cache(maxsize=1 << 16)
def _parquet_span(path: str, ts: str, size: int, mtime_ns: int):
    """First and last timestamp of a file, remembered while its size and mtime hold: a
    check asks for every file's span more than once, and so does the next check."""
    row = (
        pl.scan_parquet(path)
        .select(pl.col(ts).min().alias("a"), pl.col(ts).max().alias("b"))
        .collect()
    )
    a, b = row["a"][0], row["b"][0]
    return None if a is None else (a.replace(tzinfo=None), b.replace(tzinfo=None))


class ParquetReader:
    def __init__(self, stream: Stream) -> None:
        self.ts = stream.timestamp.column

    def span(self, path: Path) -> tuple[datetime, datetime] | None:
        if not Path(path).is_file():  # a folder's mtime doesn't follow its files
            return _parquet_span.__wrapped__(str(path), self.ts, 0, 0)
        stat = Path(path).stat()
        return _parquet_span(str(path), self.ts, stat.st_size, stat.st_mtime_ns)

    def _scan(self, path: Path, columns: list[str]) -> pl.LazyFrame:
        lf = pl.scan_parquet(path)
        have = lf.collect_schema().names()
        return lf.select([self.ts] + [c for c in columns if c in have and c != self.ts])

    def read(self, path: Path, columns: list[str]) -> pl.DataFrame:
        return self._scan(path, columns).collect()

    def read_window(
        self, path: Path, columns: list[str], start: datetime, end: datetime
    ) -> pl.DataFrame:
        # Row groups outside the window are skipped by their statistics: a day of a
        # file holding months costs about a day.
        lf = self._scan(path, columns)
        if getattr(lf.collect_schema()[self.ts], "time_zone", None):
            return lf.collect()
        return lf.filter(pl.col(self.ts).is_between(start, end)).collect()


def _records(
    data: bytes,
    names: list[str],
    skip: int,
    delimiter: str,
    nulls: list[str],
    ts: str,
    ts_format: str | None,
    path: Path,
    strict: bool = False,
) -> pl.DataFrame:
    """Delimited records after `skip` lines: whole records only (see the module)."""
    if ts not in names:
        raise ValueError(f"{path}: timestamp column {ts!r} not found in {names}")
    fast = _typed_records(data, names, skip, delimiter, nulls, ts, ts_format)
    if fast is not None:
        return fast
    lines = pl.read_csv(
        data,
        skip_rows=skip,
        has_header=False,
        separator="\x1f",
        quote_char=None,
        schema={"_l": pl.String},
        raise_if_empty=False,
        truncate_ragged_lines=True,
    )
    if lines.height == 0:
        return pl.DataFrame({ts: pl.Series([], dtype=pl.Datetime("us"))})
    n = len(names)
    parts = lines.select(pl.col("_l").str.split(delimiter).alias("_f"))
    ok_count = pl.col("_f").list.len() == n
    fields = parts.filter(ok_count).select(
        [
            pl.col("_f").list.get(i).str.strip_chars().str.strip_chars('"').alias(name)
            for i, name in enumerate(names)
        ]
    )
    bad_count = parts.height - fields.height
    raw = fields.with_columns(
        [pl.when(pl.col(c).is_in(nulls)).then(None).otherwise(pl.col(c)).alias(c) for c in names]
    )
    stamp = (
        pl.col(ts).str.to_datetime(ts_format, strict=False)
        if ts_format
        else pl.col(ts).str.to_datetime(strict=False)
    )
    values = [c for c in names if c != ts]
    numbers = raw.select(pl.col(c).cast(pl.Float64, strict=False) for c in values)
    text = {
        c
        for c in values
        if raw[c].null_count() < raw.height and numbers[c].null_count() == numbers.height
    }
    numeric = [c for c in values if c not in text]
    parsed = raw.select(
        stamp.cast(pl.Datetime("us")).alias(ts),
        *(pl.col(c) if c in text else pl.col(c).cast(pl.Float64, strict=False) for c in values),
    )
    # A field that is present but not a number makes its record malformed (in a
    # column that holds numbers; a text column has none).
    bad = pl.lit(False)
    for c in numeric:
        bad = bad | (raw[c].is_not_null() & parsed[c].is_null())
    bad = bad | parsed[ts].is_null()
    keep = parsed.with_columns(_bad=bad).filter(~pl.col("_bad")).drop("_bad")
    dropped = bad_count + (parsed.height - keep.height)
    if dropped:
        if strict:
            issues = []
            good_index = 0
            for i, fields_ in enumerate(parts["_f"].to_list()):
                if len(fields_) != n:
                    issues.append(
                        ParseIssue(
                            i + 1,
                            None,
                            lines["_l"][i],
                            f"Expected {n} fields, found {len(fields_)}",
                        )
                    )
                    continue
                if parsed[ts][good_index] is None:
                    issues.append(
                        ParseIssue(
                            i + 1,
                            ts,
                            str(raw[ts][good_index]),
                            "Timestamp does not match the configured format",
                        )
                    )
                for c in numeric:
                    if raw[c][good_index] is not None and parsed[c][good_index] is None:
                        issues.append(
                            ParseIssue(
                                i + 1,
                                c,
                                str(raw[c][good_index]),
                                "Not a numeric value or configured missing token",
                            )
                        )
                good_index += 1
            raise MalformedRecords(
                f"{path}: {dropped} malformed record(s); refusing a partial read", tuple(issues)
            )
        warnings.warn(f"{path}: {dropped} malformed record(s) left out", stacklevel=3)
    return _without_error_code(keep, numeric)


def _without_error_code(df: pl.DataFrame, values: list[str]) -> pl.DataFrame:
    """A recorded −9999 (any spelling) is a missing value."""
    return df.with_columns(
        [pl.when(pl.col(c) == -9999.0).then(None).otherwise(pl.col(c)).alias(c) for c in values]
    )


def _typed_records(
    data: bytes,
    names: list[str],
    skip: int,
    delimiter: str,
    nulls: list[str],
    ts: str,
    ts_format: str | None,
) -> pl.DataFrame | None:
    """The records of a well-formed file in one typed read, or None, and the record
    parser decides. Well formed: every line has exactly the header's number of fields
    (the delimiter count proves it, since a long line fails the read and a short one
    lowers the count), every field is a number or a missing-value token, and every
    timestamp parses. A file with a blank line, a quoted delimiter, a NaN or any
    malformed record takes the record parser, which drops and counts the malformed
    records."""
    if ts not in names or len(delimiter.encode()) != 1:
        return None
    at = 0
    for _ in range(skip):
        at = data.find(b"\n", at) + 1
        if at == 0:
            return None
    body = data[at:]
    if not body or body.isspace():
        return None
    if b"\r" in body and body.count(b"\r") != body.count(b"\r\n"):
        return None
    try:
        df = pl.read_csv(
            body,
            has_header=False,
            new_columns=names,
            separator=delimiter,
            quote_char='"',
            schema={n: pl.String if n == ts else pl.Float64 for n in names},
            null_values=nulls,
            raise_if_empty=False,
        )
    except (pl.exceptions.PolarsError, ValueError):
        return None
    if df.height == 0:
        return None
    fields = np.count_nonzero(np.frombuffer(body, np.uint8) == ord(delimiter))
    if fields != (len(names) - 1) * df.height:
        return None
    stamp = pl.col(ts).str.strip_chars().str.to_datetime(ts_format, strict=False)
    out = df.with_columns(stamp.cast(pl.Datetime("us")).alias(ts))
    values = [c for c in names if c != ts]
    # A NaN here came from a token the record parser reads differently (" NAN").
    if out[ts].null_count() or out.select(pl.any_horizontal(pl.col(values).is_nan().any())).item():
        return None
    return _without_error_code(out.select([ts, *values]), values)


def _empty(path: Path, ts: str) -> pl.DataFrame:
    """A file without its header line (an aborted collection): no records."""
    warnings.warn(f"{path}: empty file left out", stacklevel=3)
    return pl.DataFrame({ts: pl.Series([], dtype=pl.Datetime("us"))})


def _dedupe(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for n in names:
        m, k = n, 1
        while m in seen:
            m, k = f"{n}_{k}", k + 1
        seen.add(m)
        out.append(m)
    return out


class _TextReader:
    """A text format with its records parsed once per file and kept for the block."""

    def __init__(self, stream: Stream) -> None:
        self.stream = stream
        self.ts = stream.timestamp.column
        self.nulls = DEFAULT_MISSING + [m for m in stream.missing if m not in DEFAULT_MISSING]
        self._cache: dict[Path, pl.DataFrame] = {}
        self.strict = False

    def _parse(self, path: Path) -> pl.DataFrame:
        raise NotImplementedError

    def preview(self, path: Path, rows: int) -> pl.DataFrame:
        raise NotImplementedError

    def frame(self, path: Path) -> pl.DataFrame:
        if path not in self._cache:
            if len(self._cache) > 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[path] = self._parse(path)
        return self._cache[path]

    def span(self, path: Path) -> tuple[datetime, datetime] | None:
        return _span_of(self.frame(path), self.ts)

    def read_window(
        self, path: Path, columns: list[str], start: datetime, end: datetime
    ) -> pl.DataFrame:
        return self.read(path, columns)  # text is parsed whole, once

    def read(self, path: Path, columns: list[str]) -> pl.DataFrame:
        df = self.frame(path)
        cols = [c for c in columns if c in df.columns and c != self.ts]
        text = [c for c in cols if df.schema[c] == pl.String]
        if text:
            raise ValueError(f"{path}: column(s) {', '.join(text)} hold text, not numbers")
        return df.select([self.ts, *cols])


class Toa5Reader(_TextReader):
    """Campbell Scientific TOA5: an environment line, names, units and processing
    lines, then quoted-timestamp records."""

    def _parse(self, path: Path) -> pl.DataFrame:
        return self._parse_data(path, path.read_bytes())

    def preview(self, path: Path, rows: int) -> pl.DataFrame:
        return self._parse_data(path, _prefix(path, 4 + rows))

    def _parse_data(self, path: Path, data: bytes) -> pl.DataFrame:
        lines = data.split(b"\n", 2)
        if len(lines) < 2 or not lines[1].strip():
            return _empty(path, self.ts)
        names = _dedupe(next(csv.reader([lines[1].decode("utf-8", "replace").strip()])))
        fmt = self.stream.timestamp.format or _TOA5_TS
        return _records(data, names, 4, ",", self.nulls, self.ts, fmt, path, self.strict)


class CsvReader(_TextReader):
    """Delimited text: `header_rows` lines skipped, then a names line (unless
    `has_header` is false: columns are col_1 … col_N)."""

    def _parse(self, path: Path) -> pl.DataFrame:
        return self._parse_data(path, path.read_bytes())

    def preview(self, path: Path, rows: int) -> pl.DataFrame:
        return self._parse_data(
            path, _prefix(path, self.stream.header_rows + int(self.stream.has_header) + rows)
        )

    def _parse_data(self, path: Path, data: bytes) -> pl.DataFrame:
        s = self.stream
        lines = data.split(b"\n", s.header_rows + 2)
        if len(lines) <= s.header_rows or not lines[s.header_rows].strip():
            return _empty(path, self.ts)
        skip = s.header_rows
        if s.has_header:
            head = lines[s.header_rows].decode("utf-8", "replace").strip()
            names = _dedupe([n.strip() for n in next(csv.reader([head], delimiter=s.delimiter))])
            skip += 1
        else:
            first = lines[s.header_rows].decode("utf-8", "replace")
            names = [f"col_{i + 1}" for i in range(len(first.split(s.delimiter)))]
        return _records(
            data,
            names,
            skip,
            s.delimiter,
            self.nulls,
            self.ts,
            s.timestamp.format,
            path,
            self.strict,
        )


def _ghg_member(
    path: Path,
    ts: str,
    nulls: list[str],
    biomet: bool,
    strict: bool = False,
    limit: int | None = None,
) -> pl.DataFrame:
    """One `.data` member of a LI-COR .ghg archive (the high-frequency one, or with
    `biomet` the `-biomet.data` one): tab-separated, a preamble, a DATAH names row and
    DATA records; Date and Time (HH:MM:SS:mmm) make the timestamp, recorded locally."""
    with zipfile.ZipFile(path) as zf:
        members = [
            n for n in zf.namelist() if n.endswith(".data") and n.endswith("-biomet.data") == biomet
        ]
        if len(members) != 1:
            what = "-biomet.data" if biomet else ".data"
            raise ValueError(f"{path}: expected one {what} member, found {len(members)}")
        if limit is None:
            text = zf.read(members[0]).decode("utf-8", "replace")
        else:
            sample: list[bytes] = []
            count = size = 0
            with zf.open(members[0]) as member:
                while line := member.readline((1 << 20) - size + 1):
                    size += len(line)
                    if size > 1 << 20:
                        raise ValueError("Preview exceeds the 1 MiB sample budget")
                    if line.startswith(b"DATAH") or sample:
                        sample.append(line)
                    if line.startswith(b"DATA\t"):
                        count += 1
                        if count >= limit:
                            break
            text = b"".join(sample).decode("utf-8", "replace")
    lines = text.splitlines()
    header = next((i for i, ln in enumerate(lines) if ln.startswith("DATAH")), None)
    if header is None:
        raise ValueError(f"{path}: no DATAH row")
    if strict:
        width = len(lines[header].split("\t"))
        for n, line in enumerate(lines[header + 1 :], start=header + 2):
            if line.startswith("DATA\t") and len(line.split("\t")) != width:
                raise ValueError(f"{path}: malformed record at line {n}; refusing a partial read")
    df = pl.read_csv(
        io.StringIO("\n".join(lines[header:])),
        separator="\t",
        has_header=True,
        null_values=nulls,
        infer_schema_length=0,
        truncate_ragged_lines=True,
    )
    df = df.filter(pl.col("DATAH") == "DATA").drop("DATAH")
    date = next(c for c in df.columns if c.upper() == "DATE")
    time = next(c for c in df.columns if c.upper() == "TIME")
    stamp = (pl.col(date) + " " + pl.col(time).str.replace(r":(\d{3})$", ".$1")).str.to_datetime(
        "%Y-%m-%d %H:%M:%S%.f", strict=False
    )
    values = [c for c in df.columns if c not in (date, time)]
    parsed = df.select(
        stamp.cast(pl.Datetime("us")).alias(ts),
        *(pl.col(c).cast(pl.Float64, strict=False) for c in values),
    )
    if strict:
        if parsed[ts].null_count():
            raise ValueError(f"{path}: malformed timestamp; refusing a partial read")
        if any(df[c].null_count() < parsed[c].null_count() for c in values):
            raise ValueError(f"{path}: malformed numeric value; refusing a partial read")
    out = parsed.filter(pl.col(ts).is_not_null())
    if biomet:
        # Biomet columns are named `TA_1_1_1(C)`: the name without its unit.
        out = out.rename({c: re.sub(r"\s*\([^)]*\)\s*$", "", c) for c in out.columns if c != ts})
    return out


class GhgReader(_TextReader):
    """LI-COR .ghg archives: the high-frequency `.data` member."""

    def _parse(self, path: Path) -> pl.DataFrame:
        return _ghg_member(path, self.ts, self.nulls, biomet=False, strict=self.strict)

    def preview(self, path: Path, rows: int) -> pl.DataFrame:
        return _ghg_member(path, self.ts, self.nulls, biomet=False, strict=True, limit=rows)


class GhgBiometReader(_TextReader):
    """LI-COR .ghg archives: the embedded `-biomet.data` member, its columns named
    without their unit suffix (`TA_1_1_1`)."""

    def _parse(self, path: Path) -> pl.DataFrame:
        return _ghg_member(path, self.ts, self.nulls, biomet=True, strict=self.strict)

    def preview(self, path: Path, rows: int) -> pl.DataFrame:
        return _ghg_member(path, self.ts, self.nulls, biomet=True, strict=True, limit=rows)


class TobReader(_TextReader):
    """Campbell Scientific binary TOB1/TOB2/TOB3, decoded by `tob` (tob-conversor),
    which rejects TOB3 ring-buffer junk frames instead of decoding them."""

    def _parse(self, path: Path) -> pl.DataFrame:
        try:
            from tob import read_tob
        except ImportError as e:  # pragma: no cover - depends on the optional package
            raise RuntimeError(
                "reading TOB binaries needs the `tob` package (tob-conversor)"
            ) from e
        df = read_tob(path, engine="polars", utc=False)
        return self._normalize(df)

    def preview(self, path: Path, rows: int) -> pl.DataFrame:
        from tob import read_tob_chunks

        try:
            batches = read_tob_chunks(path, chunksize=rows, engine="polars", utc=False)
        except TypeError as e:
            raise RuntimeError(
                "Bounded TOB previews require tob-conversor with Polars batches"
            ) from e
        try:
            return self._normalize(next(batches).head(rows))
        except StopIteration as e:
            raise ValueError(f"{path}: no decoded records") from e
        finally:
            batches.close()

    def _normalize(self, df: pl.DataFrame) -> pl.DataFrame:
        if self.ts != "TIMESTAMP" and "TIMESTAMP" in df.columns:
            df = df.rename({"TIMESTAMP": self.ts})
        return df.with_columns(
            pl.col(self.ts).cast(pl.Datetime("us")),
            *(pl.col(c).cast(pl.Float64, strict=False) for c in df.columns if c != self.ts),
        )
