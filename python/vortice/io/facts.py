# SPDX-License-Identifier: AGPL-3.0-or-later
"""Facts a data file states about its site and instruments (plan 14, API-7; Flux
Suite U15), each with its source, and what a file is (`vortice inspect`).

- GHG archives: the `.metadata` member's site, station, timing, instruments (heights
  in m; separations and tube length in cm, tube diameter in mm, as the metadata
  writes them) and column descriptions;
- TOA5 and TOB1/2/3 files: the header's station name, logger model and serial, OS,
  program and table, and the columns with their units;
- Parquet: the file's key-value metadata and its columns, with the units listed in
  `source_columns`/`source_units`;
- CSV: its columns.
"""

from __future__ import annotations

import configparser
import csv
import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from ..config.station import Stream

_US = timedelta(microseconds=1)


@dataclass(frozen=True)
class Fact:
    key: str
    value: str | float
    source: str


def sniff(path: Path) -> str:
    """The file's format from its bytes: ghg, parquet, toa5, tob or csv."""
    with path.open("rb") as f:
        head = f.read(16)
    if head.startswith(b"PK"):
        return "ghg"
    if head.startswith(b"PAR1"):
        return "parquet"
    text = head.lstrip(b'"').decode("latin-1")
    if text.startswith("TOA5"):
        return "toa5"
    if text.startswith(("TOB1", "TOB2", "TOB3")):
        return "tob"
    return "csv"


def _number(text: str) -> str | float:
    t = text.strip()
    try:
        return float(t.replace(",", "."))
    except ValueError:
        return t


_INSTRUMENT_UNITS = {
    # metadata key -> (fact key, factor to SI)
    "height": ("height_m", 1.0),
    "north_offset": ("north_offset_deg", 1.0),
    "northward_separation": ("separation_north_m", 0.01),
    "eastward_separation": ("separation_east_m", 0.01),
    "vertical_separation": ("separation_vertical_m", 0.01),
    "tube_length": ("tube_length_m", 0.01),
    "tube_diameter": ("tube_diameter_m", 0.001),
    "tube_flowrate": ("tube_flow_rate_lpm", 1.0),
}


def _ghg(path: Path) -> list[Fact]:
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".metadata") and "biomet" not in n]
        if not names:
            return []
        text = zf.read(names[0]).decode("utf-8", "replace")
        data = [n for n in zf.namelist() if n.endswith(".data") and not n.endswith("-biomet.data")]
        preamble = []
        data_columns: list[str] = []
        if data:
            with zf.open(data[0]) as f:
                for raw in f:
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith("DATAH"):
                        data_columns = line.split("\t")[1:]
                        break
                    preamble.append(line)
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    cp.read_string("\n".join(ln for ln in text.splitlines() if not ln.startswith(";")))
    src = f"{path.name}:{names[0]}"
    out: list[Fact] = []
    for name in data_columns:
        source = f"{path.name}:{data[0]}:DATAH"
        out.append(Fact(f"column.{name}.original_name", name, source))
        match = re.match(r"^.*?\s*\(([^)]*)\)\s*$", name)
        if match:
            out.append(Fact(f"column.{name}.unit_in", match[1], source))

    def add(key: str, value, where: str) -> None:
        if value not in ("", None):
            out.append(Fact(key, value, f"{src}[{where}]"))

    site = cp["Site"] if cp.has_section("Site") else {}
    for k, name in (
        ("site_name", "site.name"),
        ("latitude", "site.latitude_deg"),
        ("longitude", "site.longitude_deg"),
        ("altitude", "site.altitude_m"),
        ("canopy_height", "site.canopy_height_m"),
    ):
        if k in site:
            add(name, _number(site[k]), f"Site.{k}")
    st = cp["Station"] if cp.has_section("Station") else {}
    for k, name in (
        ("station_name", "station.name"),
        ("logger_id", "logger.id"),
        ("logger_sw_version", "logger.firmware"),
    ):
        if k in st:
            add(name, st[k].strip(), f"Station.{k}")
    for line in preamble:
        key, _, value = line.partition(":")
        if key.strip().lower() == "timezone" and value.strip():
            out.append(Fact("stream.timezone", value.strip(), f"{path.name}:{data[0]} preamble"))
    tm = cp["Timing"] if cp.has_section("Timing") else {}
    if "acquisition_frequency" in tm:
        add("stream.sampling_hz", _number(tm["acquisition_frequency"]), "Timing")
    if "file_duration" in tm:
        add("stream.file_duration_min", _number(tm["file_duration"]), "Timing")
    ins = cp["Instruments"] if cp.has_section("Instruments") else {}
    for key, raw in ins.items():
        if not key.startswith("instr_"):
            continue
        n, _, field = key[len("instr_") :].partition("_")
        if field in _INSTRUMENT_UNITS:
            name, factor = _INSTRUMENT_UNITS[field]
            value = _number(raw)
            if isinstance(value, float):
                add(f"instrument.{n}.{name}", value * factor, f"Instruments.{key}")
        elif field in ("manufacturer", "model", "sn", "sw_version", "wformat", "wref", "id"):
            name = {"sn": "serial", "sw_version": "firmware", "wformat": "wind_format"}.get(
                field, "axis_reference" if field == "wref" else field
            )
            add(f"instrument.{n}.{name}", raw.strip(), f"Instruments.{key}")
    fd = cp["FileDescription"] if cp.has_section("FileDescription") else {}
    for key, raw in fd.items():
        if key.startswith("col_") and key.endswith(("_variable", "_instrument", "_unit_in")):
            n, _, field = key[len("col_") :].partition("_")
            add(f"column.{n}.{field}", raw.strip(), f"FileDescription.{key}")
    return out


def _campbell(path: Path) -> list[Fact]:
    # TOA5 and TOB1: environment, names, units. TOB2 and TOB3 put a table line (its name
    # first) after the environment, whose last field is then the table's creation time.
    # The header lines are text even in the binary formats.
    with path.open("rb") as f:
        lines = [f.readline() for _ in range(4)]
    rows = [next(csv.reader([ln.decode("latin-1").strip()]), []) for ln in lines]
    head = rows[0]
    src = f"{path.name}:header"
    out: list[Fact] = [Fact("file.format", head[0], src)] if head else []
    names = ("station.name", "logger.model", "logger.serial", "logger.os", "logger.program")
    for i, name in enumerate(names, start=1):
        if i < len(head) and head[i]:
            out.append(Fact(name, head[i], src))
    framed = bool(head) and head[0] in ("TOB2", "TOB3")
    if framed and rows[1]:
        out.append(Fact("logger.table", rows[1][0], src))
    elif head and not framed:
        out.append(Fact("logger.table", head[-1], src))
    at = 2 if framed else 1
    for col, unit in zip(rows[at], rows[at + 1], strict=False):
        if unit:  # a unit the file leaves blank is not a fact
            out.append(Fact(f"column.{col}.unit_in", unit, f"{path.name}:units row"))
    return out


def _parquet(path: Path) -> list[Fact]:
    meta = pl.read_parquet_metadata(path)
    original = json.loads(meta.get("vortice.source.facts", "[]"))
    facts = [Fact(**f) for f in original]
    stated = {f.key for f in facts}
    # Archives converted from logger files list the columns and their units apart.
    columns = meta.get("source_columns", "").split(",")
    units = meta.get("source_units", "").split(",")
    if len(columns) == len(units):
        facts += [
            Fact(f"column.{c}.unit_in", u, f"{path.name}: source_units")
            for c, u in zip(columns, units, strict=True)
            if c and u not in ("", "unitless") and f"column.{c}.unit_in" not in stated
        ]
    return facts + [
        Fact(f"parquet.{k}", v[:2000], path.name)
        for k, v in meta.items()
        if not k.startswith("ARROW:") and k != "pandas"
    ]


def read_facts(path: str | Path, *, table: str = "data") -> list[Fact]:
    """The site and instrument facts the file states, each with its source."""
    p = Path(path)
    kind = sniff(p)
    if kind == "ghg":
        if table == "biomet":
            with zipfile.ZipFile(p) as zf:
                member = next(n for n in zf.namelist() if n.endswith("-biomet.data"))
                with zf.open(member) as f:
                    header = next(line.decode("utf-8") for line in f if line.startswith(b"DATAH"))
            facts = []
            for name in header.rstrip("\r\n").split("\t")[1:]:
                match = re.match(r"^(.*?)\s*\(([^)]*)\)\s*$", name)
                col = match[1].rstrip() if match else name
                src = f"{p.name}:{member}:DATAH"
                facts.append(Fact(f"column.{col}.original_name", name, src))
                if match:
                    facts.append(Fact(f"column.{col}.unit_in", match[2], src))
            return facts
        return _ghg(p)
    if kind in ("toa5", "tob"):
        return _campbell(p)
    if kind == "parquet":
        return _parquet(p)
    return []


@dataclass(frozen=True)
class Inspection:
    path: Path
    format: str
    columns: tuple[str, ...]
    first: datetime | None
    last: datetime | None
    step_s: float | None
    records: int
    timestamp: str = "TIMESTAMP"  # the column holding the timestamps


def _stream(path: Path, kind: str):
    from ..config.station import Stream, TimestampSpec

    column = "TIMESTAMP"
    if kind == "parquet":
        schema = pl.read_parquet_schema(path)
        column = next(
            (n for n, t in schema.items() if isinstance(t, pl.Datetime)), next(iter(schema))
        )
    elif kind == "csv":
        with path.open(encoding="latin-1") as f:
            column = next(csv.reader([f.readline()]))[0]
    formats: dict[str, Literal["parquet", "toa5", "csv", "ghg", "ghg_biomet", "tob"]] = {
        "ghg": "ghg",
        "ghg_biomet": "ghg_biomet",
        "parquet": "parquet",
        "toa5": "toa5",
        "tob": "tob",
    }
    return Stream(
        id="inspect",
        format=formats.get(kind, "csv"),
        files=[str(path)],
        sampling="1 s",
        timestamp=TimestampSpec(column=column),
    )


def _read(
    p: Path,
    columns: list[str] | None,
    strict: bool = False,
    table: str = "data",
    stream: Stream | None = None,
) -> tuple[pl.DataFrame, str, str]:
    from .readers import _TextReader, reader_for

    kind = sniff(p)
    if table != "data":
        if table != "biomet" or kind != "ghg":
            raise ValueError(f"{p}: table {table!r} is not available")
        kind = "ghg_biomet"
    if stream is None:
        stream = _stream(p, kind)
    else:
        from .preview import confirm_stream

        confirm_stream(p, stream)
        kind = stream.format
    reader = reader_for(stream)
    if isinstance(reader, _TextReader):
        reader.strict = strict
    if columns is None and isinstance(reader, _TextReader):
        df = reader.frame(p)  # every column, text columns included
    else:
        df = reader.read(p, _all_columns(p, kind, reader) if columns is None else columns)
    return df, kind, stream.timestamp.column


def read_file(
    path: str | Path,
    columns: list[str] | None = None,
    *,
    strict: bool = False,
    table: str = "data",
    stream: Stream | None = None,
) -> pl.DataFrame:
    """A file's records as vortice reads them: the format sniffed from its bytes, the
    readers' default settings, the timestamp column first, values as recorded.
    `columns` selects columns (the timestamp is always included); unset: all.
    `strict` refuses malformed text records rather than warning and omitting them.
    `table="biomet"` selects the embedded LI-COR biomet table.
    `stream` applies its explicit timestamp, delimiter, header and missing-token settings.
    """
    return _read(Path(path), columns, strict, table, stream)[0]


def inspect(
    path: str | Path,
    frame: pl.DataFrame | None = None,
    *,
    strict: bool = False,
    table: str = "data",
    stream: Stream | None = None,
) -> Inspection:
    """The sniffed format, the columns, the time span and the modal timestamp step.
    `frame`: the file's records as `read_file(path)` returned them, so a caller that
    already holds them does not read the file twice."""
    p = Path(path)
    if frame is None and table == "data" and sniff(p) == "tob":
        bounded = _inspect_tob(p, stream)
        if bounded is not None:
            return bounded
    if frame is None and table == "data" and sniff(p) == "parquet":
        return _inspect_parquet(p, stream)
    if frame is None:
        df, kind, ts = _read(p, None, strict, table, stream)
    else:
        kind = sniff(p)
        if table == "biomet" and kind == "ghg":
            kind = "ghg_biomet"
        if stream is not None:
            from .preview import confirm_stream

            confirm_stream(p, stream)
            kind = stream.format
        df, ts = frame, (stream or _stream(p, kind)).timestamp.column
    first, last, step = _times(df[ts]) if ts in df.columns else (None, None, None)
    return Inspection(
        p, kind, tuple(c for c in df.columns if c != ts), first, last, step, df.height, ts
    )


def _times(stamps: pl.Series) -> tuple[datetime | None, datetime | None, float | None]:
    """First and last timestamp, and the most frequent step between them (seconds)."""
    first = last = step = None
    us = stamps.drop_nulls().sort().dt.epoch("us").to_numpy()
    if us.size:
        first = datetime(1970, 1, 1) + (us[0] * _US)
        last = datetime(1970, 1, 1) + (us[-1] * _US)
    if us.size > 1:
        values, counts = np.unique(np.diff(us), return_counts=True)
        step = float(values[np.argmax(counts)]) / 1e6
    return first, last, step


def _inspect_parquet(path: Path, stream: Stream | None) -> Inspection:
    """The summary from the schema and the timestamp column alone: the other columns
    of a file of tens of millions of records are not decoded."""
    configured = stream or _stream(path, "parquet")
    if stream is not None:
        from .preview import confirm_stream

        confirm_stream(path, configured)
    ts = configured.timestamp.column
    stamps = pl.read_parquet(path, columns=[ts])[ts]
    columns = tuple(c for c in pl.read_parquet_schema(path) if c != ts)
    return Inspection(path, "parquet", columns, *_times(stamps), stamps.len(), ts)


def _inspect_tob(path: Path, stream: Stream | None) -> Inspection | None:
    """Exact batch summary, using a disk-backed sort when timestamps are unordered."""
    from tob import read_tob_chunks

    from .preview import confirm_stream
    from .readers import TobReader

    configured = stream or _stream(path, "tob")
    confirm_stream(path, configured)
    reader = TobReader(configured)
    counts: Counter[int] = Counter()
    first = last = previous = None
    columns: tuple[str, ...] = ()
    records = 0
    needs_sort = False
    try:
        batches = read_tob_chunks(path, engine="polars", chunksize=128_000, utc=False)
    except TypeError:  # older optional tob packages retain the eager inspection path
        return None
    try:
        for batch in batches:
            frame = reader._normalize(batch)
            if not columns:
                columns = tuple(c for c in frame.columns if c != reader.ts)
            records += frame.height
            us = frame[reader.ts].drop_nulls().dt.epoch("us").to_numpy()
            if not us.size:
                continue
            diffs = np.diff(us)
            if (diffs < 0).any() or (previous is not None and us[0] < previous):
                needs_sort = True
                break
            if previous is not None:
                counts[int(us[0] - previous)] += 1
            values, frequency = np.unique(diffs, return_counts=True)
            counts.update({int(v): int(n) for v, n in zip(values, frequency, strict=True)})
            if len(counts) > 10_000:
                needs_sort = True
                break
            if first is None:
                first = int(us[0])
            last = previous = int(us[-1])
    finally:
        batches.close()
    if needs_sort:
        del batch, frame, us, diffs
        return _inspect_tob_sorted(path, configured)
    if not records:
        return None
    step = max(counts, key=lambda v: (counts[v], -v)) / 1e6 if counts else None
    epoch = datetime(1970, 1, 1)
    return Inspection(
        path,
        "tob",
        columns,
        epoch + first * _US if first is not None else None,
        epoch + last * _US if last is not None else None,
        step,
        records,
        reader.ts,
    )


def _inspect_tob_sorted(path: Path, configured: Stream) -> Inspection:
    from tob import read_tob_chunks

    from ._timestamp_sort import sorted_steps
    from .readers import TobReader

    reader = TobReader(configured)
    columns: tuple[str, ...] = ()
    records = 0

    def timestamps():
        nonlocal columns, records
        batches = read_tob_chunks(path, engine="polars", chunksize=128_000, utc=False)
        try:
            for batch in batches:
                frame = reader._normalize(batch)
                if not columns:
                    columns = tuple(c for c in frame.columns if c != reader.ts)
                records += frame.height
                yield frame[reader.ts].drop_nulls().dt.epoch("us").to_numpy()
        finally:
            batches.close()

    first, last, counts = sorted_steps(timestamps())
    step = max(counts, key=lambda v: (counts[v], -v)) / 1e6 if counts else None
    epoch = datetime(1970, 1, 1)
    return Inspection(
        path,
        "tob",
        columns,
        epoch + first * _US if first is not None else None,
        epoch + last * _US if last is not None else None,
        step,
        records,
        reader.ts,
    )


def file_tables(path: str | Path) -> tuple[str, ...]:
    """The recorded tables of a file, including LI-COR's optional biomet table."""
    p = Path(path)
    if sniff(p) == "ghg":
        with zipfile.ZipFile(p) as zf:
            if any(n.endswith("-biomet.data") for n in zf.namelist()):
                return ("data", "biomet")
    return ("data",)


def _all_columns(path: Path, kind: str, reader) -> list[str]:
    if kind == "parquet":
        return list(pl.read_parquet_schema(path))
    if hasattr(reader, "frame"):
        return list(reader.frame(path).columns)
    return []


__all__ = ["Fact", "Inspection", "inspect", "read_facts", "read_file", "sniff"]
