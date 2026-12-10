# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verified, source-traceable Parquet copies of recorded data (UI-M1)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Generator
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

from ..events import CancelToken
from .facts import _stream, inspect, read_facts, read_file, sniff
from .readers import TobReader


@dataclass(frozen=True)
class Conversion:
    """A verified conversion and its original source identity."""

    source_hash: str
    files: tuple[Path, ...]
    records: int


def source_hash(path: Path, cancel: CancelToken | None = None) -> str:
    """SHA-256 of a source file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            if cancel and cancel.cancelled:
                raise RuntimeError("Conversion cancelled while hashing the source")
            digest.update(chunk)
    return digest.hexdigest()


def convert_file(
    path: str | Path,
    output: str | Path,
    *,
    timezone: str,
    table: str = "data",
    cancel: CancelToken | None = None,
) -> Conversion:
    """Copy recorded values to daily Zstandard Parquet, with full provenance.

    ``output`` must be a dedicated conversion directory. Each source hash gets
    its own directory, so overlapping files remain distinct. A repeated conversion
    verifies and reuses existing outputs. Null timestamps remain in an explicit
    undated file; no timestamp is shifted or used to discard records. All columns,
    row order within each day, types and values are verified after serialization.
    A file that changes while being read is refused. TOB conversion holds one
    decoder batch at a time; cancellation is checked between batches/partitions.
    """
    from .. import __version__

    source = Path(path).expanduser().resolve()
    stamp = source.stat()
    digest = source_hash(source, cancel)
    binary = sniff(source) == "tob"

    def frames() -> Generator[pl.DataFrame, None, None]:
        if binary:
            import tob

            reader = TobReader(_stream(source, "tob"))
            try:
                batches = tob.read_tob_chunks(source, engine="polars", chunksize=128_000, utc=False)
            except TypeError:  # compatibility with older optional tob packages
                yield read_file(source, strict=True, table=table)
                return
            yield from (reader._normalize(batch) for batch in batches)
        else:
            yield read_file(source, strict=True, table=table)

    batches = frames()
    try:
        frame = next(batches)
    except StopIteration as e:
        raise ValueError("no decoded records") from e
    info = inspect(source, frame, table=table)
    if not info.records or not info.first:
        raise ValueError("no timestamped data records")
    facts = read_facts(source, table=table)
    metadata = {
        "vortice.source.path": str(source),
        "vortice.source.sha256": digest,
        "vortice.source.format": info.format,
        "vortice.source.table": table,
        "vortice.decoder.version": __version__,
        "vortice.timestamp.column": info.timestamp,
        "vortice.timestamp.timezone": timezone,
        "vortice.timestamp.policy": "as_recorded",
        "vortice.source.columns": json.dumps({n: str(t) for n, t in frame.schema.items()}),
        "vortice.source.facts": json.dumps([asdict(f) for f in facts], ensure_ascii=False),
    }
    if info.format == "tob":
        metadata["vortice.decoder.tob"] = version("tob")
    folder = Path(output) / digest
    if table != "data":
        folder /= table
    folder.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    schema = frame.schema
    count = batch_number = 0
    try:
        while True:
            if frame.schema != schema:
                raise ValueError("Source column types changed between decoder batches")
            if cancel and cancel.cancelled:
                raise RuntimeError("Conversion cancelled between batches")
            # Partition keys stay separate from every recorded source column.
            dates = frame[info.timestamp].dt.date()
            for day in dates.unique(maintain_order=True):
                if cancel and cancel.cancelled:
                    raise RuntimeError("Conversion cancelled between partitions")
                part = frame.filter(dates.is_null() if day is None else dates == day)
                suffix = f"-part={batch_number:06}" if binary else ""
                target = folder / f"day={day if day is not None else 'undated'}{suffix}.parquet"
                if target.exists():
                    existing = pl.read_parquet_metadata(target)
                    if any(existing.get(k) != v for k, v in metadata.items()):
                        raise ValueError(f"output has different provenance: {target}")
                    assert_frame_equal(pl.read_parquet(target), part, check_exact=True)
                else:
                    tmp = target.with_suffix(".parquet.tmp")
                    part.write_parquet(
                        tmp, compression="zstd", row_group_size=128_000, metadata=metadata
                    )
                    assert_frame_equal(pl.read_parquet(tmp), part, check_exact=True)
                    os.replace(tmp, target)
                files.append(target)
            count += frame.height
            batch_number += 1
            try:
                frame = next(batches)
            except StopIteration:
                break
    finally:
        batches.close()
    after = source.stat()
    if (stamp.st_size, stamp.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"source changed while reading: {source}")
    return Conversion(digest, tuple(files), count)
