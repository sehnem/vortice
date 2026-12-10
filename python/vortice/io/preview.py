# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded stream samples, parsed by the same readers as processing (UI-M1, UP-4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from ..config.station import Stream
from .facts import sniff
from .readers import MalformedRecords, ParseIssue, _prefix, _TextReader, reader_for


@dataclass(frozen=True)
class StreamPreview:
    """A sample and its parse findings; it does not certify the rest of a source."""

    format_actual: str
    frame: pl.DataFrame | None
    raw_lines: tuple[str, ...]
    issues: tuple[ParseIssue, ...]


def confirm_stream(path: Path, stream: Stream) -> str:
    actual = sniff(path)
    expected = "ghg" if stream.format == "ghg_biomet" else stream.format
    if actual != expected:
        raise ValueError(f"Source bytes identify {actual}, but the stream declares {stream.format}")
    return actual


def preview_stream(path: str | Path, stream: Stream, *, rows: int = 20) -> StreamPreview:
    """Parse at most ``rows`` sampled records with an explicit stream definition.

    Format is checked from bytes before dispatch. Text/GHG samples have a 1 MiB
    byte budget; TOB uses the decoder's bounded Polars iterator and Parquet uses
    its row limit. No malformed record is omitted to make a sample succeed.
    Findings identify individual records/columns when the text parser can do so.
    Timestamp values and timezone belief remain separate.
    """
    if not 1 <= rows <= 200:
        raise ValueError("Preview rows must be between 1 and 200")
    p = Path(path)
    actual = confirm_stream(p, stream)
    raw = ()
    if actual in ("csv", "toa5"):
        skip = 4 if actual == "toa5" else stream.header_rows + int(stream.has_header)
        raw = tuple(_prefix(p, skip + rows).decode("utf-8", "replace").splitlines())
    try:
        if actual == "parquet":
            frame = pl.read_parquet(p, n_rows=rows)
            if stream.timestamp.column not in frame.columns:
                raise ValueError(f"Timestamp column {stream.timestamp.column!r} does not exist")
            if not isinstance(frame.schema[stream.timestamp.column], pl.Datetime):
                raise ValueError("The configured Parquet timestamp column is not a datetime")
        else:
            reader = reader_for(stream)
            assert isinstance(reader, _TextReader)
            reader.strict = True
            frame = reader.preview(p, rows)
        if not frame.height:
            raise ValueError("No records in this sample")
        return StreamPreview(actual, frame, raw, ())
    except MalformedRecords as e:
        return StreamPreview(actual, None, raw, e.issues)
    except (ValueError, pl.exceptions.PolarsError) as e:
        return StreamPreview(actual, None, raw, (ParseIssue(0, None, "", str(e)),))
