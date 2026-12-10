# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reader previews on recorded data and explicit stream settings (UI-M1, UP-4)."""

import csv
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import vortice
from vortice.config.station import Stream, TimestampSpec

DATA = Path(__file__).parent / "data/ci_cs120"


def export_csv(tmp_path: Path) -> Path:
    source = DATA / "hf/cs120_2025-01-15.parquet"
    target = tmp_path / "recorded.csv"
    with target.open("w") as f:
        f.write("# Recorded reference data, exported for the reader test\n")
        pl.read_parquet(source).head(30).write_csv(f, separator=";")
    return target


def stream(path: Path) -> Stream:
    return Stream(
        id="hf",
        format="csv",
        files=[str(path)],
        sampling="10 Hz",
        delimiter=";",
        header_rows=1,
        timestamp=TimestampSpec(timezone="UTC-03:00"),
    )


def test_preview_uses_explicit_settings_and_never_reads_the_whole_file(tmp_path, monkeypatch):
    path = export_csv(tmp_path)
    s = stream(path)
    expected = vortice.read_file(path, stream=s, strict=True).head(20)
    original = Path.read_bytes

    def guarded(p):
        assert p != path, "preview tried an eager read"
        return original(p)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    sample = vortice.preview_stream(path, s)
    assert not sample.issues and sample.frame.height == 20
    assert_frame_equal(sample.frame, expected, check_exact=True)
    assert sample.raw_lines[0].startswith("# Recorded")
    assert sample.frame["TIMESTAMP"][0] == expected["TIMESTAMP"][0]


def test_wrong_delimiter_and_column_errors_never_produce_partial_samples(tmp_path):
    path = export_csv(tmp_path)
    s = stream(path)
    bad = s.model_copy(update={"delimiter": ","})
    assert vortice.preview_stream(path, bad).issues
    lines = path.read_text().splitlines()
    row = next(csv.reader([lines[3]], delimiter=";"))
    row[1] = "broken-value"
    lines[3] = ";".join(row)
    path.write_text("\n".join(lines) + "\n")
    sample = vortice.preview_stream(path, s)
    assert sample.frame is None
    assert any(i.record == 2 and i.column == "u" and i.raw == "broken-value" for i in sample.issues)
    with pytest.raises(ValueError, match="malformed"):
        vortice.read_file(path, stream=s, strict=True)


def test_headerless_preview_keeps_the_first_record(tmp_path):
    path = export_csv(tmp_path)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[2:]) + "\n")
    s = stream(path).model_copy(
        update={"header_rows": 0, "has_header": False, "timestamp": TimestampSpec(column="col_1")}
    )
    sample = vortice.preview_stream(path, s)
    assert not sample.issues and sample.frame.height == 20
    assert (
        sample.frame["col_1"][0]
        == pl.read_parquet(DATA / "hf/cs120_2025-01-15.parquet")["TIMESTAMP"][0]
    )


def test_preview_checks_bytes_and_budgets_before_parsing(tmp_path):
    source = DATA / "hf/cs120_2025-01-15.parquet"
    with pytest.raises(ValueError, match="bytes identify parquet"):
        vortice.preview_stream(
            source, Stream(id="bad", format="toa5", files=[str(source)], sampling="10 Hz")
        )
    with pytest.raises(ValueError, match="between 1 and 200"):
        vortice.preview_stream(
            source,
            Stream(id="hf", format="parquet", files=[str(source)], sampling="10 Hz"),
            rows=1000,
        )


def test_update_stream_keeps_comments_logs_and_later_edits(tmp_path):
    path = tmp_path / "station.toml"
    text = (
        (DATA / "station.toml")
        .read_text()
        .replace('sampling = "10 Hz"', 'sampling = "10 Hz" # recorded logger rate')
    )
    path.write_text(text)
    loaded = vortice.station.load(path)
    original = loaded.station
    revised = original.streams[0].model_copy(update={"missing": ["MISSING"]})
    edited = loaded.update_stream(revised)
    assert path.read_text() == text
    edited.write()
    written = vortice.station.load(path).station
    assert written.site == original.site and written.log == original.log
    assert written.streams[0].missing == ["MISSING"]
    assert "# recorded logger rate" in path.read_text()


def test_older_optional_tob_packages_keep_the_existing_eager_paths(tmp_path, monkeypatch):
    tob = pytest.importorskip("tob")
    path = (
        Path(__file__).resolve().parents[3]
        / "warehouse/raw_cache/vortice_fixtures/tob1_cs111/CS_111.dat"
    )
    if not path.exists():
        pytest.skip("real TOB fixture is not installed")
    eager = vortice.read_file(path)
    real = tob.read_tob_chunks

    def legacy(path, *, chunksize=65536, include_record=False, utc=True):
        yield from real(path, chunksize=chunksize, include_record=include_record, utc=utc)

    monkeypatch.setattr(tob, "read_tob_chunks", legacy)
    assert vortice.inspect(path) == vortice.inspect(path, eager)
    s = Stream(id="met", format="tob", files=[str(path)], sampling="60 s")
    with pytest.raises(RuntimeError, match="Polars batches"):
        vortice.preview_stream(path, s)
    result = vortice.convert_file(path, tmp_path, timezone="UTC")
    assert_frame_equal(
        pl.concat([pl.read_parquet(p) for p in result.files]), eager, check_exact=True
    )


def test_cancelled_tob_conversion_keeps_verified_parts_and_resumes(tmp_path, monkeypatch):
    path = (
        Path(__file__).resolve().parents[3]
        / "warehouse/raw_cache/vortice_fixtures/tob1_cs111/CS_111.dat"
    )
    if not path.exists():
        pytest.skip("real TOB fixture is not installed")
    cancel = vortice.CancelToken()
    write = pl.DataFrame.write_parquet

    def stop_after_write(frame, *args, **kwargs):
        result = write(frame, *args, **kwargs)
        cancel.cancel()
        return result

    monkeypatch.setattr(pl.DataFrame, "write_parquet", stop_after_write)
    with pytest.raises(RuntimeError, match="cancelled"):
        vortice.convert_file(path, tmp_path, timezone="UTC", cancel=cancel)
    parts = list(tmp_path.rglob("*.parquet"))
    assert len(parts) == 1
    stamp = parts[0].stat().st_mtime_ns
    monkeypatch.setattr(pl.DataFrame, "write_parquet", write)
    result = vortice.convert_file(path, tmp_path, timezone="UTC")
    assert parts[0].stat().st_mtime_ns == stamp
    assert_frame_equal(
        pl.concat([pl.read_parquet(p) for p in result.files]),
        vortice.read_file(path),
        check_exact=True,
    )


def test_real_tob_summary_preview_and_conversion_match_eager(tmp_path, monkeypatch):
    path = (
        Path(__file__).resolve().parents[3]
        / "warehouse/raw_cache/vortice_fixtures/tob1_cs111/CS_111.dat"
    )
    if not path.exists():
        pytest.skip("real TOB fixture is not installed")
    eager = vortice.read_file(path)
    assert vortice.inspect(path) == vortice.inspect(path, eager)
    s = Stream(id="met", format="tob", files=[str(path)], sampling="60 s")
    sample = vortice.preview_stream(path, s)
    assert_frame_equal(sample.frame, eager.head(20), check_exact=True)
    from vortice.io import convert

    def no_eager(*args, **kwargs):
        raise AssertionError("TOB conversion called the eager reader")

    monkeypatch.setattr(convert, "read_file", no_eager)
    result = vortice.convert_file(path, tmp_path, timezone="UTC")
    assert result.records == eager.height
    assert pl.read_parquet_metadata(result.files[0])["vortice.decoder.tob"] != "unknown"
    assert_frame_equal(
        pl.concat([pl.read_parquet(p) for p in result.files]), eager, check_exact=True
    )
