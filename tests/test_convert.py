# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lossless conversion, using the committed reference data."""

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import vortice
from vortice.config.station import Stream

DATA = Path(__file__).parent / "data" / "ci_cs120"


def test_conversion_preserves_every_value_type_name_and_timestamp(tmp_path):
    source = DATA / "hf" / "cs120_2025-01-15.parquet"
    before = source.stat()
    result = vortice.convert_file(source, tmp_path, timezone="America/Sao_Paulo")
    assert result.records == vortice.read_file(source).height
    assert len(result.files) == 1
    assert_frame_equal(
        vortice.read_file(source), vortice.read_file(result.files[0]), check_exact=True
    )
    metadata = pl.read_parquet_metadata(result.files[0])
    assert metadata["vortice.source.sha256"] == result.source_hash
    assert metadata["vortice.timestamp.timezone"] == "America/Sao_Paulo"
    assert (
        json.loads(metadata["vortice.source.columns"])["TIMESTAMP"]
        == "Datetime(time_unit='us', time_zone=None)"
    )
    stamp = result.files[0].stat().st_mtime_ns
    assert vortice.convert_file(source, tmp_path, timezone="America/Sao_Paulo") == result
    assert result.files[0].stat().st_mtime_ns == stamp
    assert source.stat().st_mtime_ns == before.st_mtime_ns


def test_existing_output_with_changed_values_is_refused(tmp_path):
    source = DATA / "hf" / "cs120_2025-01-15.parquet"
    result = vortice.convert_file(source, tmp_path, timezone="UTC")
    target = result.files[0]
    metadata = pl.read_parquet_metadata(target)
    pl.read_parquet(target).head(1).write_parquet(target, metadata=metadata)
    with pytest.raises(AssertionError):
        vortice.convert_file(source, tmp_path, timezone="UTC")


def test_stream_edit_preserves_site_comments_and_refuses_duplicate_ids(tmp_path):
    source = tmp_path / "station.toml"
    source.write_text(
        'schema_version = 1\nkind = "station"\n[site]\nname = "Test" # keep me\n'
        "latitude_deg = -30.0\nlongitude_deg = -53.0\naltitude_m = 80.0\n"
    )
    st = vortice.station.load(source)
    stream = Stream(id="met", format="parquet", files=["met.parquet"], sampling="60 s")
    updated = st.add_streams([stream])
    updated.write(source)
    assert "# keep me" in source.read_text()
    assert vortice.station.load(source).station.streams == [stream]
    with pytest.raises(ValueError, match="distinct"):
        updated.add_streams([stream])


def test_optimized_copies_produce_the_same_flux_tables_as_direct_reading(tmp_path):
    cfg = vortice.load(DATA / "processing.toml")
    source = DATA / "hf/cs120_2025-01-15.parquet"
    converted = vortice.convert_file(source, tmp_path, timezone="UTC")
    stream = cfg.station.streams[0].model_copy(
        update={
            "paths": [],
            "pattern": None,
            "files": [str(f) for f in converted.files],
        }
    )
    managed = replace(cfg, station=cfg.station.model_copy(update={"streams": [stream]}))
    periods = vortice.Periods(start=datetime(2025, 1, 15, 12), end=datetime(2025, 1, 15, 13, 30))
    direct = vortice.run(cfg, periods=periods)
    copied = vortice.run(managed, periods=periods)
    assert direct.summary.periods == copied.summary.periods == 4
    for name in ("fluxes", "periods"):
        assert_frame_equal(direct.tables[name], copied.tables[name], check_exact=True)
