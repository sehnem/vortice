# SPDX-License-Identifier: AGPL-3.0-or-later
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from vortice.config.loader import load
from vortice.exports import badm, fluxnet

T0 = datetime(2025, 1, 1)


def _run_dir(tmp: Path) -> Path:
    out = tmp / "out"
    out.mkdir()
    n = 3
    pl.DataFrame(
        {
            "period_start": [T0 + timedelta(minutes=30 * i) for i in range(n)],
            "period_end": [T0 + timedelta(minutes=30 * (i + 1)) for i in range(n)],
            "system": ["ec"] * n,
            "co2_flux": [1.5, None, -2.0],
            "qc_co2_flux": [0, 1, 2],
            "ch4_flux": [0.01, 0.02, 0.03],
            "air_temperature": [293.15, 294.15, 295.15],
            "air_pressure": [100000.0, 99000.0, 98000.0],
            "vpd": [1500.0, 1600.0, 1700.0],
            "h": [100.0, 110.0, 120.0],
        }
    ).write_parquet(out / "fluxes.parquet")
    (out / "run.json").write_text(
        json.dumps({"species": {"co2": "co2", "ch4": "ch4"}, "roles": {}})
    )
    return out


def test_fluxnet_names_units_and_missing(tmp_path: Path):
    out = _run_dir(tmp_path)
    (path,) = fluxnet.export(out, "XX-Tst", "HH", tmp_path / "fx")
    assert path.name == "XX-Tst_HH_202501010000_202501010130.csv"
    df = pl.read_csv(path)
    known = fluxnet.fp_variables()
    assert all(c in known for c in df.columns)
    assert df["FC"].to_list() == [1.5, -9999.0, -2.0]
    assert df["FC_SSITC_TEST"].to_list() == [0, 1, 2]
    # Units round trip: back to the native units gives the native values.
    assert [round(x + 273.15, 9) for x in df["TA"]] == [293.15, 294.15, 295.15]
    assert [x * 1000.0 for x in df["PA"]] == [100000.0, 99000.0, 98000.0]
    assert [x / 1000.0 for x in df["FCH4"]] == [0.01, 0.02, 0.03]


def test_badm_rows_are_in_the_vendored_list(tmp_path: Path):
    st = tmp_path / "station.toml"
    st.write_text(
        """schema_version = 1
kind = "station"
[site]
name = "T"
latitude_deg = -30.0
longitude_deg = -53.0
altitude_m = 80.0
timezone = "UTC-03:00"
[[equipment]]
id = "s1"
kind = "sonic"
model = "csat3"
serial = "1234"
[[streams]]
id = "hf"
format = "parquet"
paths = ["."]
sampling = "10 Hz"
[[log]]
at = 2025-01-01T00:00:00
event = "installation"
positions.sonic = { unit = "s1", system = "ec", height_m = 3.0, north_offset_deg = 90.0 }
variables.u = { stream = "hf", column = "u", position = "sonic", role = "wind_u" }
[crops.soybean]
name = "Soybean"
[[plantings]]
id = "soy-2025"
crop = "soybean"
planted = 2025-03-01
harvested = 2025-07-01
heights = [{ at = 2025-05-01, height_m = 0.8 }]
"""
    )
    main, side = badm.export(load(st), "XX-Tst", tmp_path / "b")
    rows = list(csv.DictReader(main.open()))
    groups = badm.badm_list()
    for r in rows:
        g = r["VARIABLE_GROUP"].removeprefix("GRP_")
        assert r["VARIABLE"] in groups[g]["variables"]
    got = {(r["VARIABLE"], r["DATAVALUE"]) for r in rows}
    assert ("UTC_OFFSET", "-3") in got
    assert ("INST_MODEL", "SA-Campbell CSAT-3") in got and ("INST_SN", "1234") in got
    assert ("DM_PLANTING", "Sowing crop seeds") in got and ("DM_AGRICULTURE", "Harvest") in got
    assert ("HEIGHTC", "0.8") in got and ("HEIGHTC_DATE", "202505010000") in got
    assert side.exists()


# The prototype's FLUXNET cases (plan 18, TST-8).


def test_fluxnet_timestamps_conversions_and_other_tables(tmp_path: Path):
    out = _run_dir(tmp_path)
    starts = [T0 + timedelta(minutes=30 * i) for i in range(3)]
    common = {"period_start": starts, "system": ["ec"] * 3}
    pl.DataFrame({**common, "w_stdev": [0.3, 0.4, 0.5]}).write_parquet(out / "statistics.parquet")
    pl.DataFrame({**common, "rg": [800.0, 0.0, None]}).write_parquet(out / "biomet.parquet")
    (out / "run.json").write_text(
        json.dumps({"species": {"co2": "co2", "ch4": "ch4"}, "roles": {"wind_w": "w"}})
    )
    (path,) = fluxnet.export(out, "XX-Tst", "HH", tmp_path / "fx")
    df = pl.read_csv(path)
    assert df.columns[:2] == ["TIMESTAMP_START", "TIMESTAMP_END"]
    assert df["TIMESTAMP_START"].to_list() == [202501010000, 202501010030, 202501010100]
    assert df["TIMESTAMP_END"].to_list() == [202501010030, 202501010100, 202501010130]
    assert df["VPD"].to_list() == [15.0, 16.0, 17.0]  # Pa → hPa
    assert df["W_SIGMA"].to_list() == [0.3, 0.4, 0.5]
    assert df["SW_IN"].to_list() == [800.0, 0.0, -9999.0]


def test_fluxnet_names_are_unique():
    names = [m["fp"] for m in fluxnet.mapping()]
    assert len(names) == len(set(names))
