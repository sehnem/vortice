# SPDX-License-Identifier: AGPL-3.0-or-later
"""Facts from data files, inspect, and drafts (plan 14, API-7)."""

from __future__ import annotations

import tomllib
import zipfile
from datetime import datetime
from pathlib import Path

import vortice
from vortice.cli import main
from vortice.io.facts import inspect, read_facts, sniff
from vortice.station.draft import from_files, from_ghg

META = """;GHG_METADATA
[Site]
site_name=Test
altitude=12,5
latitude=-30.1
longitude=-53.2

[Timing]
acquisition_frequency=10.0

[Instruments]
instr_1_manufacturer=csi
instr_1_model=csat3_1
instr_1_sn={sonic}
instr_1_height=2,5
instr_1_wformat=uvw
instr_1_wref=spar
instr_1_north_offset=90
instr_2_manufacturer=licor
instr_2_model=li7500a_1
instr_2_sn=75H-1
instr_2_northward_separation=20
instr_2_eastward_separation=1
instr_2_vertical_separation=0
"""


def _ghg(tmp: Path, name: str, sonic: str) -> Path:
    rows = ["DATAH\tDate\tTime\tCO2 (mmol/m^3)\tAux 1 - U (m/s)\tAux 3 - W (m/s)"]
    for i in range(20):
        rows.append(f"DATA\t2024-01-01\t10:00:{i // 10:02d}:{(i % 10) * 100:03d}\t15.{i}\t1.0\t0.1")
    p = tmp / name
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(name.replace(".ghg", ".metadata"), META.format(sonic=sonic))
        z.writestr(name.replace(".ghg", ".data"), "Model:\tLI-7500A\n" + "\n".join(rows))
    return p


def test_ghg_facts_units_and_inspect(tmp_path: Path):
    p = _ghg(tmp_path, "2024-01-01T100000_X.ghg", "1449")
    assert sniff(p) == "ghg"
    f = {x.key: x.value for x in read_facts(p)}
    assert f["site.altitude_m"] == 12.5 and f["instrument.1.height_m"] == 2.5
    assert f["instrument.2.separation_north_m"] == 0.2  # cm in the metadata
    assert f["column.CO2 (mmol/m^3).original_name"] == "CO2 (mmol/m^3)"
    assert f["column.CO2 (mmol/m^3).unit_in"] == "mmol/m^3"
    assert f["column.Aux 1 - U (m/s).unit_in"] == "m/s"
    unit = next(x for x in read_facts(p) if x.key == "column.CO2 (mmol/m^3).unit_in")
    assert unit.source.endswith(":DATAH")
    i = inspect(p)
    assert i.records == 20 and i.step_s == 0.1 and "CO2 (mmol/m^3)" in i.columns


def test_from_ghg_proposes_a_swap(tmp_path: Path):
    a = _ghg(tmp_path, "2024-01-01T100000_X.ghg", "1449")
    b = _ghg(tmp_path, "2024-02-01T100000_X.ghg", "2001")
    prop = from_ghg([b, a])
    assert [e["event"] for e in prop.entries] == ["installation", "swap"]
    assert {u["id"] for u in prop.equipment} == {"csat3-1449", "csat3-2001", "li7500a-75H-1"}
    doc = tomllib.loads(prop.to_toml())
    assert doc["log"][1]["positions"]["sonic"]["unit"] == "csat3-2001"


def test_draft_station_and_cli(tmp_path: Path, capsys):
    a = _ghg(tmp_path, "2024-01-01T100000_X.ghg", "1449")
    doc = tomllib.loads(from_files([a]))
    assert doc["site"]["latitude_deg"] == -30.1 and doc["streams"][0]["sampling"] == "10 Hz"
    var = doc["log"][0]["variables"]
    assert var["co2"]["quantity"] == "molar_density" and var["u"]["role"] == "wind_u"
    out = tmp_path / "station.toml"
    assert main(["station", "new", str(a), "-o", str(out)]) == 0 and out.exists()
    assert main(["inspect", str(a)]) == 0
    assert "step 0.1 s" in capsys.readouterr().out


def test_toa5_header(tmp_path: Path):
    p = tmp_path / "x.dat"
    p.write_text(
        '"TOA5","CS_120","CR3000","1234","CR3000.Std.32","CPU:ec.CR3","5678","ts_data"\n'
        '"TIMESTAMP","RECORD","Ux"\n"TS","RN","m/s"\n"","","Smp"\n'
        '"2024-01-01 10:00:00.1",0,1.5\n'
    )
    f = {x.key: x.value for x in read_facts(p)}
    assert sniff(p) == "toa5" and f["logger.serial"] == "1234" and f["column.Ux.unit_in"] == "m/s"


def test_inspect_parquet_reads_only_the_timestamps(tmp_path: Path, monkeypatch):
    import polars as pl

    p = tmp_path / "x.parquet"
    pl.DataFrame(
        {
            "u": [1.0, 2.0, 3.0, 4.0],
            "TIMESTAMP": [datetime(2024, 1, 1, 0, 0, s) for s in (3, 1, 2, 2)],
            "w": [0.1, 0.2, 0.3, 0.4],
        }
    ).write_parquet(p)
    full = inspect(p, vortice.read_file(p))
    read = pl.read_parquet
    asked: list[list[str]] = []

    def spy(source, **kw):
        asked.append(kw.get("columns"))
        return read(source, **kw)

    monkeypatch.setattr(pl, "read_parquet", spy)
    assert inspect(p) == full
    assert asked == [["TIMESTAMP"]]
    assert full.columns == ("u", "w") and full.records == 4 and full.step_s == 1.0


def test_parquet_units_listed_beside_the_columns(tmp_path: Path):
    import polars as pl

    p = tmp_path / "x.parquet"
    pl.DataFrame({"TIMESTAMP": [datetime(2024, 1, 1)], "CO2": [686.0]}).write_parquet(
        p, metadata={"source_columns": "CO2,Diag", "source_units": "mg/m^3,unitless"}
    )
    units = {f.key: f.value for f in read_facts(p) if f.key.startswith("column.")}
    assert units == {"column.CO2.unit_in": "mg/m^3"}
    p2 = tmp_path / "y.parquet"
    pl.DataFrame({"TIMESTAMP": [datetime(2024, 1, 1)]}).write_parquet(
        p2, metadata={"source_columns": "a,b", "source_units": "m/s"}
    )
    assert not [f for f in read_facts(p2) if f.key.startswith("column.")]


def test_read_file_returns_the_records_as_vortice_reads_them(tmp_path: Path):
    p = tmp_path / "x.dat"
    p.write_text(
        '"TOA5","CS_120","CR3000","1234","CR3000.Std.32","CPU:ec.CR3","5678","ts_data"\n'
        '"TIMESTAMP","RECORD","Ux","Uy"\n"TS","RN","m/s","m/s"\n"","","Smp","Smp"\n'
        '"2024-01-01 10:00:00.1",0,1.5,-0.5\n"2024-01-01 10:00:00.2",1,1.25,"NAN"\n'
    )
    i = vortice.inspect(p)
    assert i.timestamp == "TIMESTAMP" and i.records == 2 and i.step_s == 0.1
    df = vortice.read_file(p)
    assert df.columns[0] == "TIMESTAMP" and df.height == 2
    assert df["Ux"].to_list() == [1.5, 1.25] and df["Uy"].to_list() == [-0.5, None]
    assert vortice.read_file(p, ["Uy"]).columns == ["TIMESTAMP", "Uy"]


def test_read_file_on_parquet_names_its_timestamp_column():
    p = Path(__file__).parent / "data/ci_cs120/hf/cs120_2025-01-15.parquet"
    i = vortice.inspect(p)
    df = vortice.read_file(p, list(i.columns[:2]))
    assert df.columns == [i.timestamp, *i.columns[:2]] and df.height == i.records


def test_from_ghg_into_a_station(tmp_path: Path, capsys):
    from vortice.station.edit import load as load_station

    a = _ghg(tmp_path, "2024-01-01T100000_X.ghg", "1449")
    b = _ghg(tmp_path, "2024-02-01T100000_X.ghg", "2001")
    st = tmp_path / "station.toml"
    st.write_text(from_files([a]).replace("latitude_deg = 0.0", "latitude_deg = -30.1"))
    assert main(["station", "from-ghg", str(a), str(b), "--into", str(st)]) == 0
    assert "1 entries added" in capsys.readouterr().out
    s = load_station(st)
    assert s.state_at(datetime(2024, 3, 1)).positions["sonic"].unit == "csat3-2001"
    assert {e.id for e in s.station.equipment} >= {"csat3-1449", "csat3-2001"}
    assert main(["station", "from-ghg", str(a), str(b), "--into", str(st)]) == 0
    assert "0 entries added" in capsys.readouterr().out


def test_tob3_header_names_the_table_and_the_units(tmp_path: Path):
    p = tmp_path / "x.dat"
    p.write_bytes(
        b'"TOB3","","CR1000X","50885","CR1000X.Std.08.01","CPU:ec.CR1X","44054",'
        b'"2026-02-10 11:03:56"\r\n'
        b'"CS_120","100 MSEC","968","231982912","49712","Sec100Usec","0","1","2"\r\n'
        b'"u","diag","CO2"\r\n"m/s","","mmol/m^3"\r\n"Smp","Smp","Smp"\r\n'
        b'"IEEE4","UINT2","IEEE4"\r\n\x00\x01\xff'
    )
    f = {x.key: x.value for x in read_facts(p)}
    assert sniff(p) == "tob" and f["logger.table"] == "CS_120" and f["logger.serial"] == "50885"
    assert f["column.u.unit_in"] == "m/s" and f["column.CO2.unit_in"] == "mmol/m^3"
    assert "column.diag.unit_in" not in f  # blank: no unit stated


def test_tob1_header_names_the_table_and_the_units(tmp_path: Path):
    p = tmp_path / "x.dat"
    p.write_bytes(
        b'"TOB1","CS_111","CR1000","1234","CR1000.Std.32","CPU:met.CR1","999","met"\r\n'
        b'"SECONDS","NANOSECONDS","RECORD","AirTC_Avg"\r\n"SECONDS","NANOSECONDS","RN","Deg C"\r\n'
        b'"","","","Avg"\r\n"ULONG","ULONG","ULONG","FP2"\r\n'
    )
    f = {x.key: x.value for x in read_facts(p)}
    assert f["logger.table"] == "met" and f["column.AirTC_Avg.unit_in"] == "Deg C"


def test_inspect_takes_the_records_already_read(tmp_path: Path):
    p = tmp_path / "x.dat"
    p.write_text(
        '"TOA5","CS_120","CR3000","1234","CR3000.Std.32","CPU:ec.CR3","5678","ts_data"\n'
        '"TIMESTAMP","RECORD","Ux"\n"TS","RN","m/s"\n"","","Smp"\n'
        '"2024-01-01 10:00:00.1",0,1.5\n"2024-01-01 10:00:00.2",1,1.6\n'
    )
    frame = vortice.read_file(p)
    assert vortice.inspect(p, frame) == vortice.inspect(p)
