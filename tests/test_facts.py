# SPDX-License-Identifier: AGPL-3.0-or-later
"""Facts from data files, inspect, and drafts (plan 14, API-7)."""

from __future__ import annotations

import tomllib
import zipfile
from datetime import datetime
from pathlib import Path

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
