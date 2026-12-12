# SPDX-License-Identifier: AGPL-3.0-or-later
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from vortice.config.station import Stream, TimestampSpec
from vortice.io.readers import CsvReader, GhgReader, ParquetReader, Toa5Reader, reader_for
from vortice.io.stream import StreamSource

TOA5 = """"TOA5","x","CR1000","1","os","prog","1","t"
"TIMESTAMP","a","b"
"TS","",""
"","Smp","Smp"
"2025-01-01 00:00:00.1",1.5,2
"2025-01-01 00:00:00.2",NAN,-9999
"2025-01-01 00:00:00.3",oops,3
"2025-01-01 00:00:00.4",4.25
"2025-01-01 00:00:00.5",5,6
"""


def test_toa5_keeps_whole_records_only(tmp_path: Path):
    p = tmp_path / "t.dat"
    p.write_text(TOA5)
    r = Toa5Reader(Stream(id="hf", format="toa5", paths=[str(tmp_path)], sampling="10 Hz"))
    with pytest.warns(UserWarning, match="2 malformed"):
        df = r.read(p, ["a", "b"])
    assert df["a"].to_list() == [1.5, None, 5.0]
    assert df["b"].to_list() == [2.0, None, 6.0]  # -9999 is a missing value


def test_headerless_csv_names_columns_by_position(tmp_path: Path):
    p = tmp_path / "x.csv"
    p.write_text("2025-01-01T00:00:00,1,2\n2025-01-01T00:00:01,3,4\n")
    s = Stream(
        id="hf",
        format="csv",
        paths=[str(tmp_path)],
        sampling="1 Hz",
        has_header=False,
        timestamp={"column": "col_1"},
    )
    df = CsvReader(s).read(p, ["col_2", "col_3"])
    assert df.columns == ["col_1", "col_2", "col_3"]
    assert df["col_3"].to_list() == [2.0, 4.0]


# The one-read path for well-formed files must give exactly what the record parser
# gives, and stand aside for everything else. Each body follows the TOA5 header.
_HEAD = b'"TOA5","x"\n"TIMESTAMP","a","b"\n"","",""\n"","",""\n'
_BODIES = {
    "well formed": (b'"2025-01-01 00:00:00",1,2\n"2025-01-01 00:00:00.1",3.5e1,-9999\n', True),
    "crlf": (b'"2025-01-01 00:00:00",1,2\r\n"2025-01-01 00:00:01",3,4\r\n', True),
    "no final newline": (b'"2025-01-01 00:00:00",1,2', True),
    "empty field": (b'"2025-01-01 00:00:00",,2\n', True),
    "quoted tokens": (
        b'"2025-01-01 00:00:00","NAN","-9999.0"\n"2025-01-01 00:00:01","1.25",2\n',
        True,
    ),
    "number spellings": (b'"2025-01-01 00:00:00",+1,.5\n"2025-01-01 00:00:01",5.,-0\n', True),
    "infinities": (b'"2025-01-01 00:00:00",inf,Infinity\n', True),
    "extremes": (b'"2025-01-01 00:00:00",4.9e-324,2.2250738585072011e-308\n', True),
    "blank line": (b'"2025-01-01 00:00:00",1,2\n\n"2025-01-01 00:00:01",3,4\n', False),
    "short record": (b'"2025-01-01 00:00:00",1,2\n"2025-01-01 00:00:01",3\n', False),
    "long record": (b'"2025-01-01 00:00:00",1,2\n"2025-01-01 00:00:01",3,4,5\n', False),
    "lone cr": (b'"2025-01-01 00:00:00",1,2\r"2025-01-01 00:00:01",3,4\n', False),
    "padded token": (b'"2025-01-01 00:00:00", NAN,2\n', False),
    "padded number": (b'"2025-01-01 00:00:00", 1,2 \n', False),
    # A non-number in a column that holds numbers (one with none is a text column).
    "text": (b'"2025-01-01 00:00:00",abc,2\n"2025-01-01 00:00:01",1,2\n', False),
    "hex": (b'"2025-01-01 00:00:00",0x10,2\n"2025-01-01 00:00:01",1,2\n', False),
    "bad timestamp": (b'"2025-01-01 00:00:00",1,2\n"garbage",1,2\n', False),
    "quoted delimiter": (b'"2025-01-01 00:00:00","1,5",2\n', False),
    "trailing blank lines": (b'"2025-01-01 00:00:00",1,2\n\n\n', False),
    "header only": (b"", False),
    # The prototype's record-parser cases.
    "final cr": (b'"2022-01-01 00:00:00.1",1,2\r\n"2022-01-01 00:00:09",3,4\r', None),
    "double cr": (b'"2022-01-01 00:00:00.1",1,2\r\r\n"2022-01-01 00:00:02",3,4\r\n', None),
    "no comma": (b'"2022-01-01 00:00:00.1"\r\n"2022-01-01 00:00:00.2"\r\n', None),
    "out of order": (
        b'"2022-01-01 00:00:09",1,2\r\n"2021-12-31 23:00:00",3,4\r\n"2022-01-01 00:00:10",5,6\r\n',
        None,
    ),
    "seven digit fraction": (b'"2022-01-01 00:00:00.1234567",1,2\r\n', None),
    "invalid date": (b'"2023-02-29 00:00:00",1,2\r\n"2023-03-01 00:00:00",3,4\r\n', None),
    "spliced value": (
        b'"2022-01-01 00:00:00",764.2938.67871,2\r\n"2022-01-01 00:00:01",3,4,5\r\n'
        b'"2022-01-01 00:00:02",5,6\r\n',
        False,
    ),
    "tokens and edges": (
        b'"2022-01-01 00:00:00","NAN",-9999\r\n"2022-01-01 00:00:01",nan,1e400\r\n'
        b'"2022-01-01 00:00:02",-0,4.9e-324\r\n'
        b'"2022-01-01 00:00:03","",123456789012345678901234567890\r\n'
        b'"2022-01-01 00:00:04",-INF,"12.5"\r\n"2022-01-01 00:00:05",NaN,inf\r\n',
        None,
    ),
}


@pytest.mark.parametrize("case", list(_BODIES))
def test_typed_read_is_the_record_parser_or_stands_aside(case: str, monkeypatch):
    import warnings

    import numpy as np

    from vortice.io import readers

    body, typed = _BODIES[case]
    args = (_HEAD + body, ["TIMESTAMP", "a", "b"], 4, ",", readers.DEFAULT_MISSING)
    ts = ("TIMESTAMP", readers._TOA5_TS)
    if typed is not None:
        assert (readers._typed_records(*args, *ts) is not None) is typed
    with warnings.catch_warnings(record=True) as w_fast:
        warnings.simplefilter("always")
        fast = readers._records(*args, *ts, Path(case))
    monkeypatch.setattr(readers, "_typed_records", lambda *a: None)
    with warnings.catch_warnings(record=True) as w_slow:
        warnings.simplefilter("always")
        slow = readers._records(*args, *ts, Path(case))
    assert len(w_fast) == len(w_slow)
    assert fast.schema == slow.schema and fast.height == slow.height
    assert fast["TIMESTAMP"].equals(slow["TIMESTAMP"])
    for c in slow.columns[1:]:
        assert fast[c].is_null().to_list() == slow[c].is_null().to_list()
        bits = [s[c].fill_null(0.0).to_numpy().view(np.int64) for s in (fast, slow)]
        assert (bits[0] == bits[1]).all()


# The prototype's TOA5 cases (plan 18, TST-7).

_HEADER = '"TOA5","","test","0","test","test","0","test"\n"TIMESTAMP","H"\n"TS","W/m^2"\n"","Smp"\n'


def _toa5(tmp_path: Path, name: str, body: str | None) -> tuple[Toa5Reader, Path]:
    p = tmp_path / name
    p.write_text("" if body is None else _HEADER + body)
    return Toa5Reader(Stream(id="hf", format="toa5", paths=[str(tmp_path)], sampling="10 Hz")), p


def test_every_fraction_width_is_read(tmp_path: Path):
    """Loggers print the shortest fraction: "…:00.1", whole seconds bare, "…:01.25"."""
    body = (
        '"2022-01-01 00:00:00.1",1\n"2022-01-01 00:00:01",2\n'
        '"2022-01-01 00:00:01.25",3\n"2022-01-01 00:00:02.100",4\n'
    )
    r, p = _toa5(tmp_path, "a.dat", body)
    assert r.read(p, ["H"])["TIMESTAMP"].to_list() == [
        datetime(2022, 1, 1, 0, 0, 0, 100000),
        datetime(2022, 1, 1, 0, 0, 1),
        datetime(2022, 1, 1, 0, 0, 1, 250000),
        datetime(2022, 1, 1, 0, 0, 2, 100000),
    ]
    assert r.span(p) == (
        datetime(2022, 1, 1, 0, 0, 0, 100000),
        datetime(2022, 1, 1, 0, 0, 2, 100000),
    )


def test_spliced_truncated_and_long_records_are_left_out(tmp_path: Path):
    """A logger power cut leaves truncated records with spliced values."""
    body = (
        '"2022-01-01 00:00:00.1",1\n'
        '"2022-01-01 00:00:00.2",764.2938.67871\n'
        '"2022-01-01 00:00:00.3"\n'
        '"2022-01-01 00:00:00.4",4,5\n'
        '"2022-01-01 00:00:00.5","NAN"\n'
        '"2022-01-01 00:00:00.6",6\n'
    )
    r, p = _toa5(tmp_path, "a.dat", body)
    with pytest.warns(UserWarning, match="3 malformed"):
        assert r.read(p, ["H"])["H"].to_list() == [1.0, None, 6.0]


def test_a_text_column_keeps_its_records_and_is_not_a_variable(tmp_path: Path):
    """A label or status column (no field a number) is text: the records stay; a
    column that holds numbers still loses its malformed records."""
    p = tmp_path / "a.dat"
    p.write_text(
        '"TOA5","","test","0","test","test","0","test"\n'
        '"TIMESTAMP","H","Status"\n"TS","W/m^2",""\n"","Smp","Smp"\n'
        '"2022-01-01 00:00:00.1",1,"ok"\n'
        '"2022-01-01 00:00:00.2",2.2.2,"ok"\n'
        '"2022-01-01 00:00:00.3",3,"NAN"\n'
        '"2022-01-01 00:00:00.4",4,"low battery"\n'
    )
    r = Toa5Reader(Stream(id="hf", format="toa5", paths=[str(tmp_path)], sampling="10 Hz"))
    with pytest.warns(UserWarning, match="1 malformed"):
        frame = r.frame(p)
    assert frame["H"].to_list() == [1.0, 3.0, 4.0]
    assert frame["Status"].to_list() == ["ok", None, "low battery"]
    assert r.read(p, ["H"])["H"].to_list() == [1.0, 3.0, 4.0]
    with pytest.raises(ValueError, match="Status hold text, not numbers"):
        r.read(p, ["H", "Status"])


def test_a_csv_text_column_is_kept(tmp_path: Path):
    r, p = _csv(
        tmp_path, ["TIMESTAMP,u,mode", "2026-01-01 00:00:00,1.0,A", "2026-01-01 00:00:01,1.1,B"]
    )
    assert r.frame(p)["mode"].to_list() == ["A", "B"]
    assert r.read(p, ["u"])["u"].to_list() == [1.0, 1.1]


@pytest.mark.parametrize("body", [None, ""])
def test_empty_and_header_only_files_have_no_records(tmp_path: Path, body: str | None):
    """An aborted collection leaves empty files: no records, never an error."""
    r, p = _toa5(tmp_path, "a.dat", body)
    if body is None:
        with pytest.warns(UserWarning, match="empty file"):
            assert r.span(p) is None
    else:
        assert r.span(p) is None
    assert r.read(p, ["H"]).height == 0


def test_an_empty_csv_file_has_no_records(tmp_path: Path):
    p = tmp_path / "x.csv"
    p.write_text("")
    s = Stream(
        id="hf", format="csv", paths=[str(tmp_path)], sampling="1 Hz", timestamp={"column": "t"}
    )
    with pytest.warns(UserWarning, match="empty file"):
        assert CsvReader(s).span(p) is None


# The prototype's delimited-text and Parquet cases (plan 18, TST-7).


def _csv(tmp_path: Path, lines: list[str], **stream) -> tuple[CsvReader, Path]:
    p = tmp_path / "a.csv"
    p.write_text("\n".join(lines) + "\n")
    s = {"timestamp": {"column": "TIMESTAMP"}, **stream}
    return CsvReader(Stream(id="hf", format="csv", paths=[str(tmp_path)], sampling="1 Hz", **s)), p


def test_csv_columns_and_types(tmp_path: Path):
    r, p = _csv(
        tmp_path,
        ["TIMESTAMP,u,v,w", "2026-01-01 00:00:00,1.0,2.0,3.0", "2026-01-01 00:00:01,1.1,2.1,3.1"],
    )
    df = r.read(p, ["u", "v", "w"])
    assert df.columns == ["TIMESTAMP", "u", "v", "w"]
    assert df["u"].to_list() == [1.0, 1.1] and df.schema["TIMESTAMP"] == pl.Datetime("us")


def test_csv_header_rows_are_skipped(tmp_path: Path):
    lines = ["some logger banner", "firmware v1.2.3", "TIMESTAMP,u", "2026-01-01 00:00:00,1.0"]
    r, p = _csv(tmp_path, lines, header_rows=2)
    assert r.read(p, ["u"])["u"].to_list() == [1.0]


def test_csv_missing_value_tokens(tmp_path: Path):
    lines = ["TIMESTAMP,u,v", "2026-01-01 00:00:00,-9999.0,NAN", "2026-01-01 00:00:01,1.0,2.0"]
    r, p = _csv(tmp_path, lines)
    df = r.read(p, ["u", "v"])
    assert df["u"].to_list() == [None, 1.0] and df["v"].to_list() == [None, 2.0]


def test_csv_delimiter(tmp_path: Path):
    r, p = _csv(tmp_path, ["TIMESTAMP;u;v", "2026-01-01 00:00:00;1.0;2.0"], delimiter=";")
    assert r.read(p, ["u", "v"]).columns == ["TIMESTAMP", "u", "v"]


def test_csv_timestamp_format(tmp_path: Path):
    lines = ["TIMESTAMP,u", "01/02/2026 03:04:05,1.0"]
    r, p = _csv(tmp_path, lines, timestamp={"column": "TIMESTAMP", "format": "%d/%m/%Y %H:%M:%S"})
    assert r.read(p, ["u"])["TIMESTAMP"].to_list() == [datetime(2026, 2, 1, 3, 4, 5)]


def test_csv_without_the_timestamp_column_is_an_error(tmp_path: Path):
    r, p = _csv(tmp_path, ["not_time,u", "2026-01-01 00:00:00,1.0"])
    with pytest.raises(ValueError, match="timestamp column 'TIMESTAMP' not found"):
        r.read(p, ["u"])


def test_csv_timestamp_column_keeps_its_name(tmp_path: Path):
    r, p = _csv(tmp_path, ["MyTime,u", "2026-01-01 00:00:00,1.0"], timestamp={"column": "MyTime"})
    df = r.read(p, ["u"])
    assert df.columns == ["MyTime", "u"] and df.schema["MyTime"] == pl.Datetime("us")


def test_a_column_the_file_lacks_is_left_out(tmp_path: Path):
    """Files of one stream may differ in their other columns; the period assembly fills
    a column a file lacks as missing."""
    r, p = _csv(tmp_path, ["TIMESTAMP,u", "2026-01-01 00:00:01,3.0"])
    assert r.read(p, ["u", "v"]).columns == ["TIMESTAMP", "u"]
    q = tmp_path / "a.parquet"
    pl.DataFrame({"TIMESTAMP": [datetime(2026, 1, 1)], "u": [1.0]}).write_parquet(q)
    pr = ParquetReader(Stream(id="hf", format="parquet", paths=[str(tmp_path)], sampling="1 Hz"))
    df = pr.read(q, ["u", "extra"])
    assert df.columns == ["TIMESTAMP", "u"] and df["u"].to_list() == [1.0]
    assert pr.span(q) == (datetime(2026, 1, 1), datetime(2026, 1, 1))


def test_csv_malformed_records_are_left_out(tmp_path: Path):
    lines = [
        "TIMESTAMP,u,v",
        "2026-01-01 00:00:00,1.0,2.0",
        "2026-01-01 00:00:01,764.2938.67871,2.1",
        "2026-01-01 00:00:02",
        "2026-01-01 00:00:03,1.3,2.3,9.9",
        "2026-01-01 00:00:04,,NAN",
        "2026-01-01 00:00:05,1.5,2.5",
    ]
    r, p = _csv(tmp_path, lines)
    with pytest.warns(UserWarning, match="3 malformed"):
        df = r.read(p, ["u", "v"])
    assert df["u"].to_list() == [1.0, None, 1.5] and df["v"].to_list() == [2.0, None, 2.5]


def test_an_unbalanced_quote_never_swallows_the_next_record(tmp_path: Path):
    """A record truncated mid-quote is left out alone: the next record is kept."""
    lines = [
        '"2022-01-01 00:00:00.1",1.0,2.0,"NAN"',
        '"2022-01-01 00:00:00.2",764.2938.67871,0,"NA',
        '"2022-01-01 00:00:00.3",3.0,4.0,"NAN"',
        '"2022-01-01 00:00:00.4",5.0,6.0,"NAN"',
    ]
    r, p = _csv(tmp_path, lines, has_header=False, timestamp={"column": "col_1"})
    with pytest.warns(UserWarning, match="1 malformed"):
        assert r.read(p, ["col_2"])["col_2"].to_list() == [1.0, 3.0, 5.0]


def test_a_ghg_archive_is_read(tmp_path: Path):
    import zipfile

    data = (
        "Model:\tLI-7500A\nTimezone:\tUTC\n"
        "DATAH\tSeconds\tDate\tTime\tCO2 (mmol/m^3)\tCHK\n"
        "DATA\t1\t2023-04-20\t10:00:00:000\t16.5\t1\n"
        "DATA\t1\t2023-04-20\t10:00:00:100\t-9999\t2\n"
    )
    archive = tmp_path / "x.ghg"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("x.data", data)
    s = Stream(id="hf", format="ghg", paths=[str(tmp_path)], sampling="10 Hz")
    df = GhgReader(s).read(archive, ["CO2 (mmol/m^3)"])
    assert df["TIMESTAMP"].to_list()[1].microsecond == 100_000
    assert df["CO2 (mmol/m^3)"].to_list() == [16.5, None]


def _tob1(records: list[tuple[int, int, float, float]]) -> bytes:
    """A TOB1 file: five header lines, then per record seconds and nanoseconds since
    1990-01-01, the record number and two IEEE4 values (little-endian)."""
    import struct

    head = "\n".join(
        [
            '"TOB1","ST","CR1000X","123","OS","PROG","SIG","ts_data"',
            '"SECONDS","NANOSECONDS","RECORD","a","b"',
            '"Seconds","Nanoseconds","","V","V"',
            '"","","","Smp","Smp"',
            '"ULONG","ULONG","ULONG","IEEE4","IEEE4"',
            "",
        ]
    ).encode()
    body = b"".join(
        struct.pack("<IIIff", s, ns, i, a, b) for i, (s, ns, a, b) in enumerate(records)
    )
    return head + body


def test_tob1_binaries_are_read(tmp_path: Path):
    pytest.importorskip("tob")
    from vortice.io.readers import reader_for

    t0 = int((datetime(2025, 1, 1) - datetime(1990, 1, 1)).total_seconds())
    p = tmp_path / "x.dat"
    p.write_bytes(_tob1([(t0, 0, 1.5, 2.0), (t0, 100_000_000, 3.25, float("nan"))]))
    s = Stream(id="hf", format="tob", paths=[str(tmp_path)], sampling="10 Hz")
    df = reader_for(s).read(p, ["a", "b"])
    assert df["TIMESTAMP"].to_list() == [
        datetime(2025, 1, 1),
        datetime(2025, 1, 1, 0, 0, 0, 100000),
    ]
    assert df["a"].to_list() == [1.5, 3.25]
    assert df["b"][0] == 2.0 and df["b"][1] is None


def test_parquet_span_is_read_again_when_the_file_changes(tmp_path):

    p = tmp_path / "x.parquet"
    stream = Stream(
        id="s",
        format="parquet",
        files=[str(p)],
        sampling="1 s",
        timestamp=TimestampSpec(column="TIMESTAMP"),
    )
    first, later = datetime(2024, 1, 1), datetime(2024, 2, 1)
    pl.DataFrame({"TIMESTAMP": [first]}).write_parquet(p)
    assert reader_for(stream).span(p) == (first, first)
    pl.DataFrame({"TIMESTAMP": [first, later]}).write_parquet(p)
    assert reader_for(stream).span(p) == (first, later)


@pytest.mark.parametrize("zone", ["UTC", "America/Sao_Paulo"])
def test_a_block_of_a_long_parquet_file_matches_reading_it_whole(tmp_path, zone):

    p = tmp_path / "x.parquet"
    start = datetime(2024, 1, 1)
    stamps = pl.datetime_range(start, start + timedelta(days=5), "1m", eager=True)
    pl.DataFrame({"TIMESTAMP": stamps, "u": range(len(stamps))}).write_parquet(
        p, row_group_size=500
    )
    stream = Stream(
        id="s",
        format="parquet",
        files=[str(p)],
        sampling="60 s",
        timestamp=TimestampSpec(column="TIMESTAMP", timezone=zone),
    )
    source = StreamSource(stream, [p], timedelta(minutes=30), zone="UTC")
    keys = [datetime(2024, 1, 3) + i * timedelta(minutes=30) for i in range(48)]
    block = source.read_block(keys, ["u"])
    whole = source.reader.read(p, ["u"])
    for key in keys:
        expected = whole.filter(
            pl.col("TIMESTAMP").is_between(key, key + timedelta(minutes=30), closed="right")
        )
        assert block[key].equals(expected), key
    assert source.reader.read_window(p, ["u"], keys[0], keys[-1]).height < whole.height
