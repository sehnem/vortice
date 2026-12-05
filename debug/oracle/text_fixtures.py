# SPDX-License-Identifier: AGPL-3.0-or-later
"""Text versions of a stretch of CS_120 Parquet data, to test the TOA5, CSV and GHG
readers against the Parquet path: each value is written as the exact decimal of its
Float64 (shortest round-trip form), so every reader must reproduce the Parquet day
bit for bit. Written under ``fixtures/`` (not versioned; regenerate at will).

    ../.venv/bin/python -m oracle.text_fixtures        # from debug/
"""

from __future__ import annotations

import glob
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "../../../warehouse/data/site=CS_120/stream=hf_ec/year=2025"
OUT = HERE / "fixtures"
START, END = datetime(2025, 1, 14, 23, 0), datetime(2025, 1, 16, 1, 0)


def _data() -> pl.DataFrame:
    files = sorted(glob.glob(str(SRC / "part-2025011[456]*.parquet")))
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    df = df.filter(pl.col("TIMESTAMP").is_between(START, END, closed="left")).sort("TIMESTAMP")
    return df.with_columns(pl.exclude("TIMESTAMP").cast(pl.Float64))


def _hours(df: pl.DataFrame):
    t = START
    while t < END:
        yield t, df.filter(pl.col("TIMESTAMP").is_between(t, t + timedelta(hours=1), closed="left"))
        t += timedelta(hours=1)


def _num(x: float | None) -> str:
    return "NAN" if x is None else repr(x)


def toa5(df: pl.DataFrame) -> None:
    out = OUT / "cs120_toa5"
    out.mkdir(parents=True, exist_ok=True)
    cols = [c for c in df.columns if c != "TIMESTAMP"]
    for t, part in _hours(df):
        lines = [
            '"TOA5","CS_120","CR1000X","50885","CR1000X.Std.08.01","CPU:test.CR1X","1","ts_data"',
            ",".join(f'"{c}"' for c in ["TIMESTAMP", *cols]),
            ",".join(['"TS"'] + ['""'] * len(cols)),
            ",".join(['""'] + ['"Smp"'] * len(cols)),
        ]
        for row in part.iter_rows():
            ts = row[0].strftime("%Y-%m-%d %H:%M:%S.%f").rstrip("0").rstrip(".")
            lines.append(",".join([f'"{ts}"', *(_num(v) for v in row[1:])]))
        (out / f"TOA5_CS_120_{t:%Y_%m_%d_%H%M}.dat").write_text("\n".join(lines) + "\n")


def csv(df: pl.DataFrame) -> None:
    out = OUT / "cs120_csv"
    out.mkdir(parents=True, exist_ok=True)
    cols = [c for c in df.columns if c != "TIMESTAMP"]
    for t, part in _hours(df):
        lines = [
            "# CS_120 test export",
            ";".join(["TIMESTAMP", *cols]),
        ]
        for row in part.iter_rows():
            ts = row[0].strftime("%Y-%m-%dT%H:%M:%S.%f")
            lines.append(";".join([ts, *(_num(v) for v in row[1:])]))
        (out / f"CS_120_{t:%Y%m%d_%H%M}.csv").write_text("\n".join(lines) + "\n")


def ghg(df: pl.DataFrame) -> None:
    out = OUT / "cs120_ghg"
    out.mkdir(parents=True, exist_ok=True)
    cols = [c for c in df.columns if c != "TIMESTAMP"]
    for t, part in _hours(df):
        stem = f"{t:%Y-%m-%dT%H%M%S}_TEST-0001"
        lines = [
            "Model:\tLI-7500DS Open Path CO2/H2O Gas Analyzer",
            "SN:\tTEST",
            "Timestamp:\t" + f"{t:%H:%M:%S}",
            "Timezone:\tAmerica/Sao_Paulo",
            "\t".join(["DATAH", "Date", "Time", *cols]),
        ]
        for row in part.iter_rows():
            ms = row[0].microsecond // 1000
            stamp = f"{row[0]:%Y-%m-%d}\t{row[0]:%H:%M:%S}:{ms:03d}"
            lines.append("\t".join(["DATA", stamp, *(_num(v) for v in row[1:])]))
        with zipfile.ZipFile(out / f"{stem}.ghg", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"{stem}.data", "\n".join(lines) + "\n")
            zf.writestr(f"{stem}.metadata", "[Site]\nsite_name=CS_120\n")


def mamiraua_biomet_utc() -> None:
    """Mamirauá's biomet records on the clock of its EC stream: the warehouse stores
    the EC TIMESTAMP in UTC and the biomet TIMESTAMP in local time (UTC−4), which a
    single-time-zone reference config cannot reconcile."""
    src = HERE / "../../../warehouse/data/site=Mamiraua/stream=lf_biomet/year=2025"
    out = OUT / "mamiraua_biomet_utc"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.parquet")):
        df = pl.read_parquet(f).with_columns(pl.col("TIMESTAMP") + timedelta(hours=4))
        df.write_parquet(out / f.name)


def main() -> None:
    df = _data()
    toa5(df)
    csv(df)
    ghg(df)
    mamiraua_biomet_utc()
    print(f"{df.height} records written to {OUT}")


if __name__ == "__main__":
    main()
