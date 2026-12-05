# SPDX-License-Identifier: AGPL-3.0-or-later
"""The month benchmark (plan 18, TST-9; plan 16): `cs120_month` read from 30-minute
TOA5 files, run on 1 and on 8 workers, the timings appended to ``bench.log``.

The TOA5 files are written from the scenario's own Parquet (each value as the exact
decimal of its Float64, so the text month holds the same numbers) under
``fixtures/bench_month/`` (not versioned), once; ``--rebuild`` writes them again. The
config is the translated scenario with its stream pointed at those files. The two runs
must give identical tables (plan 06, determinism); a difference fails the benchmark.

    ../.venv/bin/python -m oracle.bench [--workers 1 8] [--rebuild]     # from debug/
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import tomli_w

HERE = Path(__file__).resolve().parent.parent
SCENARIO = "cs120_month"
SRC = HERE / "scenarios/generated/v" / SCENARIO
WORK = HERE / "fixtures/bench_month"
RAW = WORK / "toa5"
LOG = HERE / "bench.log"
VORTICE = HERE.parent / ".venv/bin/vortice"
HEADER = '"TOA5","CS_120","CR1000X","50885","CR1000X.Std.08.01","CPU:bench.CR1X","1","ts_data"'


def _stream(station: dict) -> dict:
    (hf,) = [s for s in station["streams"] if s["id"] == "hf"]
    return hf


def build_toa5(station: dict) -> int:
    """The scenario's Parquet as one TOA5 file per 30 minutes, named by the start of
    the interval its end-stamped records (start, start + 30 min] belong to."""
    hf = _stream(station)
    files = sorted(f for p in hf["paths"] for f in glob.glob(str(Path(p) / hf["pattern"])))
    if not files:
        sys.exit(f"no Parquet for {SCENARIO} under {hf['paths']}")
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    cols = [c for c in df.columns if c != "TIMESTAMP"]
    df = df.sort("TIMESTAMP").with_columns(pl.col(cols).cast(pl.Float64))
    month = df["TIMESTAMP"].dt.truncate("1mo").mode().item()
    df = df.with_columns(
        (pl.col("TIMESTAMP") - timedelta(microseconds=1)).dt.truncate("30m").alias("_file")
    ).filter(pl.col("_file").dt.truncate("1mo") == month)
    tmp = RAW.with_suffix(".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    head = "\n".join(
        [
            HEADER,
            ",".join(f'"{c}"' for c in ["TIMESTAMP", *cols]),
            ",".join(['"TS"'] + ['""'] * len(cols)),
            ",".join(['""'] + ['"Smp"'] * len(cols)),
            "",
        ]
    )
    n = 0
    for (t,), part in df.partition_by("_file", as_dict=True, maintain_order=True).items():
        assert isinstance(t, datetime)
        body = part.drop("_file").with_columns(
            pl.col("TIMESTAMP").dt.strftime("%Y-%m-%d %H:%M:%S%.f")
        )
        text = body.write_csv(include_header=False, null_value="NAN", quote_style="never")
        (tmp / f"CS_120_{t:%Y_%m_%d_%H%M}.dat").write_text(head + text)
        n += 1
    shutil.rmtree(RAW, ignore_errors=True)
    tmp.rename(RAW)
    return n


def write_config(station: dict) -> Path:
    cfg = WORK / "config"
    shutil.rmtree(cfg, ignore_errors=True)
    shutil.copytree(SRC, cfg)
    hf = _stream(station)
    hf.update(format="toa5", paths=[str(RAW)], pattern="CS_120_*.dat")
    (cfg / "station.toml").write_text(tomli_w.dumps(station))
    return cfg / "processing.toml"


def _revision() -> str:
    def git(*args: str) -> str:
        r = subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True)
        return r.stdout.strip()

    rev = git("rev-parse", "--short", "HEAD") or "unknown"
    return rev + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def run(proc: Path, workers: int) -> tuple[float, dict[str, int], Path]:
    out = WORK / f"out_j{workers}"
    shutil.rmtree(out, ignore_errors=True)
    log = WORK / f"log_j{workers}.txt"
    t0 = time.perf_counter()
    with log.open("w") as f:
        r = subprocess.run(
            [str(VORTICE), "run", str(proc), "-o", str(out), "-j", str(workers)],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    seconds = time.perf_counter() - t0
    if r.returncode:
        sys.exit(f"vortice run -j {workers} failed; see {log}")
    status = pl.read_parquet(out / "periods.parquet")["status"].value_counts()
    counts = dict(zip(status["status"], status["count"], strict=True))
    return seconds, counts, out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--rebuild", action="store_true", help="write the TOA5 files again")
    args = ap.parse_args(argv)
    if not (SRC / "station.toml").exists():
        sys.exit(f"{SRC} missing: run `make cand S={SCENARIO}` or translate it first")
    station = tomllib.loads((SRC / "station.toml").read_text())
    if args.rebuild or not RAW.exists():
        print(f"{build_toa5(station)} TOA5 files written to {RAW}")
    files = sorted(RAW.glob("*.dat"))
    proc = write_config(station)
    for f in files:  # the page cache, so no run pays for the disk
        with f.open("rb") as fh:
            while fh.read(1 << 24):
                pass
    stamp, rev = datetime.now().isoformat(timespec="seconds"), _revision()
    outs = []
    for j in args.workers:
        seconds, counts, out = run(proc, j)
        outs.append(out)
        line = (
            f"{stamp} {rev} {SCENARIO} toa5 files={len(files)} workers={j} "
            f"cpus={os.cpu_count()} ok={counts.get('ok', 0)} "
            f"skipped={counts.get('skipped', 0)} errors={counts.get('error', 0)} "
            f"seconds={seconds:.1f}"
        )
        print(line)
        with LOG.open("a") as f:
            f.write(line + "\n")
    for t in ("fluxes", "periods"):
        first = pl.read_parquet(outs[0] / f"{t}.parquet")
        for out in outs[1:]:
            if not first.equals(pl.read_parquet(out / f"{t}.parquet")):
                sys.exit(f"{t}: {outs[0].name} and {out.name} differ")
    if len(outs) > 1:
        print("tables identical across worker counts")


if __name__ == "__main__":
    main()
