# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time or profile the reference implementation on a scenario config, in one process.

Run from ``debug/`` with the reference's interpreter:

    ../../vortice-prototype/.venv/bin/python profile_ref.py scenarios/generated/cs120_month.toml
    ../../vortice-prototype/.venv/bin/python profile_ref.py CONFIG --profile out.prof --top 40

Set ``RAYON_NUM_THREADS=1`` for a single-core baseline: the reference's despiking
kernels otherwise start their own thread pool.
"""

from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import sys
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--profile", type=Path, help="write cProfile stats here")
    ap.add_argument("--top", type=int, default=30, help="functions to list by self time")
    a = ap.parse_args()

    from oracle.ref_capture import _prepare
    from vortice.runner import run_periods_sequential

    cfg, paths, biomet, _fits = _prepare(a.config, 1)
    prof = cProfile.Profile() if a.profile else None
    t0 = time.perf_counter()
    if prof:
        prof.enable()
    n = sum(1 for _ in run_periods_sequential(paths, cfg, biomet=biomet))
    if prof:
        prof.disable()
    dt = time.perf_counter() - t0
    threads = os.environ.get("RAYON_NUM_THREADS", "all")
    print(f"{n} periods in {dt:.1f} s: {dt / n * 1000:.1f} ms/period (kernel threads: {threads})")
    if prof and a.profile:
        prof.dump_stats(a.profile)
        pstats.Stats(str(a.profile)).sort_stats("tottime").print_stats(a.top)


if __name__ == "__main__":
    main()
