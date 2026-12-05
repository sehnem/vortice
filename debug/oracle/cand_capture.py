# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run vortice on a translated scenario and write its checkpoint store, the candidate
side of the oracle comparison. Run from ``debug/`` with vortice's interpreter:

    ../.venv/bin/python -m oracle.cand_capture cs120_day [--start ISO] [--end ISO]

The scenario must have been translated first (``python -m oracle.translate``) into
``scenarios/generated/v/<name>/``. Thread pools are pinned to one thread (plan 16, P9).
"""

from __future__ import annotations

import os

for _var in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> None:
    from vortice.config.loader import load
    from vortice.engine.checkpoint import CheckpointProbe
    from vortice.engine.run import run
    from vortice.outputs.tables import OPTIONAL, TableWriter

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario")
    ap.add_argument("--start", type=datetime.fromisoformat)
    ap.add_argument("--end", type=datetime.fromisoformat)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    cfg = load(HERE / "scenarios" / "generated" / "v" / a.scenario / "processing.toml")
    probe = CheckpointProbe(a.out or HERE / "stores" / "cand" / a.scenario)
    t0 = time.perf_counter()
    out = a.out or HERE / "stores" / "cand" / a.scenario
    writer = TableWriter(out / "outputs", OPTIONAL)
    summary = run(cfg, probe=probe, start=a.start, end=a.end, sink=writer.add)
    probe.close({"scenario": a.scenario})
    writer.config = cfg
    writer.close({"scenario": a.scenario})
    dt = time.perf_counter() - t0
    print(f"{summary}; {dt:.1f} s, {dt / max(summary.periods, 1) * 1000:.1f} ms/period")


if __name__ == "__main__":
    main()
