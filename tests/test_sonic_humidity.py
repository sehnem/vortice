# SPDX-License-Identifier: AGPL-3.0-or-later
"""Humidity correction of the sonic temperature flux (plan 09, FLX-10): Schotanus et
al. (1983) drops van Dijk et al.'s (2004) 0.51 q w'Ts' term, nothing else."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pytest

from vortice.config.loader import load
from vortice.engine.run import run

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
T = datetime(2025, 1, 15, 12, 0)

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def _state(proc: Path):
    out = {}
    run(load(proc), start=T, end=T, sink=lambda k, s, r, st: out.__setitem__(k, st))
    return out[T]


def test_schotanus_drops_the_specific_humidity_term(tmp_path: Path):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    proc = d / "processing.toml"
    proc.write_text(proc.read_text() + '\n[processing.sonic]\nhumidity = "schotanus_83"\n')
    vd, sch = _state(SRC / "processing.toml"), _state(proc)
    a = vd.products["air"]
    f0 = vd.products["flux_l0"]
    diff = sch.products["flux_l2"]["H"] - vd.products["flux_l2"]["H"]
    # f0 H = rho cp w'Ts', so the dropped term is 0.51 q f0 H.
    assert diff == pytest.approx(a.alpha * a.Q * f0["H"], rel=1e-9)
    assert diff != 0.0
