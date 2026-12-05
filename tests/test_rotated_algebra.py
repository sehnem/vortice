# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rotated statistics by algebra (master plan D8) agree with a pass over the rotated
samples to rounding."""

from __future__ import annotations

import math
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from vortice.config.loader import load
from vortice.engine.run import run
from vortice.stages import rotation

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
T = datetime(2025, 1, 15, 12, 0)

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


@pytest.mark.parametrize("method", ["double", "triple"])
def test_algebra_equals_the_pass(tmp_path: Path, method: str, monkeypatch):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    proc = d / "processing.toml"
    text = proc.read_text().replace('numerics = "sequential"', 'numerics = "compensated"')
    # Without point-by-point mixing ratios nothing else changes after the
    # pre-rotation statistics, so the algebra applies.
    text = text.replace('wpl = "point_by_point"', 'wpl = "none"')
    proc.write_text(text + f'\n[processing.rotation]\nmethod = "{method}"\n')
    used = []
    real = rotation._rotated_by_algebra
    monkeypatch.setattr(
        rotation, "_rotated_by_algebra", lambda state: used.append(r := real(state)) or r
    )
    got = {}
    run(load(proc), start=T, end=T, sink=lambda k, s, r, st: got.__setitem__("a", st))
    assert used and all(u is not None for u in used)
    monkeypatch.setattr(rotation, "_rotated_by_algebra", lambda state: None)
    run(load(proc), start=T, end=T, sink=lambda k, s, r, st: got.__setitem__("p", st))
    a, p = got["a"].products["rotated_stats"], got["p"].products["rotated_stats"]
    scale = max(abs(v) for v in p.cov.values() if math.isfinite(v))
    for key, v in p.cov.items():
        if math.isfinite(v):
            assert abs(a.cov[key] - v) <= 1e-11 * scale, key
    assert np.allclose(a.mean, p.mean, rtol=1e-12, atol=1e-12, equal_nan=True)
    assert np.allclose(a.skewness, p.skewness, rtol=1e-9, atol=1e-12, equal_nan=True)
