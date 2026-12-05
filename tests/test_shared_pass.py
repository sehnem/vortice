# SPDX-License-Identifier: AGPL-3.0-or-later
"""One shared pass for the planar fit and the lag optimization (master plan D9) gives
the fits of the separate passes."""

from __future__ import annotations

import shutil
import tomllib
from datetime import datetime
from pathlib import Path

import pytest
import tomli_w

from vortice.config.loader import load
from vortice.engine import passes

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_planar_fit"

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def test_shared_equals_separate(tmp_path: Path, monkeypatch):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    proc = d / "processing.toml"
    doc = tomllib.loads(proc.read_text())
    doc["processing"]["numerics"] = "compensated"
    doc["processing"].setdefault("timelag", {})["method"] = "optimization"
    # One day keeps the test quick; the equality doesn't depend on the window.
    window = {"start": datetime(2025, 1, 10), "end": datetime(2025, 1, 10, 23, 30)}
    doc["processing"]["rotation"]["planar_fit"] |= window
    doc["processing"]["timelag"].setdefault("optimization", {}).update(window)
    proc.write_text(tomli_w.dumps(doc))
    cfg = load(proc)
    assert passes._shared(cfg)
    shared = passes.compute(cfg)
    monkeypatch.setattr(passes, "_shared", lambda c: False)
    separate = passes.compute(cfg)
    assert shared.planar_fit == separate.planar_fit
    assert shared.lag_optimization == separate.lag_optimization
