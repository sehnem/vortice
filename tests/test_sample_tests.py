# SPDX-License-Identifier: AGPL-3.0-or-later
"""More sample-level tests (plan 11, QC-7)."""

from __future__ import annotations

import shutil
import tomllib
from datetime import datetime
from pathlib import Path

import pytest
import tomli_w

from vortice.config.loader import load
from vortice.engine.run import run

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
T = datetime(2025, 1, 15, 12, 0)

pytestmark = pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")


def _state(tmp: Path, tests: dict, gap: bool = False):
    d = tmp / "cfg"
    shutil.copytree(SRC, d)
    proc = d / "processing.toml"
    doc = tomllib.loads(proc.read_text())
    doc.setdefault("qc", {}).setdefault("tests", {}).update(tests)
    proc.write_text(tomli_w.dumps(doc))
    out = {}
    run(load(proc), start=T, end=T, sink=lambda k, s, r, st: out.__setitem__(k, st))
    return out[T]


def test_flags_in_the_screening(tmp_path: Path):
    st = _state(
        tmp_path,
        {
            "kurtosis_index": {"enabled": True},
            "longest_gap": {"enabled": True},
            "repeated_values": {"enabled": True, "hard_flag_pct": 0.001},
        },
    )
    flags = st.products["screening"].test_flags
    assert set(flags) >= {"kid", "lg", "rv"}
    assert set(flags["kid"].values()) <= {0, 1} and flags["lg"]["w"] == 0
    # With a 0.001 % allowance, a channel with any repeated value is flagged.
    assert any(flags["rv"].values())


def test_feeding_the_flag_scheme(tmp_path: Path):
    st = _state(
        tmp_path, {"repeated_values": {"enabled": True, "hard_flag_pct": 0.001, "feed_flags": True}}
    )
    flags = st.products["screening"].test_flags["rv"]
    q = st.products["qc"]["qc_flag"]
    if any(flags[v] for v in ("u", "v", "w")):
        assert all(x in (2, None) for x in q.values())
    elif flags.get("co2"):
        assert q["co2"] in (2, None)
