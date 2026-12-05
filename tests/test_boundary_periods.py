# SPDX-License-Identifier: AGPL-3.0-or-later
"""Periods a deployment change falls inside (plan 04, STN-4): skipped, or split into
two partial periods each processed with its own settings."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pytest

from vortice.config.loader import load
from vortice.engine.run import run

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START, END = datetime(2025, 1, 15, 9, 30), datetime(2025, 1, 15, 11, 0)
CHANGE = datetime(2025, 1, 15, 10, 10)

pytestmark = pytest.mark.skipif(
    not SRC.exists(), reason="CS_120 scenario not translated on this machine"
)


def _config(tmp: Path, mode: str | None) -> Path:
    d = tmp / "cfg"
    shutil.copytree(SRC, d)
    if mode is not None:
        st = d / "station.toml"
        # Re-stating the sonic's unit starts a new deployment, nothing else changes.
        st.write_text(
            st.read_text()
            + f"""
[[log]]
at = {CHANGE.isoformat()}
positions.sonic = {{ unit = "sonic-unit" }}
"""
        )
        proc = d / "processing.toml"
        text = proc.read_text().replace(
            "[processing]\n", f'[processing]\nboundary_periods = "{mode}"\n', 1
        )
        proc.write_text(text)
    return d / "processing.toml"


def _run(proc: Path) -> dict:
    out: dict = {}
    run(
        load(proc),
        start=START,
        end=END,
        sink=lambda k, status, reason, state: out.__setitem__(k, (status, reason, state)),
    )
    return out


def test_skip(tmp_path: Path):
    plain = _run(_config(tmp_path / "a", None))
    got = _run(_config(tmp_path / "b", "skip"))
    assert got[datetime(2025, 1, 15, 10, 0)][:2] == ("skipped", "deployment_boundary")
    for k in (datetime(2025, 1, 15, 9, 30), datetime(2025, 1, 15, 11, 0)):
        a, b = plain[k][2], got[k][2]
        assert a.products["flux_l3"] == b.products["flux_l3"]


def test_split(tmp_path: Path):
    got = _run(_config(tmp_path, "split"))
    one = got[datetime(2025, 1, 15, 10, 0)]
    two = got[CHANGE]
    assert one[0] == "ok" and two[0] == "ok", (one[:2], two[:2])
    s1, s2 = one[2], two[2]
    assert s1.products["split"] == "1/2" and s2.products["split"] == "2/2"
    assert (s1.frame.start, s1.frame.end) == (datetime(2025, 1, 15, 10, 0), CHANGE)
    assert (s2.frame.start, s2.frame.end) == (CHANGE, datetime(2025, 1, 15, 10, 30))
    # 10 Hz: 10 and 20 minutes of samples.
    assert (s1.settings.expected_samples, s2.settings.expected_samples) == (6000, 12000)
    assert s1.settings.deployment != s2.settings.deployment
    for s in (s1, s2):
        assert s.products["flux_l3"]["H"] == s.products["flux_l3"]["H"]  # a number
