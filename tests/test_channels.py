# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two analyzers measuring the same gases on one sonic (plan 15, S2), validated by
decomposition: each channel equals a run with that analyzer alone, and the primary
channel is untouched by the secondary."""

from __future__ import annotations

import math
import shutil
import tomllib
from datetime import datetime
from pathlib import Path

import pytest
import tomli_w

from vortice.engine.executor import run_parallel

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START, END = datetime(2025, 1, 15, 10, 0), datetime(2025, 1, 15, 12, 0)
SEP_B = {"north": 0.1, "east": 0.25}

pytestmark = pytest.mark.skipif(
    not SRC.exists(), reason="CS_120 scenario not translated on this machine"
)


def _station(tmp: Path, name: str, edit) -> Path:
    d = tmp / name
    shutil.copytree(SRC, d)
    st = tomllib.loads((d / "station.toml").read_text())
    edit(st)
    (d / "station.toml").write_text(tomli_w.dumps(st))
    return d / "processing.toml"


def _with_b(st: dict) -> None:
    """A second LI-7500 at `irga_b`, reading the same gas and diagnostic columns."""
    first = st["log"][0]
    st["equipment"].append({"id": "irga-unit-b", "kind": "gas_analyzer", "model": "li7500"})
    pos = dict(first["positions"]["irga"])
    first["positions"]["irga_b"] = {**pos, "unit": "irga-unit-b", "separation_m": SEP_B}
    for vid, var in list(first["variables"].items()):
        if var.get("position") == "irga" and var["role"] in ("gas", "diagnostic"):
            first["variables"][vid + "_b"] = {**var, "position": "irga_b"}


def _moved(st: dict) -> None:
    st["log"][0]["positions"]["irga"]["separation_m"] = SEP_B


def _rows(proc: Path) -> dict:
    w = run_parallel(proc, None, 1, 8, start=START, end=END)
    return {r["period_start"]: r for r in w.fluxes}


def _eq(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))


def test_each_channel_equals_its_analyzer_alone(tmp_path: Path):
    both = _rows(_station(tmp_path, "both", _with_b))
    alone = _rows(SRC / "processing.toml")
    moved = _rows(_station(tmp_path, "moved", _moved))
    assert both.keys() == alone.keys()
    for k, row in both.items():
        # The primary channel and every sonic quantity as without the second analyzer.
        for col, v in alone[k].items():
            assert _eq(row[col], v), (k, col)
        # The secondary channel as its analyzer alone at its own separation.
        for g in ("co2", "h2o"):
            for col in (f"{g}_flux", f"qc_{g}_flux", f"{g}_time_lag", f"{g}_spectral_factor"):
                assert _eq(row[col.replace(g, g + "_b", 1)], moved[k][col]), (k, col)
        for name in ("le", "et", "qc_le"):
            assert _eq(row[f"{name}_h2o_b"], moved[k][name]), (k, name)
    # The separation matters: the channels are not copies of each other.
    assert any(r["co2_b_spectral_factor"] != r["co2_spectral_factor"] for r in both.values())


def test_an_analyzer_without_water_borrows_the_primary_one(tmp_path: Path):
    from dataclasses import replace
    from datetime import timedelta

    from vortice.config.loader import load
    from vortice.engine.settings import channel_plan, resolve
    from vortice.station.state import replay

    def laser(st: dict) -> None:
        first = st["log"][0]
        st["equipment"].append({"id": "ch4-unit-b", "kind": "gas_analyzer", "model": "li7700"})
        first["positions"]["ch4_b"] = {**first["positions"]["ch4"], "unit": "ch4-unit-b"}
        first["variables"]["ch4_b"] = {**first["variables"]["ch4"], "position": "ch4_b"}

    cfg = load(_station(tmp_path, "laser", laser))
    state = replay(cfg.station).states[-1]
    primary, chans = channel_plan(cfg, state, "ec")
    assert primary == {"co2": "co2", "h2o": "h2o", "ch4": "ch4"}
    (ch,) = chans
    assert (ch.positions, ch.reported, ch.water) == (("ch4_b", "irga"), ("ch4_b",), "h2o")
    s = resolve(replace(cfg, channel=ch.positions), state, timedelta(minutes=30))
    gas = [v for v in s.sample_ids if s.variables[v].role.value == "gas"]
    assert sorted(gas) == ["ch4_b", "h2o"]
    s0 = resolve(cfg, state, timedelta(minutes=30))
    assert "ch4_b" not in s0.sample_ids and "ch4" in s0.sample_ids
