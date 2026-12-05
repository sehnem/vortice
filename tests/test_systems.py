# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two EC systems at one site (plan 15, S4), validated by decomposition: the
two-system run gives each system exactly its single-system run."""

from __future__ import annotations

import copy
import math
import shutil
import tomllib
from datetime import datetime
from pathlib import Path

import pytest
import tomli_w

from vortice.config.loader import load
from vortice.engine.executor import run_parallel
from vortice.engine.run import run
from vortice.engine.settings import systems

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START, END = datetime(2025, 1, 15, 10, 0), datetime(2025, 1, 15, 11, 30)
EC = ("sonic", "irga", "ch4")

pytestmark = pytest.mark.skipif(
    not SRC.exists(), reason="CS_120 scenario not translated on this machine"
)


def _two_systems(tmp: Path) -> Path:
    """The CS_120 station with a twin system `ec2` reading the same columns through
    its own units and variables."""
    d = tmp / "cfg"
    shutil.copytree(SRC, d)
    st = tomllib.loads((d / "station.toml").read_text())
    st["equipment"] += [{**e, "id": e["id"] + "-2"} for e in st["equipment"]]
    first = st["log"][0]
    for name in EC:
        pos = copy.deepcopy(first["positions"][name])
        pos["unit"] += "-2"
        pos["system"] = "ec2"
        first["positions"][name + "2"] = pos
    for vid, var in list(first["variables"].items()):
        if var.get("position") in EC:
            first["variables"][vid + "_2"] = {**var, "position": var["position"] + "2"}
    (d / "station.toml").write_text(tomli_w.dumps(st))
    return d / "processing.toml"


def _states(proc: Path) -> dict:
    out: dict = {}

    def sink(k, status, reason, state):
        if state is not None:
            out[(state.settings.system, k)] = state

    run(load(proc), start=START, end=END, sink=sink)
    return out


def _same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def test_each_system_equals_its_own_run(tmp_path: Path):
    proc = _two_systems(tmp_path)
    assert systems(load(proc)) == ["ec", "ec2"]
    alone = _states(SRC / "processing.toml")
    both = _states(proc)
    assert {s for s, _ in both} == {"ec", "ec2"}
    for (system, k), state in both.items():
        ref = alone[("ec", k)]
        got = {key.removesuffix("_2"): v for key, v in state.products["flux_l3"].items()}
        assert got.keys() == ref.products["flux_l3"].keys()
        for key, v in ref.products["flux_l3"].items():
            assert _same(got[key], v), (system, k, key)
        ids = state.settings.sample_ids
        assert all(i.endswith("_2") for i in ids if system == "ec2" and i != "cell_t"), ids
        assert not any(i.endswith("_2") for i in ids if system == "ec"), ids


def test_parallel_runs_keep_systems_apart(tmp_path: Path):
    proc = _two_systems(tmp_path)
    w = run_parallel(proc, None, 1, 4, start=START, end=END)
    rows = [(r["system"], r["period_start"]) for r in w.fluxes]
    assert len(rows) == len(set(rows)) == 8
    assert set(w.system_fits) == {"ec", "ec2"}
