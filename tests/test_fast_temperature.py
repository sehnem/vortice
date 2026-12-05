# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fast thermocouple (plan 08, COR-6; plan 15, S12), validated by decomposition
against a run whose sonic-temperature variable reads the same column."""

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
START, END = datetime(2025, 1, 15, 10, 0), datetime(2025, 1, 15, 11, 30)
# The analyzer's air temperature stands in for a thermocouple: away from the sonic,
# so no sonic diagnostic masks it.
TC = {"stream": "hf", "column": "Temp_LI7500", "position": "irga", "units": "degC"}

pytestmark = pytest.mark.skipif(
    not SRC.exists(), reason="CS_120 scenario not translated on this machine"
)


def _config(tmp: Path, name: str, edit, use: str | None = None) -> Path:
    d = tmp / name
    shutil.copytree(SRC, d)
    st = tomllib.loads((d / "station.toml").read_text())
    edit(st["log"][0]["variables"])
    (d / "station.toml").write_text(tomli_w.dumps(st))
    proc = d / "processing.toml"
    if use:
        proc.write_text(proc.read_text() + f'\n[processing.fast_temperature]\nuse = "{use}"\n')
    return proc


def _rows(proc: Path) -> tuple[dict, dict]:
    w = run_parallel(proc, None, 1, 8, start=START, end=END)
    return (
        {r["period_start"]: r for r in w.fluxes},
        {r["period_start"]: r for r in w.periods},
    )


def _with_tc(v: dict) -> None:
    v["tc"] = {**TC, "role": "fast_temperature"}


def _ts_is_tc(v: dict) -> None:
    v["ts"] = {**TC, "role": "sonic_temperature"}


def _eq(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))


def test_second_channel(tmp_path: Path):
    both, _ = _rows(_config(tmp_path, "both", _with_tc, "second_channel"))
    plain, _ = _rows(SRC / "processing.toml")
    tc, _ = _rows(_config(tmp_path, "tc", _ts_is_tc))
    for k, row in both.items():
        assert _eq(row["h"], plain[k]["h"]) and _eq(row["qc_h"], plain[k]["qc_h"])
        for name in ("h", "qc_h", "spectral_factor_h"):
            assert _eq(row[f"{name}_tc"], tc[k][name]), (k, name)
    assert any(r["h_tc"] != r["h"] for r in both.values())


def test_substitution_only_for_an_implausible_sonic_temperature(tmp_path: Path):
    def broken(v: dict) -> None:
        _with_tc(v)
        v["ts"]["scale"] = {"gain": 0.0, "offset": 100.0}  # 100 K

    fluxes, periods = _rows(_config(tmp_path, "broken", broken))
    tc, _ = _rows(_config(tmp_path, "tc", _ts_is_tc))
    for k, row in fluxes.items():
        assert periods[k]["sonic_temperature_source"] == "tc"
        assert _eq(row["h"], tc[k]["h"]), k
    _, fine = _rows(_config(tmp_path, "fine", _with_tc))
    assert {p["sonic_temperature_source"] for p in fine.values()} == {None}
