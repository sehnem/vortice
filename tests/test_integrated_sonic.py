# SPDX-License-Identifier: AGPL-3.0-or-later
"""An integrated sonic and analyzer (IRGASON; plan 15, S5): one unit filling the
sonic's and the analyzer's positions equals two units with zero separation."""

from __future__ import annotations

import math
import shutil
import tomllib
from datetime import datetime
from pathlib import Path

import pytest
import tomli_w

from vortice.config.loader import ConfigError, load
from vortice.engine.executor import run_parallel
from vortice.instruments import model_info

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
START, END = datetime(2025, 1, 15, 10, 0), datetime(2025, 1, 15, 11, 30)
LI = model_info("li7500")
MODELS = [
    {"id": "my_irgason", "base": "irgason", "gas_head": "my_ga"},
    {
        "id": "my_ga",
        "base": "irgason_ga",
        "path_length_vertical_m": LI.path_length_vertical_m,
        "path_length_horizontal_m": LI.path_length_horizontal_m,
        "time_constant_s": LI.time_constant_s,
        "note": "test values",
    },
]
ZERO = {"north": 0.0, "east": 0.0, "vertical": 0.0}

pytestmark = pytest.mark.skipif(
    not SRC.exists(), reason="CS_120 scenario not translated on this machine"
)


def _config(tmp: Path, name: str, integrated: bool, declare: bool = True) -> Path:
    d = tmp / name
    shutil.copytree(SRC, d)
    st = tomllib.loads((d / "station.toml").read_text())
    if declare:
        st["instrument_models"] = MODELS
    units = {e["id"]: e for e in st["equipment"]}
    units["sonic-unit"]["model"] = "my_irgason" if declare else "irgason"
    pos = st["log"][0]["positions"]
    pos["irga"]["separation_m"] = ZERO
    if integrated:
        pos["irga"]["unit"] = "sonic-unit"
    else:
        units["irga-unit"]["model"] = "my_ga"
    (d / "station.toml").write_text(tomli_w.dumps(st))
    return d / "processing.toml"


def _eq(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))


def test_one_unit_equals_two_with_zero_separation(tmp_path: Path):
    one = run_parallel(_config(tmp_path, "one", True), None, 1, 8, start=START, end=END)
    two = run_parallel(_config(tmp_path, "two", False), None, 1, 8, start=START, end=END)
    a = {r["period_start"]: r for r in one.fluxes}
    b = {r["period_start"]: r for r in two.fluxes}
    assert a.keys() == b.keys() and len(a) == 4
    for k, row in a.items():
        for col, v in row.items():
            assert _eq(v, b[k][col]), (k, col)


def test_an_undeclared_gas_head_is_refused_at_load_with_the_hint(tmp_path: Path):
    """Not at the first period: a station whose integrated sonic has no analyzer optics
    never loads, so no screen can hand it to a run."""
    with pytest.raises(ConfigError, match="base = 'irgason_ga'"):
        load(_config(tmp_path, "bare", True, declare=False))
