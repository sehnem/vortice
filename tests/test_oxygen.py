# SPDX-License-Identifier: AGPL-3.0-or-later
"""Oxygen correction of krypton and Lyman-alpha hygrometers (Tanner et al. 1993; van
Dijk et al. 2003)."""

from __future__ import annotations

import shutil
import tomllib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import tomli_w

from vortice.config.loader import load
from vortice.config.station import Calibration
from vortice.engine.run import run
from vortice.stages.fluxes import _oxygen_factor

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
T = datetime(2025, 1, 15, 12, 0)


def test_factor_by_hand():
    unit = SimpleNamespace(id="kh20")
    station = SimpleNamespace(
        positions={"hyg": SimpleNamespace(name="hyg")},
        unit_at=lambda name: unit,
        calibrations={"kh20": Calibration(kw=-0.15, ko=-0.0045)},
    )
    state = SimpleNamespace(
        settings=SimpleNamespace(
            variables={"h2o": SimpleNamespace(model="open_path_krypton", position="hyg")}
        ),
        station=station,
        products={"air": SimpleNamespace(Ta=300.0, lambda_=2.44e6, Bowen=0.5)},
    )
    expected = 1.0 + 0.23 * (0.0045 / 0.15) * 0.5 * 2440.0 / 300.0  # lambda in J g-1
    assert _oxygen_factor(state, "h2o") == pytest.approx(expected)
    state.station.calibrations = {}
    assert _oxygen_factor(state, "h2o") is None


@pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")
def test_a_krypton_hygrometer_run(tmp_path: Path):
    def config(name: str, cal: bool) -> Path:
        d = tmp_path / name
        shutil.copytree(SRC, d)
        st = tomllib.loads((d / "station.toml").read_text())
        st["instrument_models"] = [
            {
                "id": "kh20_test",
                "base": "open_path_krypton",
                "path_length_vertical_m": 0.0125,
                "path_length_horizontal_m": 0.0125,
                "time_constant_s": 0.1,
            }
        ]
        next(e for e in st["equipment"] if e["id"] == "irga-unit")["model"] = "kh20_test"
        if cal:
            st["log"][0]["calibration"] = {"irga-unit": {"kw": -0.15, "ko": -0.0045}}
        (d / "station.toml").write_text(tomli_w.dumps(st))
        return d / "processing.toml"

    got = {}
    for name, cal in (("plain", False), ("cal", True)):
        out: dict = {}

        def sink(k, s, r, x, out=out):
            out[k] = x

        run(load(config(name, cal)), start=T, end=T, sink=sink)
        got[name] = out[T].products["flux_l1"]["E"]
    assert 1.0 < got["cal"] / got["plain"] < 1.2
