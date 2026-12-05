# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference-gas calibration (plan 08, COR-5)."""

from __future__ import annotations

import math
import shutil
import tomllib
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomli_w
from synthetic import period

from vortice.config.loader import load
from vortice.data.roles import Role
from vortice.engine.run import run
from vortice.stages.raw import reference_gas

SRC = Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"
T = datetime(2025, 1, 15, 12, 0)


@pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")
def test_the_gas_takes_the_reference_level(tmp_path: Path):
    d = tmp_path / "cfg"
    shutil.copytree(SRC, d)
    st = tomllib.loads((d / "station.toml").read_text())
    co2 = st["log"][0]["variables"]["co2"]
    co2["reference_gas"] = "rssi_77"  # a user column stands in for a reference gas
    co2["reference_scale"] = 2.0
    (d / "station.toml").write_text(tomli_w.dumps(st))
    out = {}
    run(load(d / "processing.toml"), start=T, end=T, sink=lambda k, s, r, x: out.__setitem__(k, x))
    state = out[T]
    pre = state.products["pre_rotation_stats"]
    mean = dict(zip(pre.ids, pre.mean, strict=True))
    ref = state.products["user_means"]["rssi_77"]
    assert mean["co2"] == pytest.approx(2.0 * ref, rel=1e-3)


# The stage on a synthetic period: the prototype's known answers for the fourth gas
# scaled by a reference (plan 18, TST-4), with the prototype's fixed 1e-3 as the scale.


def _calibrated(gas: np.ndarray, ref_mean: float, gas_mean: float | None = None) -> np.ndarray:
    n = len(gas)
    cols = {"u": np.ones(n), "v": np.ones(n), "w": np.ones(n), "n2o": gas, "ref": np.ones(n)}
    st = period(cols, extra={"ref": Role.USER})
    s = st.settings
    infos = {
        **s.variables,
        "n2o": replace(s.variables["n2o"], reference_gas="ref", reference_scale=1e-3),
    }
    mean = float(np.nanmean(gas)) if gas_mean is None else gas_mean
    st = st.evolve(
        settings=replace(s, variables=infos),
        raw_stats=SimpleNamespace(ids=("n2o", "ref"), mean=np.array([mean, ref_mean])),
    )
    return reference_gas(st).frame.col("n2o")


def test_the_gas_is_scaled_by_the_reference_over_its_mean():
    np.testing.assert_allclose(_calibrated(np.full(6, 2.0), 4000.0), 4.0, rtol=1e-15)
    assert _calibrated(np.full(6, 5.0), 10000.0)[0] == pytest.approx(10.0, rel=1e-12)


@pytest.mark.parametrize(("ref", "mean"), [(4000.0, 0.0), (4000.0, math.nan), (math.nan, 2.0)])
def test_without_both_means_nothing_changes(ref: float, mean: float):
    assert np.array_equal(_calibrated(np.full(6, 2.0), ref, mean), np.full(6, 2.0))


def test_missing_samples_stay_missing():
    gas = np.full(6, 2.0)
    gas[[2, 4]] = np.nan
    got = _calibrated(gas, 4000.0)
    assert np.isnan(got[[2, 4]]).all()
    np.testing.assert_allclose(got[[0, 1, 3, 5]], 4.0, rtol=1e-15)
