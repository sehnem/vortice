# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two-dimensional footprint and climatology (plan 11, QC-6b; API-6)."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from vortice.physics.ffp2d import Grid, climatology, footprint_2d
from vortice.physics.footprint import kljun_15

ARGS = {"zm": 3.0, "ustar": 0.4, "mo_length": -50.0, "ws": 3.0, "sigma_v": 0.8, "h": 1000.0}


def test_crosswind_integral_is_the_1d_footprint():
    grid = Grid(400.0, 1.0)
    f = footprint_2d(**ARGS, wind_dir_deg=0.0, grid=grid)  # wind from the north
    _east, north = grid.axes()
    profile = f.sum(axis=1) * 1.0  # integrated across (east), per northward distance
    peak_north = north[np.argmax(profile)]
    one_d = kljun_15(0.4, -50.0, 3.0, 3.0, 1000.0)
    assert peak_north == pytest.approx(one_d.peak, abs=1.5)
    assert np.all(f[north < 0] == 0.0)  # nothing downwind
    total = f.sum()
    upto = f[north <= one_d.x50].sum()
    assert upto / total == pytest.approx(0.5, abs=0.04)


def test_the_footprint_turns_with_the_wind():
    grid = Grid(300.0, 2.0)
    f = footprint_2d(**ARGS, wind_dir_deg=90.0, grid=grid)  # from the east
    east, north = grid.axes()
    j, i = np.unravel_index(np.argmax(f), f.shape)
    assert east[i] > 0 and abs(north[j]) < 5.0


def test_climatology_normalised_with_contours_and_rejections():
    rows = []
    for k, (wd, us) in enumerate([(0.0, 0.4), (90.0, 0.4), (45.0, 0.05), (10.0, 0.4)]):
        rows.append({"period_start": datetime(2024, 1, 1, k), **ARGS, "ustar": us, "wind_dir": wd})
    rows.append({"period_start": datetime(2024, 1, 2), **ARGS, "wind_dir": 0.0, "h": None})
    grid = Grid(500.0, 5.0)
    c = climatology(rows, grid, (0.5, 0.8))
    assert len(c.used) == 3
    assert dict(c.rejected) == {
        datetime(2024, 1, 1, 2): "ustar_too_low",
        datetime(2024, 1, 2): "missing_boundary_layer_height",
    }
    assert c.density.sum() * 25.0 == pytest.approx(1.0, rel=1e-9)
    assert c.contours[0.5] and c.contours[0.8]
    # The 80 % contour encloses more than the 50 % one.
    span = {lv: max(np.ptp(p[:, 0]) for p in c.contours[lv]) for lv in (0.5, 0.8)}
    assert span[0.8] > span[0.5]
    assert not math.isnan(c.density.max())


SRC = __import__("pathlib").Path(__file__).parent.parent / "debug/scenarios/generated/v/cs120_day"


@pytest.mark.skipif(not SRC.exists(), reason="scenario not translated")
def test_climatology_of_a_run(tmp_path):
    import vortice

    cfg = vortice.load(SRC / "processing.toml")
    periods = vortice.Periods(start=datetime(2025, 1, 15, 9, 0), end=datetime(2025, 1, 15, 15, 0))
    vortice.run(cfg, periods=periods, output=tmp_path / "out")
    c = vortice.footprint_climatology(tmp_path / "out", boundary_layer_height=1000.0)
    assert c.used and c.boundary_layer_height_origin == "given"
    assert c.density.sum() * 25.0 == pytest.approx(1.0, rel=1e-9)
    stable = vortice.footprint_climatology(tmp_path / "out")
    reasons = {r for _, r in stable.rejected}
    assert reasons <= {
        "missing_boundary_layer_height",
        "ustar_too_low",
        "outside_validity",
        "missing_input",
        "footprint_outside_grid",
    }
