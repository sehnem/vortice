# SPDX-License-Identifier: AGPL-3.0-or-later
import math
import tomllib

import numpy as np
import pytest
import tomli_w

from vortice.config.processing import PlanarFit, PlanarFitSector
from vortice.stages.planar_fit import PlanarFitData, fit, sector_ends


def _winds(b: tuple[float, float, float], n: int = 200, seed: int = 1) -> list[tuple]:
    rng = np.random.default_rng(seed)
    u = rng.uniform(-6, 6, n)
    v = rng.uniform(-6, 6, n)
    w = b[0] + b[1] * u + b[2] * v
    return [(float(a), float(c), float(d)) for a, c, d in zip(u, v, w, strict=True)]


def _four(**kw) -> PlanarFit:
    return PlanarFit(sectors=[PlanarFitSector(width_deg=90.0)] * 4, min_periods_per_sector=5, **kw)


def test_recovers_the_plane():
    b = (0.02, -0.03, 0.015)
    data = fit(_winds(b), 0.0, PlanarFit(min_periods_per_sector=5), "planar_fit")
    assert data.fitted == (True,)
    assert np.allclose(data.b[0], b, atol=1e-12)
    # The rotation's third row is the plane's unit normal.
    normal = np.array(data.matrices[0][6:9])
    expected = np.array([-b[1], -b[2], 1.0]) / math.sqrt(b[1] ** 2 + b[2] ** 2 + 1.0)
    assert np.allclose(normal, expected)


def test_no_bias_fixes_b0_at_zero():
    data = fit(
        _winds((0.05, 0.01, 0.02)), 0.0, PlanarFit(min_periods_per_sector=5), "planar_fit_no_bias"
    )
    assert data.b[0][0] == 0.0


def test_sector_ends_round_the_cumulative_widths():
    pf = PlanarFit(sectors=[PlanarFitSector(width_deg=w) for w in (45.4, 90.2, 100.0, 124.4)])
    assert sector_ends(pf) == (45.0, 136.0, 236.0, 360.0)


@pytest.mark.parametrize(("fill", "source"), [("clockwise", 1), ("counterclockwise", 3)])
def test_an_empty_sector_takes_its_neighbours_plane(fill: str, source: int):
    winds = [w for w in _winds((0.0, 0.01, 0.02), 2000) if not (w[0] < 0 and w[1] < 0)]
    data = fit(winds, 0.0, _four(fill=fill), "planar_fit")
    empty = data.counts.index(0)
    assert all(data.fitted)
    assert data.b[empty] == data.b[(empty + (1 if source == 1 else -1)) % 4]


def test_double_rotation_fill_leaves_the_sector_without_a_plane():
    winds = [w for w in _winds((0.0, 0.01, 0.02), 2000) if not (w[0] < 0 and w[1] < 0)]
    data = fit(winds, 0.0, _four(fill="double_rotation"), "planar_fit")
    assert data.fitted.count(False) == 1


def test_an_excluded_sector_is_not_fitted_and_takes_a_neighbours_plane():
    """Its periods are counted but not fitted; with `fill` it borrows a neighbour's."""
    sectors = [PlanarFitSector(width_deg=90.0, exclude=k == 2) for k in range(4)]
    winds = _winds((0.0, 0.01, 0.02), 2000)
    pf = PlanarFit(sectors=sectors, min_periods_per_sector=5, fill="clockwise")
    data = fit(winds, 0.0, pf, "planar_fit")
    assert data.excluded == (False, False, True, False) and data.counts[2] > 0
    assert all(data.fitted) and data.b[2] == data.b[3]
    pf = PlanarFit(sectors=sectors, min_periods_per_sector=5, fill="double_rotation")
    assert fit(winds, 0.0, pf, "planar_fit").fitted == (True, True, False, True)


def test_file_round_trip():
    data = fit(_winds((0.01, 0.02, 0.03)), 90.0, _four(), "planar_fit")
    doc = tomllib.loads(tomli_w.dumps(data.to_doc()))
    assert PlanarFitData.from_doc(doc, subtract_b0=True) == data


def test_sector_of_a_direction():
    data = fit(_winds((0.0, 0.0, 0.0)), 0.0, _four(north_offset_deg=30.0), "planar_fit")
    assert data.sector(31.0) == 0
    assert data.sector(29.0) == 3
    assert data.sector(math.nan) is None


# The prototype's known answers (plan 18, TST-4).


def test_without_mean_winds_there_is_no_plane():
    data = fit([], 0.0, PlanarFit(min_periods_per_sector=3), "planar_fit")
    assert data.fitted == (False,) and np.isnan(data.matrices[0]).all()


def test_a_noisy_plane_is_recovered_and_levelled():
    rng = np.random.default_rng(1)
    speed, angle = rng.uniform(1.0, 6.0, 200), rng.uniform(0.0, 2.0 * np.pi, 200)
    u, v = speed * np.cos(angle), speed * np.sin(angle)
    b = (0.02, 0.05, -0.03)
    w = b[0] + b[1] * u + b[2] * v + rng.normal(0.0, 1e-4, 200)
    winds = list(zip(u.tolist(), v.tolist(), w.tolist(), strict=True))
    data = fit(winds, 0.0, PlanarFit(min_periods_per_sector=3, min_u_m_s=0.0), "planar_fit")
    assert data.fitted == (True,)
    np.testing.assert_allclose(data.b[0], b, atol=1e-4)
    along = np.array([1.0, 0.0, b[1]])  # along u, on the plane
    assert abs((np.reshape(data.matrices[0], (3, 3)) @ along)[2]) < 1e-3
