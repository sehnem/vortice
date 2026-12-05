# SPDX-License-Identifier: AGPL-3.0-or-later
"""Station series methods, seasons and edges (plan 04, STN-5)."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from vortice.engine.biomet import BiometValues
from vortice.engine.geometry import Geometry, SeriesError, _Bound
from vortice.station.series import SeriesModel, SeriesPoints, fit_logistic, pchip

D = datetime(2024, 1, 1)


def day(n: float) -> datetime:
    return D + timedelta(days=n)


def pts(*pairs: tuple[float, float]) -> SeriesPoints:
    return SeriesPoints([day(a) for a, _ in pairs], [v for _, v in pairs])


def test_step_and_linear_by_hand():
    p = pts((0, 0.2), (10, 1.2))
    assert SeriesModel(p, [], "step").value(day(4)) == (0.2, "interpolated:step")
    v, o = SeriesModel(p, [], "linear").value(day(4))
    assert v == pytest.approx(0.6) and o == "interpolated:linear"
    assert SeriesModel(p, [], "linear").value(day(10)) == (1.2, "point")
    assert SeriesModel(p, [], "linear").value(day(-1)) == (0.2, "extrapolated")
    assert SeriesModel(p, [], "linear").value(day(12)) == (1.2, "extrapolated")


def test_points_at_keeps_step_parity():
    p = pts((0, 0.2), (10, 1.2))
    assert p.at(day(-3)) == 0.2
    assert p.at(day(9.9)) == 0.2
    assert p.at(day(10)) == 1.2


def test_pchip_stays_within_neighbours_and_monotone():
    x = np.array([0.0, 1.0, 2.0, 3.0, 6.0])
    y = np.array([0.0, 0.1, 1.5, 1.6, 1.6])
    xi = np.linspace(0.0, 6.0, 601)
    v = np.array([pchip(x, y, t) for t in xi])
    assert np.all(np.diff(v) >= -1e-12)  # monotone data, monotone curve
    for k in range(len(x) - 1):
        seg = v[(xi >= x[k]) & (xi <= x[k + 1])]
        assert seg.min() >= min(y[k], y[k + 1]) - 1e-12
        assert seg.max() <= max(y[k], y[k + 1]) + 1e-12
    for xk, yk in zip(x, y, strict=True):
        assert pchip(x, y, xk) == pytest.approx(yk)


def test_no_method_crosses_a_harvest():
    p = pts((0, 0.1), (20, 1.0), (40, 1.4), (50, 0.05), (70, 0.6))
    harvest = day(45)
    for m in ("step", "linear", "pchip"):
        sm = SeriesModel(p, [harvest], m)
        # Before the harvest the last value holds; after it, the next season's first.
        assert sm.value(day(44.9)) == (1.4, "extrapolated")
        assert sm.value(day(45.1)) == (0.05, "extrapolated")


def test_season_without_points_takes_the_default_or_fails():
    p = pts((0, 0.1), (20, 1.0))
    bounds = [day(30), day(60)]
    assert SeriesModel(p, bounds, "linear", default=0.3).value(day(40)) == (0.3, "default")
    v, o = SeriesModel(p, bounds, "linear").value(day(40))
    assert math.isnan(v) and o == "missing"


def test_logistic_recovers_a_synthetic_curve():
    h0, hmax, k, tm = 0.05, 2.4, 0.12, 50.0
    xs = np.arange(0.0, 110.0, 7.0)
    ys = h0 + (hmax - h0) / (1 + np.exp(-k * (xs - tm)))
    fit = fit_logistic(xs * 86400.0, ys)
    assert fit.h0 == pytest.approx(h0, abs=1e-3)
    assert fit.hmax == pytest.approx(hmax, abs=1e-3)
    assert fit.k == pytest.approx(k, rel=1e-2)
    assert fit.tm / 86400.0 == pytest.approx(tm, abs=0.1)
    assert fit.rms < 1e-3
    sm = SeriesModel(pts(*zip(xs, ys, strict=True)), [], "logistic")
    v, o = sm.value(day(51.5))
    assert o == "interpolated:logistic"
    assert v == pytest.approx(h0 + (hmax - h0) / (1 + math.exp(-k * 1.5)), abs=1e-3)
    assert sm.fit_rms(day(51.5)) == pytest.approx(fit.rms)


def test_logistic_needs_four_points():
    with pytest.raises(ValueError, match="four points"):
        SeriesModel(pts((0, 0.1), (5, 0.5), (10, 1.0)), [], "logistic").value(day(3))


def test_thermal_time_by_hand():
    # Days 0-3 at 20 °C mean, base 10: 10 GDD a day; day 1 cold (no growth).
    temps = {date(2024, 1, 1): (15.0, 25.0), date(2024, 1, 2): (0.0, 10.0)}
    temps |= {date(2024, 1, 3): (15.0, 25.0), date(2024, 1, 4): (15.0, 25.0)}
    p = pts((0, 0.0), (3, 3.0))
    sm = SeriesModel(p, [day(-1)], "thermal_time", None, {day(-1): "maize"}, {"maize": 10.0}, temps)
    # The points span 20 GDD (10 + 0 + 10): half the growth by the end of the first
    # day, none during the cold one, the rest on the third.
    v, o = sm.value(day(1))
    assert v == pytest.approx(1.5) and o == "interpolated:thermal_time"
    assert sm.value(day(1.5))[0] == pytest.approx(1.5)
    assert sm.value(day(2.5))[0] == pytest.approx(2.25)
    with pytest.raises(ValueError, match="base temperature"):
        SeriesModel(p, [day(-1)], "thermal_time", None, {day(-1): "soy"}, {}, temps).value(day(1))


def test_geometry_crop_ratios_and_data():
    canopy = SeriesModel(pts((0, 1.0), (10, 2.0)), [], "linear")
    geo = Geometry(
        {"canopy_height": _Bound(canopy, "hc")},
        by_crop={"maize": {"displacement_ratio": 0.7, "roughness_ratio": 0.1}},
    )
    g = geo.at(day(5), "maize")
    assert g["canopy_height"] == pytest.approx(1.5)
    assert g["displacement_height"] == pytest.approx(1.05)
    assert g["roughness_length"] == pytest.approx(0.15)
    assert g["origins"]["canopy_height"] == "interpolated:linear"
    assert geo.at(day(5), None)["displacement_height"] == pytest.approx(0.67 * 1.5)
    measured = geo.at(day(5), None, BiometValues({"hc": 1.8}))
    assert measured["canopy_height"] == 1.8
    assert measured["origins"]["canopy_height"] == "data"
    invalid = geo.at(day(5), None, BiometValues({"hc": math.nan}))
    assert invalid["origins"]["canopy_height"] == "interpolated:linear"


def test_geometry_without_point_or_default_is_an_error():
    canopy = SeriesModel(pts((0, 1.0)), [day(5)], "step")
    with pytest.raises(SeriesError, match="no point in the season"):
        Geometry({"canopy_height": _Bound(canopy, None)}).at(day(6), None)


# The prototype's canopy cases (plan 18, TST-8).


def test_d_and_z0_follow_the_canopy_unless_given():
    canopy = SeriesModel(pts((0, 1.0)), [], "step")
    g = Geometry({"canopy_height": _Bound(canopy, None)}).at(day(1), None)
    assert g["displacement_height"] == pytest.approx(0.67)
    assert g["roughness_length"] == pytest.approx(0.15)
    d = SeriesModel(pts((0, 0.5)), [], "step")
    given = Geometry(
        {"canopy_height": _Bound(canopy, None), "displacement_height": _Bound(d, None)}
    )
    assert given.at(day(1), None)["displacement_height"] == 0.5


def test_a_zero_canopy_gives_the_bare_ground_roughness():
    """d is zero, z0 is 1 mm: a zero roughness length leaves the footprint models
    without a value."""
    canopy = SeriesModel(pts((0, 0.0)), [], "step")
    g = Geometry({"canopy_height": _Bound(canopy, None)}).at(day(1), None)
    assert g["displacement_height"] == 0.0 and g["roughness_length"] == 0.001
    z0 = SeriesModel(pts((0, 0.02)), [], "step")
    own = Geometry({"canopy_height": _Bound(canopy, None), "roughness_length": _Bound(z0, None)})
    assert own.at(day(1), None)["roughness_length"] == 0.02
