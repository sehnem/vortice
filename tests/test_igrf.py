# SPDX-License-Identifier: AGPL-3.0-or-later
"""IGRF-14 declination (plan 04, STN-9) against the British Geological Survey's IGRF-14
web service (geomag.bgs.ac.uk/web_service/GMModels/igrf/14, read 2026-12-04), which
reports declination to 0.001° and components to 1 nT."""

from __future__ import annotations

from datetime import datetime

import pytest

from vortice.station.igrf import decimal_year, declination_deg, field

# (lat, lon, altitude km, date) → (declination °, X, Y, Z nT)
REFERENCE = [
    ((40.0, -105.0, 1.6, datetime(2025, 1, 1)), (7.664, 20576, 2769, 46914)),
    ((0.0, 0.0, 0.0, datetime(2020, 1, 1)), (-4.660, 27539, -2245, -16009)),
    ((60.0, 10.0, 0.0, datetime(2027, 6, 1)), (4.949, 15053, 1304, 49354)),
]


@pytest.mark.parametrize(("where", "expected"), REFERENCE)
def test_matches_the_bgs_igrf14_service(where, expected):
    lat, lon, alt_km, t = where
    d, x, y, z = expected
    assert declination_deg(lat, lon, alt_km * 1000.0, t) == pytest.approx(d, abs=0.0006)
    gx, gy, gz = field(lat, lon, alt_km, decimal_year(t))
    # The service rounds to whole nT.
    for got, want in ((gx, x), (gy, y), (gz, z)):
        assert abs(got - want) <= 1.0


def test_outside_the_model_asks_for_a_declared_value():
    with pytest.raises(ValueError, match="magnetic_declination_deg"):
        declination_deg(0.0, 0.0, 0.0, datetime(2031, 1, 1))


def test_decimal_year():
    assert decimal_year(datetime(2024, 1, 1)) == 2024.0
    assert decimal_year(datetime(2024, 7, 2)) == pytest.approx(2024.5, abs=1e-9)  # leap year


def _site(declared):
    from types import SimpleNamespace as NS

    site = NS(latitude_deg=40.0, longitude_deg=-105.0, altitude_m=1600.0)
    site.magnetic_declination_deg = declared
    return NS(site=site)


def test_a_magnetic_north_takes_the_declared_or_the_igrf_declination():
    from vortice.engine.settings import declination

    t = datetime(2025, 1, 1, 12)
    assert declination(_site(None), "true", t) == (0.0, None)  # type: ignore[arg-type]
    assert declination(_site(-3.5), "magnetic", t) == (-3.5, "declared")  # type: ignore[arg-type]
    d, origin = declination(_site(None), "magnetic", t)  # type: ignore[arg-type]
    assert origin == "igrf" and d == pytest.approx(7.664, abs=0.0006)
