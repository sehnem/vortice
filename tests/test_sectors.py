# SPDX-License-Identifier: AGPL-3.0-or-later
from vortice.engine.settings import _interval


def _inside(sectors, wd: float) -> bool:
    return any(a < wd < b for a, b in sectors)


def test_a_sector_across_north_is_split():
    s = _interval(350.0, 10.0)
    assert _inside(s, 355.0) and _inside(s, 0.0) and _inside(s, 5.0)
    assert not _inside(s, 20.0) and not _inside(s, 340.0)


def test_a_plain_sector_keeps_its_open_ends():
    s = _interval(150.0, 190.0)
    assert _inside(s, 170.0) and not _inside(s, 150.0) and not _inside(s, 190.0)


def test_mast_half_width_wraps_around():
    # A mast at 5° with a 20° half width spans 345°..25°.
    s = _interval(5.0 - 20.0, 5.0 + 20.0)
    assert _inside(s, 350.0) and _inside(s, 20.0) and not _inside(s, 30.0)


def test_an_empty_sector_excludes_nothing():
    assert _interval(90.0, 90.0) == ()


def _excluded(*sectors, obstacles=(), mast_azimuth=None, north=90.0):
    from types import SimpleNamespace as NS

    from vortice.config.processing import WindSector
    from vortice.engine.settings import excluded_sectors

    cfg = NS(
        processing=NS(filters=NS(wind_direction=NS(exclude=[WindSector(**s) for s in sectors])))
    )
    state = NS(
        positions={"sonic": NS(mast_azimuth_deg=mast_azimuth, north_offset_deg=north)},
        obstacles={f"o{k}": NS(from_deg=a, to_deg=b) for k, (a, b) in enumerate(obstacles)},
    )
    return excluded_sectors(cfg, state, "sonic")  # type: ignore[arg-type]


def test_every_obstacle_in_place_is_excluded_widened_by_the_half_width():
    s = _excluded({"sector": "obstacles", "half_width_deg": 5.0}, obstacles=[(10, 20), (350, 356)])
    assert _inside(s, 7.0) and _inside(s, 24.0) and not _inside(s, 26.0)
    assert _inside(s, 346.0) and _inside(s, 359.0) and _inside(s, 0.0) and not _inside(s, 340.0)
    assert _excluded({"sector": "obstacles"}) == ()  # no obstacle, nothing excluded


def test_the_mast_is_behind_the_sonic_by_default():
    s = _excluded({"sector": "mast", "half_width_deg": 10.0}, north=90.0)
    assert _inside(s, 270.0) and not _inside(s, 90.0)
    s = _excluded({"sector": "mast", "half_width_deg": 10.0}, mast_azimuth=0.0)
    assert _inside(s, 5.0) and _inside(s, 355.0) and not _inside(s, 270.0)
