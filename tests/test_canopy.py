# SPDX-License-Identifier: AGPL-3.0-or-later
"""Canopy height from crop plantings (plan 04, STN-5), and what the processing makes
of it."""

from __future__ import annotations

import math
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

import vortice
from vortice.config.station import Station
from vortice.engine.biomet import BiometValues
from vortice.engine.geometry import Geometry, SeriesError, _Bound
from vortice.station.canopy import Canopy
from vortice.station.history import history
from vortice.station.series import SeriesModel, SeriesPoints
from vortice.station.state import replay

DATA = Path(__file__).parent / "data/ci_cs120"
D = datetime(2024, 1, 1)


def day(n: float) -> datetime:
    return D + timedelta(days=n)


def planting(ident: str, planted: float | None, harvested: float | None, *heights, **kw) -> dict:
    return {
        "id": ident,
        "crop": kw.pop("crop", ident),
        "planted": None if planted is None else day(planted),
        "harvested": None if harvested is None else day(harvested),
        "heights": [{"at": day(at), "height_m": h} for at, h in heights],
        **kw,
    }


def station(*plantings: dict, log: list[dict] | None = None, series: list | None = None):
    crops = {p["crop"]: {"name": p["crop"].title()} for p in plantings}
    return Station.model_validate(
        {
            "site": {"name": "T", "latitude_deg": 0, "longitude_deg": 0, "altitude_m": 0},
            "crops": crops,
            "plantings": list(plantings),
            "series": series or [],
            "log": [{"at": day(-100), "event": "installation"}, *(log or [])],
        }
    )


def canopy(*plantings: dict, log: list[dict] | None = None, **kw) -> Canopy:
    s = station(*plantings, log=log)
    return Canopy(s.plantings, s.log, **kw)


def height(c: Canopy, n: float) -> tuple[float, str, str | None]:
    v = c.at(day(n))
    return round(v.height, 6), v.origin, v.crop


def test_a_crop_grows_from_zero_and_leaves_bare_ground():
    c = canopy(planting("soy", 10, 100, (30, 0.4), (60, 0.9)))
    assert height(c, 5) == (0.0, "bare", None)
    assert height(c, 10) == (0.0, "bare", None)  # the period before the planting
    assert height(c, 20) == (0.2, "interpolated:linear", "soy")
    assert height(c, 45) == (0.65, "interpolated:linear", "soy")
    assert height(c, 100) == (0.9, "extrapolated", "soy")  # still there at the harvest
    assert height(c, 100.1) == (0.0, "bare", None)


def test_the_step_method_holds_the_last_height():
    c = canopy(planting("soy", 10, 100, (30, 0.4)), method="step")
    assert height(c, 20) == (0.0, "interpolated:step", "soy")
    assert height(c, 31) == (0.4, "extrapolated", "soy")


def test_stubble_stands_until_tillage_or_the_next_harvest():
    wheat = planting("wheat", 0, 90, (60, 0.8), stubble_height_m=0.2)
    c = canopy(wheat, log=[{"at": day(120), "event": "tillage"}])
    assert height(c, 100) == (0.2, "stubble", "wheat")
    assert height(c, 130) == (0.0, "bare", None)
    next_one = planting("soy", 100, 200, (150, 1.0))
    c = canopy(wheat, next_one)
    # No-till: the stubble stands while the new crop is lower, then the crop rules.
    assert height(c, 105) == (0.2, "stubble", "wheat")
    assert height(c, 150) == (1.0, "point", "soy")
    assert height(c, 210) == (0.0, "bare", None)  # the new harvest flattened it


def test_two_crops_on_the_field_the_taller_one_gives_the_height():
    soy = planting("soy", 0, 110, (90, 0.9))
    maize = planting("maize", 80, 220, (110, 0.3), (160, 2.0))
    c = canopy(soy, maize)
    assert height(c, 90) == (0.9, "point", "soy")
    assert c.at(day(90)).standing == ("soy", "maize")
    assert height(c, 111)[2] == "maize"  # soy harvested: maize alone
    assert height(c, 111)[0] == pytest.approx(0.334)
    assert height(c, 160) == (2.0, "point", "maize")


def test_a_permanent_vegetation_is_cut_and_burned():
    grass = planting("pampa", None, None, (0, 0.6), (100, 1.2), (150, 0.2), (200, 0.7))
    grass["permanent"] = True
    log = [{"at": day(150), "event": "cutting"}, {"at": day(300), "event": "burning"}]
    grass["heights"].append({"at": day(360), "height_m": 0.5})
    c = canopy(grass, log=log)
    assert height(c, -30) == (0.6, "extrapolated", "pampa")  # older than the record
    assert height(c, 150) == (1.2, "extrapolated", "pampa")  # not yet cut
    assert height(c, 175) == (0.45, "interpolated:linear", "pampa")  # regrowth
    assert height(c, 299) == (0.7, "extrapolated", "pampa")
    assert height(c, 301)[0] == pytest.approx(0.5 / 60, abs=1e-6)  # from 0 after the fire


def test_a_crop_without_a_height_is_missing_unless_defaulted():
    bare = planting("soy", 10, 100)
    assert math.isnan(canopy(bare).at(day(20)).height)
    assert height(canopy(bare, default=0.5), 20) == (0.5, "default", "soy")
    cut = planting("hay", 0, None, (20, 0.4), permanent=True)
    c = canopy(cut, log=[{"at": day(30), "event": "cutting"}])
    assert c.at(day(40)).origin == "missing"


def test_the_geometry_follows_the_crop_that_gives_the_height():
    c = canopy(planting("maize", 0, 50, (20, 2.0)))
    geo = Geometry(canopy=c, by_crop={"maize": {"displacement_ratio": 0.7}})
    g = geo.at(day(20))
    assert g["displacement_height"] == pytest.approx(1.4)
    assert g["roughness_length"] == pytest.approx(0.3)
    assert g["crop"] == "maize" and g["origins"]["displacement_height"] == "point"
    bare = geo.at(day(60))
    assert (bare["canopy_height"], bare["displacement_height"]) == (0.0, 0.0)
    assert bare["roughness_length"] == 0.001
    # A seedling is not smoother than the soil it grows in.
    assert geo.at(day(0.01))["roughness_length"] == 0.001


def test_a_measured_height_wins_and_a_missing_one_is_an_error():
    c = canopy(planting("soy", 0, 50))
    geo = Geometry({"canopy_height": _Bound(None, "hc")}, canopy=c)
    assert geo.at(day(10), BiometValues({"hc": 0.3}))["origins"]["canopy_height"] == "data"
    with pytest.raises(SeriesError, match="has no height"):
        geo.at(day(10))
    # Between crops the field is bare whether or not the ranger reports.
    assert geo.at(day(60))["canopy_height"] == 0.0


def test_lai_is_zero_on_a_bare_field_and_empty_for_an_unmeasured_crop():
    c = canopy(planting("a", 0, 50, (20, 1.0)), planting("b", 100, 150, (120, 1.0)))
    lai = SeriesModel(SeriesPoints([day(20)], [3.0]), c.season_starts(), "step")
    geo = Geometry({"lai": _Bound(lai, None)}, canopy=c, seasons=c.season_starts())
    assert geo.at(day(30))["lai"] == 3.0
    assert geo.at(day(70))["lai"] == 0.0
    assert math.isnan(geo.at(day(130))["lai"])


def test_a_relay_planting_does_not_break_the_standing_crop_series():
    c = canopy(planting("soy", 0, 110), planting("maize", 80, 220))
    assert c.season_starts() == [day(0), day(110), day(220)]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (planting("a", None, 10), "needs `planted`"),
        (planting("a", 10, 10), "after `planted`"),
        (planting("a", 10, 20, (5, 1.0)), "outside"),
        (planting("a", 10, 20, (15, 1.0), (15, 1.1)), "two heights"),
        (planting("a", 10, 20, (15, -1.0)), "greater than or equal to 0"),
    ],
)
def test_impossible_plantings_are_refused(bad: dict, message: str):
    with pytest.raises(ValueError, match=message):
        station(bad)


def test_a_planting_needs_a_declared_crop_and_replaces_the_height_file():
    data = station(planting("a", 0, 10)).model_dump()
    with pytest.raises(ValueError, match="not declared"):
        Station.model_validate({**data, "crops": {}})
    with pytest.raises(ValueError, match="not to a file"):
        station(planting("a", 0, 10), series=[{"id": "canopy", "file": "canopy.csv"}])


def test_plantings_change_the_station_state():
    s = station(planting("soy", 10, 100), planting("maize", 80, 220))
    tl = replay(s)
    assert [tl.during(day(n)).crops for n in (5, 50, 90, 150, 300)] == [
        (),
        ("soy",),
        ("soy", "maize"),
        ("maize",),
        (),
    ]
    assert tl.during(day(100)).crops == ("soy", "maize")  # the period before the harvest
    assert len({tl.during(day(n)).digest for n in (5, 50, 90, 150)}) == 4
    text = "\n".join(history(s))
    assert "planting soy (soy)" in text and "harvest maize (maize)" in text


TOML = """
[crops.soy]
name = "Soybean"

[[plantings]]
id = "soy-2025"
crop = "soy"
planted = 2025-01-15T12:30:00
harvested = 2025-01-15T13:30:00
stubble_height_m = 0.1
permanent = false
heights = [{ at = 2025-01-15T13:30:00, height_m = 1.0 }]
"""


def test_a_run_uses_the_height_of_each_period(tmp_path: Path):
    root = tmp_path / "site"
    shutil.copytree(DATA, root)
    st = root / "station.toml"
    text = st.read_text().replace(
        'series = [\n    { id = "canopy", quantity = "canopy_height", file = "canopy.csv" },\n]\n',
        "",
    )
    st.write_text(text + TOML)
    proc = root / "processing.toml"
    proc.write_text(proc.read_text().replace('[processing.series.canopy]\nmethod = "step"\n', ""))
    window = vortice.Periods(datetime(2025, 1, 15, 12), datetime(2025, 1, 15, 13, 30))
    vortice.run(vortice.load(proc), periods=window, output=tmp_path / "out")
    periods = pl.read_parquet(tmp_path / "out" / "periods.parquet")
    rows = (
        pl.read_parquet(tmp_path / "out" / "fluxes.parquet")
        .join(periods.select("period_start", "status"), on="period_start")
        .sort("period_start")
    )
    got = {
        r["period_start"].strftime("%H:%M"): (
            r["status"],
            round(r["canopy_height"], 3),
            round(r["displacement_height"], 4),
            round(r["roughness_length"], 4),
        )
        for r in rows.iter_rows(named=True)
    }
    # Bare before the planting, growing linearly (the default), stubble after harvest.
    assert got == {
        "12:00": ("ok", 0.0, 0.0, 0.001),
        "12:30": ("ok", 0.5, 0.335, 0.075),
        "13:00": ("ok", 1.0, 0.67, 0.15),
        "13:30": ("ok", 0.1, 0.067, 0.015),
    }
    table = vortice.timeline(vortice.load(proc), window.start, window.end)
    assert table["canopy_height_m"].to_list() == rows["canopy_height"].to_list()
    assert table["crop"].to_list() == [None, "soy", "soy", None]
