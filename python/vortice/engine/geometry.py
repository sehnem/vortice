# SPDX-License-Identifier: AGPL-3.0-or-later
"""The period's canopy geometry from the station series (plan 04, STN-5): canopy
height, displacement height d, roughness length z0 and LAI, each with its origin.

The canopy height comes from the station's plantings (`station.canopy`) or, without
them, from its canopy series; a variable that measures it wins where valid. d and z0
have their own series when the station gives them, else come from the canopy height
through the ratios of the crop that sets it (`roughness.by_crop`) or the general ones;
z0 is never below the 1 mm of bare soil. Without a series of their own, a bare field
has no LAI and no d.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np

from ..config.loader import Config
from ..config.station import SEASON_BOUNDARIES
from ..station.canopy import Canopy, CanopyValue
from ..station.series import SeriesModel, SeriesPoints, read_points
from . import biomet

QUANTITIES = ("canopy_height", "displacement_height", "roughness_length", "lai")
Z0_BARE = 0.001  # m, the roughness length of bare soil: the floor of z0
_T0 = 273.15


class SeriesError(ValueError):
    """A period the series cannot give a value for."""


@dataclass
class _Bound:
    model: SeriesModel | None
    variable: str | None  # the biomet key of the measuring variable


@dataclass
class Geometry:
    series: dict[str, _Bound] = field(default_factory=dict)
    displacement_ratio: float = 0.67
    roughness_ratio: float = 0.15
    by_crop: dict[str, dict[str, float]] = field(default_factory=dict)
    seasons: list[datetime] = field(default_factory=list)  # season starts of the series
    canopy: Canopy | None = None  # the plantings, when the station has them

    def _measured(self, quantity: str, bio: biomet.BiometValues | None) -> float | None:
        b = self.series.get(quantity)
        if b is None or b.variable is None or bio is None:
            return None
        v = bio.get(b.variable)
        return v if math.isfinite(v) else None

    def _value(
        self, quantity: str, t: datetime, bio: biomet.BiometValues | None
    ) -> tuple[float, str | None]:
        if (v := self._measured(quantity, bio)) is not None:
            return v, "data"
        b = self.series[quantity]
        if b.model is None:
            raise SeriesError(f"{quantity}: no valid measured value and no points")
        if t in self.seasons:  # that season starts with the next period
            t -= timedelta(microseconds=1)
        value, origin = b.model.value(t)
        if origin == "missing":
            raise SeriesError(
                f"{quantity}: no point in the season of {t:%Y-%m-%d %H:%M} "
                "and no processing default"
            )
        return value, origin

    def _height(
        self, t: datetime, bio: biomet.BiometValues | None
    ) -> tuple[float, str | None, CanopyValue | None]:
        if self.canopy is None:
            if "canopy_height" not in self.series:
                return 0.0, None, None
            h, origin = self._value("canopy_height", t, bio)
            return h, origin, None
        c = self.canopy.at(t)
        if (v := self._measured("canopy_height", bio)) is not None:
            return v, "data", c
        if c.origin == "missing":
            raise SeriesError(
                f"canopy_height: the crop {c.crop!r} has no height for "
                f"{t:%Y-%m-%d %H:%M} and no processing default"
            )
        return c.height, c.origin, c

    def at(self, t: datetime, bio: biomet.BiometValues | None = None) -> dict[str, object]:
        """The geometry products of the period ending at `t`."""
        out: dict[str, object] = {}
        origins: dict[str, str | None] = {}
        h, origins["canopy_height"], c = self._height(t, bio)
        bare = c is not None and c.origin == "bare"
        ratios = self.by_crop.get((c.crop if c else None) or "", {})
        for q, key, general in (
            ("displacement_height", "displacement_ratio", self.displacement_ratio),
            ("roughness_length", "roughness_ratio", self.roughness_ratio),
        ):
            floor = Z0_BARE if q == "roughness_length" else 0.0
            if q in self.series:
                try:
                    out[q], origins[q] = self._value(q, t, bio)
                    continue
                except SeriesError:
                    if not bare:
                        raise
            out[q] = max(ratios.get(key, general) * h, floor)
            origins[q] = origins["canopy_height"]
        if "lai" in self.series:
            try:
                out["lai"], origins["lai"] = self._value("lai", t, bio)
            except SeriesError:
                if c is None:
                    raise
                # LAI enters no flux: a crop without one leaves it empty.
                out["lai"] = 0.0 if bare else math.nan
                origins["lai"] = "bare" if bare else None
        out["canopy_height"] = h
        out["crop"] = c.crop if c else None
        out["origins"] = origins
        rms = {
            q: r
            for q, b in self.series.items()
            if b.model is not None and (r := b.model.fit_rms(t)) is not None
        }
        grown = self.canopy.fit_rms(t, c.planting) if self.canopy and c else None
        if grown is not None:
            rms["canopy_height"] = grown
        out["fit_rms"] = rms
        return out


def daily_temperature(series: biomet.BiometSeries, var: str) -> dict[date, tuple[float, float]]:
    """(Tmin, Tmax) per calendar day in °C from a slow stream's air temperature (K);
    each record counts on the day its interval ends."""
    out: dict[date, tuple[float, float]] = {}
    x = series.values.get(var)
    if x is None:
        return out
    days = series.ends.astype("datetime64[us]").astype("datetime64[D]")
    for d in np.unique(days):
        v = x[days == d]
        v = v[np.isfinite(v)]
        if v.size:
            out[d.astype(date)] = (float(v.min()) - _T0, float(v.max()) - _T0)
    return out


def _canopy_choice(config: Config):
    """The processing's method for the canopy height, under any of its names."""
    series = config.processing.processing.series
    aliases = [x.id for x in config.station.series if x.quantity == "canopy_height"]
    return next((series[a] for a in [*aliases, "canopy_height", "canopy"] if a in series), None)


def build(
    config: Config,
    bvars: list[biomet.BiometVariable],
    slow: dict[str, biomet.BiometSeries],
) -> Geometry:
    proc = config.processing.processing
    daily: dict[date, tuple[float, float]] | None = None

    def temperatures() -> dict[date, tuple[float, float]]:
        nonlocal daily
        if daily is None:
            ta = next((v for v in bvars if v.key == "ta" and v.stream in slow), None)
            daily = daily_temperature(slow[ta.stream], ta.id) if ta else {}
        return daily

    canopy = None
    if config.station.plantings:
        choice = _canopy_choice(config)
        method = (choice.method if choice else None) or "linear"
        canopy = Canopy(
            config.station.plantings,
            config.station.log,
            method,
            choice.default if choice else None,
            choice.base_temperature_c if choice else {},
            temperatures() if method == "thermal_time" else {},
        )
        starts = canopy.season_starts()
    else:
        starts = sorted(
            {e.time for e in config.station.log if e.event in SEASON_BOUNDARIES and e.from_ is None}
        )
    geo = Geometry(
        displacement_ratio=proc.roughness.displacement_ratio,
        roughness_ratio=proc.roughness.roughness_ratio,
        by_crop=proc.roughness.by_crop,
        seasons=starts,
        canopy=canopy,
    )
    # The crop of each series season: the one sown last when it starts.
    crops: dict[datetime, str | None] = {}
    for t in starts:
        sown = [
            (p.start or datetime.min, p.crop)
            for p in config.station.plantings
            if p.standing(t + timedelta(microseconds=1))
        ]
        crops[t] = max(sown)[1] if sown else None
    keys = {v.id: v.key for v in bvars}
    for ser in config.station.series:
        if ser.quantity not in QUANTITIES or ser.target != "site":
            continue
        aliases = [ser.id, ser.quantity] + (["canopy"] if ser.quantity == "canopy_height" else [])
        choice = next((proc.series[a] for a in aliases if a in proc.series), None)
        method = (choice.method if choice else None) or "step"
        model = None
        if ser.file:
            model = SeriesModel(
                read_points(config.resolve(ser.file)),
                starts,
                method,
                choice.default if choice else None,
                crops,
                choice.base_temperature_c if choice else {},
                temperatures() if method == "thermal_time" else {},
            )
        elif choice is not None and choice.default is not None and canopy is None:
            model = SeriesModel(SeriesPoints([], []), starts, method, choice.default)
        variable = keys.get(ser.variable) if ser.variable else None
        if model is None and variable is None:
            continue
        geo.series[ser.quantity] = _Bound(model, variable)
    return geo
