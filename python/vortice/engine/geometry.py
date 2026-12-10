# SPDX-License-Identifier: AGPL-3.0-or-later
"""The period's canopy geometry from the station series (plan 04, STN-5): canopy
height, displacement height d, roughness length z0 and LAI, each with its origin.

Seasons start at the log's season boundaries; the crop of a season is the one sown at
its start. d and z0 have their own series when the station gives them, else come from
the canopy height through the ratios of the season's crop (`roughness.by_crop`) or the
general ones; a zero canopy height (bare ground) gives z0 = 1 mm, not zero. A series
bound to a variable uses the measured period value where valid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np

from ..config.loader import Config
from ..config.station import SEASON_BOUNDARIES, Event
from ..station.series import SeriesModel, SeriesPoints, read_points
from . import biomet

QUANTITIES = ("canopy_height", "displacement_height", "roughness_length", "lai")
Z0_BARE = 0.001  # m, the roughness length derived from a zero canopy height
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
    seasons: list[datetime] = field(default_factory=list)  # season starts

    def _value(
        self, quantity: str, t: datetime, bio: biomet.BiometValues | None
    ) -> tuple[float, str | None]:
        b = self.series[quantity]
        if b.variable is not None and bio is not None:
            v = bio.get(b.variable)
            if math.isfinite(v):
                return v, "data"
        if b.model is None:
            raise SeriesError(f"{quantity}: no valid measured value and no points")
        value, origin = b.model.value(t)
        if origin == "missing":
            raise SeriesError(
                f"{quantity}: no point in the season of {t:%Y-%m-%d %H:%M} "
                "and no processing default"
            )
        return value, origin

    def at(
        self, t: datetime, crop: str | None, bio: biomet.BiometValues | None = None
    ) -> dict[str, object]:
        """The geometry products of the period ending at `t`."""
        if t in self.seasons:  # that season starts with the next period
            t -= timedelta(microseconds=1)
        out: dict[str, object] = {}
        origins: dict[str, str | None] = {}
        if "canopy_height" in self.series:
            h, origins["canopy_height"] = self._value("canopy_height", t, bio)
        else:
            h, origins["canopy_height"] = 0.0, None
        ratios = self.by_crop.get(crop or "", {})
        for q, key, general in (
            ("displacement_height", "displacement_ratio", self.displacement_ratio),
            ("roughness_length", "roughness_ratio", self.roughness_ratio),
        ):
            if q in self.series:
                out[q], origins[q] = self._value(q, t, bio)
            elif q == "roughness_length" and h == 0.0:
                # Bare ground: the smallest roughness length instead of none.
                out[q], origins[q] = Z0_BARE, origins["canopy_height"]
            else:
                out[q], origins[q] = ratios.get(key, general) * h, origins["canopy_height"]
        if "lai" in self.series:
            out["lai"], origins["lai"] = self._value("lai", t, bio)
        out["canopy_height"] = h
        out["origins"] = origins
        out["fit_rms"] = {
            q: rms
            for q, b in self.series.items()
            if b.model is not None and (rms := b.model.fit_rms(t)) is not None
        }
        return out


def _seasons(config: Config) -> tuple[list[datetime], dict[datetime, str | None]]:
    starts: list[datetime] = []
    crops: dict[datetime, str | None] = {}
    for e in sorted(config.station.log, key=lambda e: e.time):
        if e.event in SEASON_BOUNDARIES and e.from_ is None:
            if starts and starts[-1] == e.time:
                crops[e.time] = crops[e.time] or (e.crop if e.event is Event.SOWING else None)
                continue
            starts.append(e.time)
            crops[e.time] = e.crop if e.event is Event.SOWING else None
    return starts, crops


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


def build(
    config: Config,
    bvars: list[biomet.BiometVariable],
    slow: dict[str, biomet.BiometSeries],
) -> Geometry:
    proc = config.processing.processing
    starts, crops = _seasons(config)
    geo = Geometry(
        displacement_ratio=proc.roughness.displacement_ratio,
        roughness_ratio=proc.roughness.roughness_ratio,
        by_crop=proc.roughness.by_crop,
        seasons=starts,
    )
    keys = {v.id: v.key for v in bvars}
    daily: dict[date, tuple[float, float]] | None = None
    for ser in config.station.series:
        if ser.quantity not in QUANTITIES or ser.target != "site":
            continue
        aliases = [ser.id, ser.quantity] + (["canopy"] if ser.quantity == "canopy_height" else [])
        choice = next((proc.series[a] for a in aliases if a in proc.series), None)
        method = choice.method if choice else "step"
        model = None
        if ser.file:
            pts = read_points(config.resolve(ser.file))
            if method == "thermal_time" and daily is None:
                ta = next((v for v in bvars if v.key == "ta" and v.stream in slow), None)
                daily = daily_temperature(slow[ta.stream], ta.id) if ta else {}
            model = SeriesModel(
                pts,
                starts,
                method,
                choice.default if choice else None,
                crops,
                choice.base_temperature_c if choice else {},
                daily or {},
            )
        elif choice is not None and choice.default is not None:
            model = SeriesModel(SeriesPoints([], []), starts, method, choice.default)
        variable = keys.get(ser.variable) if ser.variable else None
        if model is None and variable is None:
            continue
        geo.series[ser.quantity] = _Bound(model, variable)
    return geo
