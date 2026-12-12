# SPDX-License-Identifier: AGPL-3.0-or-later
"""Canopy height from the plantings (plan 04, STN-5).

Each planting has its own growth curve through its measured heights, starting at 0 on
its planting date. A cutting, burning or land-cover change cuts the curve; a burning
leaves 0. After its harvest only the stubble stands, until the next harvest, tillage,
burning or land-cover change. The field's height at any moment is the tallest of what
stands: the tallest elements set the aerodynamic roughness, so of two crops sharing
the field the taller one gives the height (and its d and z0 ratios).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from ..config.station import Entry, Event, Planting
from .series import SeriesModel, SeriesPoints

_CUTS = frozenset({Event.CUTTING, Event.BURNING, Event.LAND_COVER_CHANGE})
_CLEARS = frozenset({Event.TILLAGE, Event.BURNING, Event.LAND_COVER_CHANGE})


@dataclass(frozen=True)
class CanopyValue:
    """The canopy of one period."""

    height: float  # m; NaN when a standing crop has no height to give
    origin: str  # as a series origin, or "stubble", "bare"
    crop: str | None  # the crop that sets the height
    planting: str | None
    standing: tuple[str, ...]  # the planting ids on the field


def _events(log: list[Entry], kinds: frozenset[Event]) -> list[tuple[datetime, Event]]:
    return sorted((e.time, e.event) for e in log if e.event in kinds and e.from_ is None)


@dataclass
class Canopy:
    plantings: list[Planting]
    log: list[Entry]
    method: str = "linear"
    default: float | None = None
    base_temperature_c: dict[str, float] = field(default_factory=dict)
    daily_t: dict[date, tuple[float, float]] = field(default_factory=dict)
    _models: dict[str, SeriesModel] = field(default_factory=dict)

    def cuts(self, p: Planting) -> list[tuple[datetime, Event]]:
        """The log events that cut the growth curve of `p`."""
        start, end = p.start, p.end
        return [
            (t, e)
            for t, e in _events(self.log, _CUTS)
            if (start is None or t > start) and (end is None or t < end)
        ]

    def model(self, p: Planting) -> SeriesModel:
        """The growth curve of `p`; its planting date and burnings are points at 0."""
        if p.id not in self._models:
            points = {h.time: h.height_m for h in p.heights}
            cuts = self.cuts(p)
            if points:  # a planting never measured has no curve at all
                if p.start is not None:
                    points.setdefault(p.start, 0.0)
                for t, e in cuts:
                    if e is Event.BURNING:
                        points.setdefault(t, 0.0)
            times = sorted(points)
            self._models[p.id] = SeriesModel(
                SeriesPoints(times, [points[t] for t in times]),
                [t for t, _ in cuts],
                self.method,
                self.default,
                base_temperature_c=self.base_temperature_c,
                daily_t=self.daily_t,
                crop=p.crop,
            )
        return self._models[p.id]

    def fit_rms(self, t: datetime, planting: str | None) -> float | None:
        model = self._models.get(planting or "")
        return None if model is None else model.fit_rms(t)

    def _stubble(self, t: datetime) -> tuple[float, Planting] | None:
        """What the last harvest before the period ending at `t` left standing."""
        harvested = [(p.end, p) for p in self.plantings if p.end is not None and p.end < t]
        if not harvested:
            return None
        when, last = max(harvested, key=lambda x: x[0])
        if any(when <= c < t for c, _ in _events(self.log, _CLEARS)):
            return None
        return (last.stubble_height_m, last) if last.stubble_height_m > 0.0 else None

    def at(self, t: datetime) -> CanopyValue:
        """The canopy of the period ending at `t`."""
        here = [p for p in self.plantings if p.standing(t)]
        ids = tuple(p.id for p in here)
        found: list[tuple[float, str, Planting]] = []
        for p in here:
            model = self.model(p)
            # A cut at `t` applies from the next period on.
            u = t - timedelta(microseconds=1) if t in model.boundaries else t
            h, origin = model.value(u)
            if origin == "missing":
                return CanopyValue(math.nan, origin, p.crop, p.id, ids)
            found.append((h, origin, p))
        if (left := self._stubble(t)) is not None:
            found.append((left[0], "stubble", left[1]))
        if not found:
            return CanopyValue(0.0, "bare", None, None, ids)
        h, origin, p = max(found, key=lambda x: x[0])  # ties: the first, a standing crop
        return CanopyValue(h, origin, p.crop, p.id, ids)

    def season_starts(self) -> list[datetime]:
        """Where a station series of the same field (LAI, d, z0) starts anew: the cuts,
        the harvests and the plantings into a bare field. A crop sown into a standing
        one does not break the standing crop's curve."""
        starts = {t for t, _ in _events(self.log, _CUTS)}
        for p in self.plantings:
            if p.end is not None:
                starts.add(p.end)
            if p.start is not None and not any(
                q is not p and q.standing(p.start) for q in self.plantings
            ):
                starts.add(p.start)
        return sorted(starts)
