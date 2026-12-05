# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two-dimensional footprint and footprint climatology (Kljun et al. 2015; plan 11,
QC-6b; Flux Suite U14).

A period's footprint on a common grid, metres, north-up, the tower at the origin:
the crosswind-integrated footprint (the 1-D FFP, `footprint.kljun_15`) spread across
the wind by a Gaussian of width

    sigma_y = sigma_y* / p * zm sigma_v / u*,  sigma_y* = 2.17 sqrt(1.66 X*^2 / (1 + 20 X*)),

p = min(1, 1e-5 |zm/L|^-1 + 0.80) (unstable or near neutral, |L| >= 5000 m) or
+ 0.55 (stable), and turned upwind into the mean wind direction. The climatology is
the mean of the selected periods' footprints, normalised to integrate to 1 over the
grid; the contour of level R encloses the smallest area holding R of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .footprint import _FFP_A, _FFP_B, _FFP_C, _FFP_D, _FFP_K

_AC, _BC, _CC = 2.17, 1.66, 20.0
_NEUTRAL_L = 5000.0


@dataclass(frozen=True)
class Grid:
    extent_m: float = 1000.0
    resolution_m: float = 5.0

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        n = round(2 * self.extent_m / self.resolution_m) + 1
        x = np.linspace(-self.extent_m, self.extent_m, n)
        return x, x.copy()


def validity(
    ustar: float, mo_length: float, ws: float, sigma_v: float, zm: float, h: float
) -> str | None:
    """Why the parameterization doesn't apply, or None."""
    vals = (ustar, mo_length, ws, sigma_v, zm, h)
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
        return "missing_input"
    if ustar < 0.1:
        return "ustar_too_low"
    if zm <= 0.0 or ws <= 0.0 or sigma_v <= 0.0:
        return "missing_input"
    if zm / mo_length < -15.5:
        return "outside_validity"
    if zm > 0.8 * h:
        return "outside_validity"
    return None


def footprint_2d(
    zm: float,
    ustar: float,
    mo_length: float,
    ws: float,
    sigma_v: float,
    wind_dir_deg: float,
    h: float,
    grid: Grid,
) -> np.ndarray:
    """The footprint density on the grid, m-2 (rows: north, columns: east)."""
    east, north = grid.axes()
    ee, nn = np.meshgrid(east, north)
    th = math.radians(wind_dir_deg)
    # Upwind distance along the direction the wind comes from, and crosswind offset.
    x = ee * math.sin(th) + nn * math.cos(th)
    y = ee * math.cos(th) - nn * math.sin(th)
    scale = (1.0 - zm / h) / (zm * _FFP_K * ws / ustar)  # dX*/dx
    xs = x * scale
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        dx = xs - _FFP_D
        fy = (
            np.where(
                dx > 0.0,
                _FFP_A * np.abs(dx) ** _FFP_B * np.exp(-_FFP_C / np.where(dx > 0, dx, 1.0)),
                0.0,
            )
            * scale
        )
        sys = _AC * np.sqrt(_BC * xs**2 / (1.0 + _CC * np.where(xs > 0, xs, 0.0)))
    near = 0.80 if mo_length <= 0.0 or mo_length >= _NEUTRAL_L else 0.55
    p = min(1.0, 1e-5 / abs(zm / mo_length) + near) if mo_length != 0.0 else 1.0
    sigma_y = sys / p * zm * sigma_v / ustar
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        dy = np.exp(-(y**2) / (2.0 * sigma_y**2)) / (math.sqrt(2.0 * math.pi) * sigma_y)
    f = np.where((x > 0.0) & (sigma_y > 0.0), fy * dy, 0.0)
    return np.nan_to_num(f)


@dataclass
class Climatology:
    east: np.ndarray
    north: np.ndarray
    density: np.ndarray  # m-2, integrates to 1 over the grid
    contours: dict[float, list[np.ndarray]]  # level -> closed (east, north) polygons
    used: list[datetime]
    rejected: list[tuple[datetime, str]] = field(default_factory=list)
    boundary_layer_height_origin: str = ""


def level_threshold(f: np.ndarray, cell: float, level: float) -> float:
    """The density whose upper set holds `level` of the total."""
    v = np.sort(f.ravel())[::-1]
    c = np.cumsum(v) * cell
    i = int(np.searchsorted(c, level * c[-1]))
    return float(v[min(i, len(v) - 1)])


def _segments(f: np.ndarray, x: np.ndarray, y: np.ndarray, t: float) -> list[tuple]:
    """Marching squares: the iso-line f = t as segments between cell-edge crossings."""
    segs = []

    def cross(a, b, pa, pb):
        r = (t - a) / (b - a) if b != a else 0.5
        return (pa[0] + r * (pb[0] - pa[0]), pa[1] + r * (pb[1] - pa[1]))

    ny, nx = f.shape
    for j in range(ny - 1):
        for i in range(nx - 1):
            c = [f[j, i], f[j, i + 1], f[j + 1, i + 1], f[j + 1, i]]
            idx = sum(1 << k for k, v in enumerate(c) if v >= t)
            if idx in (0, 15):
                continue
            p = [(x[i], y[j]), (x[i + 1], y[j]), (x[i + 1], y[j + 1]), (x[i], y[j + 1])]
            edges = []
            for k in range(4):
                a, b = k, (k + 1) % 4
                if (c[a] >= t) != (c[b] >= t):
                    edges.append(cross(c[a], c[b], p[a], p[b]))
            for k in range(0, len(edges) - 1, 2):
                segs.append((edges[k], edges[k + 1]))
    return segs


def _chain(segs: list[tuple]) -> list[np.ndarray]:
    """Segments joined end to end into polylines (closed when the iso-line is)."""

    def key(pt):
        return (round(pt[0], 6), round(pt[1], 6))

    ends: dict = {}
    for s in segs:
        for pt in s:
            ends.setdefault(key(pt), []).append(s)
    used: set[int] = set()
    out = []
    for s in segs:
        if id(s) in used:
            continue
        used.add(id(s))
        line = [s[0], s[1]]
        extended = True
        while extended:
            extended = False
            for nxt in ends.get(key(line[-1]), []):
                if id(nxt) in used:
                    continue
                used.add(id(nxt))
                line.append(nxt[1] if key(nxt[0]) == key(line[-1]) else nxt[0])
                extended = True
                break
        out.append(np.array(line))
    return out


def contours(f: np.ndarray, east: np.ndarray, north: np.ndarray, level: float) -> list[np.ndarray]:
    cell = (east[1] - east[0]) * (north[1] - north[0])
    t = level_threshold(f, cell, level)
    return _chain(_segments(f, east, north, t))


def climatology(
    periods: list[dict], grid: Grid, levels: tuple[float, ...] = (0.5, 0.8, 0.9)
) -> Climatology:
    """Each period: `period_start, zm, ustar, mo_length, ws, sigma_v, wind_dir, h`
    (h may be None with `h_reason`)."""
    east, north = grid.axes()
    total = np.zeros((len(north), len(east)))
    cell = grid.resolution_m**2
    used, rejected = [], []
    for p in periods:
        if p.get("h") is None:
            rejected.append((p["period_start"], p.get("h_reason", "missing_boundary_layer_height")))
            continue
        why = validity(p["ustar"], p["mo_length"], p["ws"], p["sigma_v"], p["zm"], p["h"])
        if why is None and (p.get("wind_dir") is None or math.isnan(p["wind_dir"])):
            why = "missing_input"
        if why is not None:
            rejected.append((p["period_start"], why))
            continue
        f = footprint_2d(
            p["zm"], p["ustar"], p["mo_length"], p["ws"], p["sigma_v"], p["wind_dir"], p["h"], grid
        )
        s = f.sum() * cell
        if s <= 0.0:
            rejected.append((p["period_start"], "footprint_outside_grid"))
            continue
        total += f / s
        used.append(p["period_start"])
    if used:
        total /= len(used)
    lines = {lv: contours(total, east, north, lv) for lv in levels} if used else {}
    return Climatology(east, north, total, lines, used, rejected)
