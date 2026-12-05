# SPDX-License-Identifier: AGPL-3.0-or-later
"""Planar fit (Wilczak et al. 2001; van Dijk et al. 2004, sect. 3.2.5): one plane per
wind sector, fitted to the periods' mean winds in a pass before the run, then used to
rotate each period by the plane of its sector (plan 08, COR-8).

The mean wind of a period for the fit is taken after the screening that matters for
the wind alone: a physical clean-up, elimination of incomplete variables, the
diagnostics, the sonic offsets, absolute limits and despiking, elimination again.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..config.processing import PlanarFit, Processing
from ..data.roles import Role
from ..engine.state import PeriodState, Skip
from . import raw, rotation, screening, sonic

MAX_HORIZONTAL_WIND = 20.0  # m s-1, periods above are left out of the fit
_TEMPERATURES = (
    Role.SONIC_TEMPERATURE,
    Role.CELL_TEMPERATURE_IN,
    Role.CELL_TEMPERATURE_OUT,
    Role.AIR_TEMPERATURE,
)
_WINDS = (Role.WIND_U, Role.WIND_V, Role.WIND_W)


@dataclass(frozen=True)
class PlanarFitData:
    """The fitted planes: per sector its end angle, whether it was excluded, how many
    periods fell in it, whether it has a plane (fitted or filled from a neighbour),
    the plane `b = (b0, b1, b2)` and the rotation matrix (row-major)."""

    method: str
    north_offset_deg: float
    ends: tuple[float, ...]
    excluded: tuple[bool, ...]
    counts: tuple[int, ...]
    fitted: tuple[bool, ...]
    b: tuple[tuple[float, ...], ...]
    matrices: tuple[tuple[float, ...], ...]
    subtract_b0: bool = True

    def sector(self, wind_dir: float) -> int | None:
        """0-based sector of a wind direction, or None."""
        if math.isnan(wind_dir):
            return None
        t = wind_dir - self.north_offset_deg
        if t >= 360.0:
            t -= 360.0
        if t < 0.0:
            t += 360.0
        k = int(np.searchsorted(np.asarray(self.ends), t, side="right"))
        return k if k < len(self.ends) else None

    def to_doc(self) -> dict:
        sectors = [
            {
                "end_deg": self.ends[i],
                "excluded": self.excluded[i],
                "periods": self.counts[i],
                "fitted": self.fitted[i],
                "b": list(self.b[i]),
                "rotation": [list(self.matrices[i][r * 3 : r * 3 + 3]) for r in range(3)],
            }
            for i in range(len(self.ends))
        ]
        doc = {
            "method": self.method,
            "north_offset_deg": self.north_offset_deg,
            "subtract_b0": self.subtract_b0,
            "sector": sectors,
        }
        return doc

    @classmethod
    def from_doc(cls, doc: dict, subtract_b0: bool) -> PlanarFitData:
        sec = doc["sector"]
        return cls(
            method=str(doc["method"]),
            north_offset_deg=float(doc["north_offset_deg"]),
            ends=tuple(float(s["end_deg"]) for s in sec),
            excluded=tuple(bool(s["excluded"]) for s in sec),
            counts=tuple(int(s.get("periods", 0)) for s in sec),
            fitted=tuple(bool(s["fitted"]) for s in sec),
            b=tuple(tuple(float(x) for x in s["b"]) for s in sec),
            matrices=tuple(tuple(float(x) for row in s["rotation"] for x in row) for s in sec),
            subtract_b0=subtract_b0,
        )


def sector_ends(pf: PlanarFit) -> tuple[float, ...]:
    """Integral end angles of the cumulative sector widths, the last one 360°."""
    if len(pf.sectors) == 1:
        return (360.0,)
    ends: list[float] = []
    total = 0.0
    for s in pf.sectors:
        total += s.width_deg
        end = math.floor(total + 0.5)
        ends.append(float(end + 360 if end < 0 else end))
    ends[-1] = 360.0
    return tuple(ends)


# ── the pass before the run ────────────────────────────────────────────────────


def _cleanup(state: PeriodState) -> PeriodState:
    """Error codes (below −300), winds beyond ±50 m s-1 and temperatures outside
    200–350 K are missing samples."""
    s, f = state.settings, state.frame
    data = f.data.copy()
    for v in s.sample_ids:
        k = f.row(v)
        x = data[k]
        bad = x < -300.0
        role = s.variables[v].role
        if role in _WINDS:
            bad |= (x < -50.0) | (x > 50.0)
        elif role in _TEMPERATURES:
            bad |= (x < 200.0) | (x > 350.0)
        x[bad] = np.nan
    return state.evolve(frame=f.with_data(data))


def mean_wind(state: PeriodState, config: Processing) -> tuple[float, float, float] | None:
    """A period's mean (u, v, w) for the fit; None when the period is left out."""
    qc = config.qc
    minutes = screening.averaging_minutes(config.processing.averaging)
    # Spikes and absolute limits are screened whatever the run's tests.
    steps: list[Callable[[PeriodState], PeriodState | Skip]] = [
        raw.admit,
        _cleanup,
        rotation.eliminate,
        raw.diagnostics,
        raw.prepare,
        lambda st: screening.absolute_limits(st, qc),
        lambda st: screening.despike(st, qc, minutes),
        rotation.eliminate,
        sonic.angle_of_attack,
    ]
    st: PeriodState | Skip = state
    for step in steps:
        assert isinstance(st, PeriodState)
        st = step(st)
        if isinstance(st, Skip):
            return None
    assert isinstance(st, PeriodState)
    s = st.settings
    ids = tuple(next(i for i in s.sample_ids if s.variables[i].role is r) for r in _WINDS)
    m = raw.statistics(st, ids, center=True, wind=False).mean
    return float(m[0]), float(m[1]), float(m[2])


# ── the fit ────────────────────────────────────────────────────────────────────


def _direction(u: float, v: float, offset: float) -> float:
    d = 180.0 - np.degrees(np.arctan2(v, u)) + offset
    if d >= 360.0:
        d -= 360.0
    if d < 0.0:
        d += 360.0
    return float(d)


def _sector_of(wdir: float, pf_offset: float, ends: np.ndarray) -> int | None:
    t = wdir - pf_offset
    if t >= 360.0:
        t -= 360.0
    if t < 0.0:
        t += 360.0
    if 0.0 <= t < ends[0]:
        return 0
    for k in range(1, len(ends)):
        if ends[k - 1] <= t < ends[k]:
            return k
    return None


def _normal_equations(wind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least-squares system of w = b0 + b1·u + b2·v (van Dijk et al. 2004, eq. 3.40)."""
    u, v, w = wind[:, 0], wind[:, 1], wind[:, 2]
    n = float(len(u))
    mu, mv, mw = np.sum(u) / n, np.sum(v) / n, np.sum(w) / n
    uu, vv = np.sum(u * u) / n, np.sum(v * v) / n
    uv, uw, vw = np.sum(u * v) / n, np.sum(u * w) / n, np.sum(v * w) / n
    mat = np.array([[1.0, mu, mv], [mu, uu, uv], [mv, uv, vv]], dtype=np.float64)
    return mat, np.array([mw, uw, vw], dtype=np.float64)


def _matrix(b: np.ndarray) -> np.ndarray:
    """Rotation into the plane (Wilczak et al. 2001, eqs. 36, 42–44)."""
    b1, b2 = b[1], b[2]
    aux = np.sqrt(b1 * b1 + b2 * b2 + 1.0)
    pp = np.zeros((3, 3), dtype=np.float64)
    pp[2, 0] = -b1 / aux
    pp[2, 1] = -b2 / aux
    pp[2, 2] = 1.0 / aux
    aux2 = np.sqrt(pp[2, 1] ** 2 + pp[2, 2] ** 2)
    sin_a, cos_a = pp[2, 0], aux2
    sin_b, cos_b = -pp[2, 1] / aux2, pp[2, 2] / aux2
    pp[0, 0] = cos_a
    pp[0, 1] = sin_a * sin_b
    pp[0, 2] = -sin_a * cos_b
    pp[1, 1] = cos_b
    pp[1, 2] = sin_b
    return pp


def fit(
    winds: list[tuple[float, float, float]],
    offset_deg: float,
    pf: PlanarFit,
    method: str,
) -> PlanarFitData:
    """Fit one plane per sector to the periods' mean winds. `offset_deg` turns the
    mean wind into a direction; the fit's own north offset then places it in a sector.
    A sector with too few periods takes the plane of its neighbour in the `fill`
    direction, or none (`double_rotation`: those periods get a double rotation)."""
    ends = np.asarray(sector_ends(pf), dtype=np.float64)
    n_sec = len(ends)
    excluded = tuple(s.exclude for s in pf.sectors) if len(pf.sectors) == n_sec else (False,)
    w_max = math.inf if pf.max_w_m_s is None else pf.max_w_m_s
    bins: list[list[np.ndarray]] = [[] for _ in range(n_sec)]
    counts = [0] * n_sec
    for row in np.asarray(winds, dtype=np.float64).reshape(-1, 3):
        horiz = np.sqrt(row[0] * row[0] + row[1] * row[1])
        if np.isnan(row).any() or horiz < pf.min_u_m_s or horiz > MAX_HORIZONTAL_WIND:
            continue
        if row[2] > w_max:
            continue
        sec = _sector_of(_direction(row[0], row[1], offset_deg), pf.north_offset_deg, ends)
        if sec is not None:
            bins[sec].append(row)
            counts[sec] += 1
    mats = np.full((n_sec, 3, 3), np.nan)
    bs = np.full((n_sec, 3), np.nan)
    go = np.zeros(n_sec, dtype=bool)
    for sec in range(n_sec):
        if excluded[sec] or len(bins[sec]) < pf.min_periods_per_sector or not bins[sec]:
            continue
        mat, vec = _normal_equations(np.array(bins[sec], dtype=np.float64))
        try:
            if method == "planar_fit_no_bias":
                b = np.concatenate([[0.0], np.linalg.solve(mat[1:, 1:], vec[1:])])
            else:
                b = np.linalg.solve(mat, vec)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(b)):
            continue
        bs[sec] = b
        mats[sec] = _matrix(b)
        go[sec] = True
    if pf.fill != "double_rotation" and go.any():
        own = go.copy()
        step = 1 if pf.fill == "clockwise" else -1
        for sec in range(n_sec):
            if own[sec]:
                continue
            for k in range(1, n_sec + 1):
                src = (sec + step * k) % n_sec
                if own[src]:
                    mats[sec], bs[sec], go[sec] = mats[src], bs[src], True
                    break
    return PlanarFitData(
        method=method,
        north_offset_deg=pf.north_offset_deg,
        ends=tuple(float(e) for e in ends),
        excluded=tuple(bool(e) for e in excluded),
        counts=tuple(counts),
        fitted=tuple(bool(g) for g in go),
        b=tuple(tuple(float(x) for x in bs[i]) for i in range(n_sec)),
        matrices=tuple(tuple(float(x) for x in mats[i].ravel()) for i in range(n_sec)),
        subtract_b0=pf.subtract_b0,
    )
