# SPDX-License-Identifier: AGPL-3.0-or-later
"""Elimination of incomplete variables, the pre-rotation statistics and coordinate
rotation (plans 07, 08)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .. import _core
from ..config.processing import Processing
from ..data.roles import Role
from ..engine.state import PeriodState, Skip
from ..numerics import compensated
from .raw import mask_removed, statistics

if TYPE_CHECKING:
    from .planar_fit import PlanarFitData

# π to the reference's 21 digits (equal to math.pi in float64).
PI_REF = 3.14159265358979323846


def eliminate(state: PeriodState) -> PeriodState | Skip:
    """Remove a variable whose missing samples exceed `max_missing_pct` of the period;
    skip the period if a wind component goes (plan 07, SCR-6). Samples are the slots
    of the period's time grid: an absent record is a missing sample, as a missing
    value is (unless `missing_samples = "records"`, which counts among the records
    present only)."""
    s, f = state.settings, state.frame
    threshold = s.expected_samples * s.max_missing_pct / 100.0
    removed = dict(state.products.get("removed", {}))
    real = np.ones(f.n, dtype=bool) if s.count_absent else ~f.padding
    for v in s.sample_ids:
        if v in removed:
            continue
        missing = int(np.count_nonzero(np.isnan(f.col(v)) & real))
        if missing > threshold:
            removed[v] = "too_many_missing"
    winds = [
        v for v in s.sample_ids if s.variables[v].role in (Role.WIND_U, Role.WIND_V, Role.WIND_W)
    ]
    if any(w in removed for w in winds):
        return Skip("wind_incomplete")
    return state.evolve(products={**state.products, "removed": removed})


def pre_rotation_stats(state: PeriodState) -> PeriodState:
    st = statistics(state, state.settings.sample_ids, center=True, wind=True)
    products = {**state.products, "pre_rotation_stats": _mask(state, st)}
    if compensated():
        products["_pre_rotation_data"] = state.frame.data  # for D8's check, not copied
    return state.evolve(products=products)


def _mask(state: PeriodState, st):
    return mask_removed(state, st)


def _matrix(axis: int, angle_deg: float) -> list[float]:
    """Row-major 3x3 rotation about x (roll), y (pitch) or z (yaw)."""
    c = np.cos(PI_REF * angle_deg / 180.0)
    s = np.sin(PI_REF * angle_deg / 180.0)
    m = np.eye(3)
    if axis == 0:
        m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, s, -s, c
    elif axis == 1:
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    else:
        m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, s, -s, c
    return [float(x) for x in m.ravel()]


def _yaw(mean: np.ndarray) -> float:
    """Angle that turns the mean wind onto x."""
    sin_t = mean[1] / np.sqrt(mean[0] ** 2 + mean[1] ** 2)
    cos_t = mean[0] / np.sqrt(mean[0] ** 2 + mean[1] ** 2)
    yaw = 180.0 * np.arccos(cos_t) / PI_REF
    return float(360.0 - yaw if sin_t < 0.0 else yaw)


def _m(flat: list[float]) -> np.ndarray:
    return np.array(flat).reshape(3, 3)


def _double(uvw: np.ndarray) -> tuple[np.ndarray, float, float]:
    yaw = _yaw(_core.means(uvw))
    uvw = _core.rotate(uvw, _matrix(2, yaw))
    mean = _core.means(uvw)
    sin_p = mean[2] / np.sqrt(mean[0] ** 2 + mean[2] ** 2)
    pitch = float(180.0 * np.arcsin(sin_p) / PI_REF)
    return _core.rotate(uvw, _matrix(1, pitch)), yaw, pitch


def _roll(uvw: np.ndarray) -> tuple[np.ndarray, float]:
    """Third rotation, zeroing the v–w covariance; applied below 10°."""
    (vv, ww, vw), _ = _core.covariances(uvw, [(1, 1), (2, 2), (1, 2)], compensated=compensated())
    den = vv - ww
    if den == 0.0:
        return uvw, math.nan
    roll = float((0.5 * np.arctan(2.0 * vw / den)) * 180.0 / PI_REF)
    if abs(roll) < 10.0:
        uvw = _core.rotate(uvw, _matrix(0, roll))
    return uvw, roll


def _planar(uvw: np.ndarray, fit: PlanarFitData, sec: int) -> tuple[np.ndarray, float]:
    """Into the sector's plane, then yaw into the mean wind; the plane's offset b0 is
    taken off w when configured (Wilczak et al. 2001)."""
    uvw = _core.rotate(uvw, list(fit.matrices[sec]))
    mean = _core.means(uvw)
    yaw = math.nan
    if abs(mean[0]) > 0.0 and abs(mean[1]) > 0.0:
        yaw = _yaw(mean)
        uvw = _core.rotate(uvw, _matrix(2, yaw))
        if fit.subtract_b0:
            uvw[2] -= fit.b[sec][0]
    return uvw, yaw


def rotate(state: PeriodState, config: Processing, fit: PlanarFitData | None = None) -> PeriodState:
    """Coordinate rotation (Wilczak et al. 2001; plan 08, COR-8): double (yaw into the
    mean wind, pitch to zero mean vertical wind), triple (and roll to zero the v–w
    covariance), planar fit (the plane of the period's wind sector; a sector without
    one falls back to double rotation) or none."""
    method = config.processing.rotation.method
    s, f = state.settings, state.frame
    ids = [
        next(i for i in s.sample_ids if s.variables[i].role is r)
        for r in (Role.WIND_U, Role.WIND_V, Role.WIND_W)
    ]
    rows = [f.row(i) for i in ids]
    uvw = np.ascontiguousarray(f.data[rows])
    invalid = np.isnan(uvw).any(axis=0)
    uvw[:, invalid] = np.nan
    yaw = pitch = roll = math.nan
    # The composite rotation and the offset taken off w, for D8.
    matrix, w_offset = np.eye(3), 0.0
    if method in ("double", "triple"):
        uvw, yaw, pitch = _double(uvw)
        matrix = _m(_matrix(1, pitch)) @ _m(_matrix(2, yaw))
        if method == "triple":
            uvw, roll = _roll(uvw)
            if abs(roll) < 10.0:
                matrix = _m(_matrix(0, roll)) @ matrix
    elif method in ("planar_fit", "planar_fit_no_bias"):
        if fit is None:
            raise ValueError("planar-fit rotation needs a fit (the pass before the run)")
        sec = fit.sector(state.products["pre_rotation_stats"].wind_dir)
        if sec is not None and fit.fitted[sec]:
            uvw, yaw = _planar(uvw, fit, sec)
            matrix = np.array(fit.matrices[sec]).reshape(3, 3)
            if not math.isnan(yaw):
                matrix = _m(_matrix(2, yaw)) @ matrix
                if fit.subtract_b0:
                    w_offset = fit.b[sec][0]
        else:
            uvw, yaw, pitch = _double(uvw)
            matrix = _m(_matrix(1, pitch)) @ _m(_matrix(2, yaw))
    data = f.data.copy()
    data[rows] = uvw
    angles = {"yaw": yaw, "pitch": pitch, "roll": roll}
    products = {**state.products, "rotation": angles}
    if compensated():
        same_mask = bool((np.isnan(f.data[rows]) == invalid).all())
        products["_rotation"] = (matrix, w_offset, same_mask)
    return state.evolve(frame=f.with_data(data), products=products)


def _rotated_by_algebra(state: PeriodState):
    """Rotated statistics from the pre-rotation ones (master plan D8): means R m and
    covariances R C R^T (winds) and R c (wind-scalar); the winds' higher moments from
    their rotated rows. None when the winds didn't share one missing pattern or a
    stage changed any other variable since the pre-rotation statistics."""
    rot = state.products.get("_rotation")
    before = state.products.get("_pre_rotation_data")
    if rot is None or before is None:
        return None
    matrix, w_offset, same_mask = rot
    if not same_mask:
        return None
    s, f = state.settings, state.frame
    ids = s.sample_ids
    winds = [
        next(i for i in ids if s.variables[i].role is r)
        for r in (Role.WIND_U, Role.WIND_V, Role.WIND_W)
    ]
    wrows = [f.row(i) for i in winds]
    others = [k for k in range(len(ids)) if k not in wrows]
    if not np.array_equal(f.data[others], before[others], equal_nan=True):
        return None
    pre = state.products["pre_rotation_stats"]
    idx = {v: k for k, v in enumerate(pre.ids)}
    mean = np.array(pre.mean, dtype=float)
    m = matrix @ mean[[idx[w] for w in winds]]
    m[2] -= w_offset
    for k, w in enumerate(winds):
        mean[idx[w]] = m[k]

    def c(a: str, b: str) -> float:
        return pre.cov.get((a, b), pre.cov.get((b, a), math.nan))

    cww = np.array([[c(a, b) for b in winds] for a in winds])
    rot_ww = matrix @ cww @ matrix.T
    cov = dict(pre.cov)
    for a, b in list(cov):
        ia, ib = a in winds, b in winds
        if ia and ib:
            cov[(a, b)] = float(rot_ww[winds.index(a), winds.index(b)])
        elif ia or ib:
            w, x = (a, b) if ia else (b, a)
            vec = np.array([c(u, x) for u in winds])
            cov[(a, b)] = float((matrix @ vec)[winds.index(w)])
    sub = np.ascontiguousarray(f.data[wrows])
    _n, _mean, _var, skw, kur = _core.moments(sub, True, compensated=True)
    stdev = np.array(pre.stdev, dtype=float)
    skew = np.array(pre.skewness, dtype=float)
    kurt = np.array(pre.kurtosis, dtype=float)
    for k, w in enumerate(winds):
        stdev[idx[w]] = math.sqrt(max(0.0, rot_ww[k, k]))
        skew[idx[w]], kurt[idx[w]] = skw[k], kur[k]
    return type(pre)(pre.ids, pre.n, mean, stdev, skew, kurt, cov, pre.wind_dir, pre.wind_dir_stdev)


def rotated_stats(state: PeriodState) -> PeriodState:
    if compensated() and (fast := _rotated_by_algebra(state)) is not None:
        return state.evolve(products={**state.products, "rotated_stats": _mask(state, fast)})
    st = statistics(state, state.settings.sample_ids, center=True, wind=False)
    pre = state.products["pre_rotation_stats"]
    st = type(st)(
        st.ids,
        st.n,
        st.mean,
        st.stdev,
        st.skewness,
        st.kurtosis,
        st.cov,
        pre.wind_dir,
        pre.wind_dir_stdev,
    )
    return state.evolve(products={**state.products, "rotated_stats": _mask(state, st)})
