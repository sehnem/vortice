# SPDX-License-Identifier: AGPL-3.0-or-later
"""Admission, diagnostics, signal preparation and the raw statistics (plans 05, 07)."""

from __future__ import annotations

import math

import numpy as np

from .. import _core
from ..data.roles import Role
from ..engine.settings import PeriodSettings
from ..engine.state import PeriodState, Skip, Statistics
from ..instruments import model_info
from ..numerics import compensated


def admit(state: PeriodState) -> PeriodState | Skip:
    """Skip a period with more than `max_missing_pct` of its samples empty (plan 05)."""
    s = state.settings
    n_max = s.expected_samples
    data = state.frame.data[: len(s.sample_ids)]
    if n_max > 0:
        n_in = int(np.count_nonzero(np.any(~np.isnan(data), axis=0)))
        missing_pct = (n_max - n_in) / n_max * 100.0
        if missing_pct > s.max_missing_pct:
            return Skip("too_many_missing")
    return state


_LI7700_BAD = np.int64((1 << 5) | (0xF << 8) | (0x7 << 13))


def diagnostic_bad(word: np.ndarray, layout: str, model: str) -> np.ndarray:
    """Which samples a diagnostic word of this layout marks as bad (missing is not): for
    an anemometer any non-zero word (but the codes its model declares fine), or only the
    flag bits where the model's word carries more than flags."""
    valid = ~np.isnan(word)
    ints = np.where(valid, word, 0.0).astype(np.int64)
    if layout == "anemometer":
        info = model_info(model)
        if info.diagnostic_flag_mask:
            return valid & ((ints & info.diagnostic_flag_mask) != 0)
        bad = valid & (word != 0)
        for code in info.diagnostic_ok_codes:
            bad &= word != code
        return bad
    if layout == "li7700":
        return valid & ((ints & _LI7700_BAD) != 0)
    if layout == "li7200":
        return valid & ((((ints >> 5) & 0xF) < 15) | (((ints >> 12) & 1) == 0))
    raise ValueError(f"unknown diagnostic layout {layout!r}")


def diagnostics(state: PeriodState) -> PeriodState:
    """Remove samples an instrument's diagnostic word marks as bad (plan 07, SCR-2)."""
    s, f = state.settings, state.frame
    data = f.data.copy()
    for var, layout in s.diagnostics.items():
        if not f.has(var):
            continue
        bad = diagnostic_bad(f.col(var), layout, s.variables[var].model or "")
        for target in s.diagnostic_targets[var]:
            data[f.row(target), bad] = np.nan
    return state.evolve(frame=f.with_data(data))


_PI = 3.14159265358979323846


def _sonic_frame(data: np.ndarray, u: int, v: int, w: int, s: PeriodSettings) -> None:
    """The sonic's output to u, v, w in a common right-handed frame, in place: polar
    or axis output first, then the wind offsets, then the model's own convention
    (plan 08, COR-1)."""
    sc = s.sonic
    if sc.wind_format == "polar":
        ok = ~np.isnan(data[u]) & ~np.isnan(data[v])
        rad = data[u, ok] * _PI / 180.0
        mag = data[v, ok]
        data[u, ok] = mag * np.cos(rad)
        data[v, ok] = -mag * np.sin(rad)
    elif sc.wind_format == "axis":
        ok = ~np.isnan(data[u]) & ~np.isnan(data[v]) & ~np.isnan(data[w])
        a1, a2, a3 = data[u, ok], data[v, ok], data[w, ok]
        data[u, ok] = (2.0 * a1 - a2 - a3) / 2.1213
        data[v, ok] = (a3 - a2) / 1.2247
        data[w, ok] = (a1 + a2 + a3) / 2.1213
    if any(s.wind_offsets):
        ok = ~np.isnan(data[u]) & ~np.isnan(data[v]) & ~np.isnan(data[w])
        for row, off in zip((u, v, w), s.wind_offsets, strict=True):
            data[row, ok] -= off
    axis = sc.wind_format == "axis" or sc.axis_reference == "axis"
    if (sc.frame == "gill_axis" and axis) or sc.frame == "gill_r2":
        ok = ~np.isnan(data[u]) & ~np.isnan(data[v])
        c, sn = np.cos(30.0 * _PI / 180.0), np.sin(30.0 * _PI / 180.0)
        x, y = data[u, ok], data[v, ok]
        if sc.frame == "gill_r2":
            data[u, ok] = -x * c - y * sn
            data[v, ok] = -x * sn + y * c
        else:
            data[u, ok] = x * c - y * sn
            data[v, ok] = x * sn + y * c
    elif sc.frame == "flip_v":
        ok = ~np.isnan(data[v])
        data[v, ok] = -data[v, ok]


def _excluded(data: np.ndarray, u: int, v: int, w: int, s: PeriodSettings) -> np.ndarray:
    """Samples whose wind direction falls in an excluded sector (plan 07, SCR-9)."""
    x, y = data[u], data[v]
    ws = np.sqrt(x**2 + y**2)
    valid = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(data[w]) & (ws > 0.0)
    wd = np.full(len(x), np.nan)
    wd[valid] = 180.0 - np.arctan2(y[valid], x[valid]) * 180.0 / np.pi + s.north_offset_deg
    wd = np.where(wd >= 360.0, wd - 360.0, wd)
    wd = np.where(wd < 0.0, wd + 360.0, wd)
    starts = np.array([a for a, _ in s.excluded_sectors])
    ends = np.array([b for _, b in s.excluded_sectors])
    with np.errstate(invalid="ignore"):
        return np.any((starts < wd[:, None]) & (wd[:, None] < ends), axis=1)


def prepare(state: PeriodState) -> PeriodState:
    """The sonic frame and offsets, the cell temperature from its thermistors, the
    used records."""
    s, f = state.settings, state.frame
    data = f.data.copy()
    ids = s.sample_ids
    by_role = {s.variables[i].role: f.row(i) for i in ids}
    u, v, w = by_role[Role.WIND_U], by_role[Role.WIND_V], by_role[Role.WIND_W]
    _sonic_frame(data, u, v, w, s)
    if s.excluded_sectors:
        # Before any statistic: samples from excluded wind directions go entirely.
        data[: len(ids), _excluded(data, u, v, w, s)] = np.nan
    removed = dict(state.products.get("removed", {}))
    t_in, t_out = by_role.get(Role.CELL_TEMPERATURE_IN), by_role.get(Role.CELL_TEMPERATURE_OUT)
    cell = by_role.get(Role.CELL_TEMPERATURE)
    if cell is not None and not s.variables[ids[cell]].column:
        # Inlet and outlet thermistors weighted 0.2 / 0.8 when both are valid, else
        # whichever is (the analyzer manual's cell-average definition).
        if t_in is not None and t_out is not None:
            a, b = data[t_in], data[t_out]
            va, vb = ~np.isnan(a), ~np.isnan(b)
            data[cell] = np.where(
                va & vb, 0.2 * a + 0.8 * b, np.where(va, a, np.where(vb, b, np.nan))
            )
        else:
            data[cell] = data[t_in if t_in is not None else t_out].copy()
    # The thermistors live on in the cell temperature; as variables of their own they
    # end here (means and covariances are still reported).
    for row in (t_in, t_out):
        if row is not None:
            removed.setdefault(ids[row], "in_cell_temperature")
    rows = data[: len(ids)]
    used = int(np.count_nonzero(np.any(~np.isnan(rows), axis=0)))
    return state.evolve(
        frame=f.with_data(data), used_records=used, products={**state.products, "removed": removed}
    )


def wind_directions(u: np.ndarray, v: np.ndarray, offsets: tuple[float, ...]) -> list[np.ndarray]:
    """Per-sample direction the wind comes from, degrees in [0, 360), for each north
    offset (the angle is computed once; each offset is added to it)."""
    base = 180.0 - np.arctan2(v, u) * (180.0 / math.pi)
    out = []
    for offset in offsets:
        wd = base + offset
        wd = np.where(wd >= 360.0, wd - 360.0, wd)
        out.append(np.where(wd < 0.0, wd + 360.0, wd))
    return out


def statistics(state: PeriodState, ids: tuple[str, ...], *, center: bool, wind: bool) -> Statistics:
    f = state.frame
    sub = f.select(ids).data
    n, mean, var, skw, kur = _core.moments(sub, center, compensated=compensated())
    pairs = [(i, j) for i in range(len(ids)) for j in range(i, len(ids))]
    cov, _ = _core.covariances(sub, pairs, compensated=compensated())
    covd = {(ids[i], ids[j]): float(c) for (i, j), c in zip(pairs, cov, strict=True)}
    sd = np.sqrt(np.maximum(0.0, var))
    wd = wds = None
    if wind:
        roles = {state.settings.variables[i].role: i for i in ids}
        u, v = f.col(roles[Role.WIND_U]), f.col(roles[Role.WIND_V])
        offset = state.settings.north_offset_deg
        # The spread is taken from the unrotated directions (offset 0).
        if offset == 0.0:
            wd, wds = _core.direction_stats(wind_directions(u, v, (0.0,))[0], compensated())
        else:
            north, plain = wind_directions(u, v, (offset, 0.0))
            wd = _core.direction_stats(north, compensated=compensated())[0]
            wds = _core.direction_stats(plain, compensated=compensated())[1]
    return Statistics(ids, n, mean, sd, skw, kur, covd, wd, wds)


def mask_removed(state: PeriodState, st: Statistics) -> Statistics:
    """Removed variables keep their means and covariances in the snapshots, but no
    standard deviation, skewness or kurtosis."""
    removed = state.products.get("removed", {})
    if not removed:
        return st
    keep = np.array([i not in removed for i in st.ids])
    return Statistics(
        st.ids,
        st.n,
        st.mean,
        np.where(keep, st.stdev, np.nan),
        np.where(keep, st.skewness, np.nan),
        np.where(keep, st.kurtosis, np.nan),
        st.cov,
        st.wind_dir,
        st.wind_dir_stdev,
    )


def raw_stats(state: PeriodState) -> PeriodState:
    st = statistics(state, state.settings.sample_ids, center=True, wind=True)
    return state.evolve(raw_stats=mask_removed(state, st))


def diagnostic_counts(state: PeriodState) -> PeriodState:
    """Per-bit counts of each analyzer's diagnostic word and the mean AGC (plan 07,
    SCR-2). Counts come from the words as recorded, before any sample is removed."""
    s, f = state.settings, state.frame
    out: dict[str, float] = {}
    for var, layout in s.diagnostics.items():
        if not f.has(var):
            continue
        d = f.col(var)
        d = d[~np.isnan(d)]
        if d.size == 0:
            continue
        ints = d.astype(np.int32)
        if layout == "li7700":
            for idx, bit in enumerate(range(15, -1, -1)):
                out[f"diag77.{idx}"] = float(np.sum((ints >> bit) & 1))
        elif layout == "li7200":
            # Head detect, T out, T in, aux in, ΔP, chopper, detector, PLL, sync: the
            # bits are set when fine, so the counts are of records without them.
            n = d.size
            for idx, bit in enumerate((12, 11, 10, 9, 8, 7, 6, 5, 4)):
                out[f"diag72.{idx}"] = float(n - int(np.sum((ints >> bit) & 1)))
            out["agc72"] = float(np.sum(((ints & 0xF) * 6.25) + 6.25)) / n
    for var, info in s.variables.items():
        if info.role is not Role.DIAGNOSTIC or not f.has(var) or info.model is None:
            continue
        if not info.model.startswith("li7500"):
            continue
        d = f.col(var)
        d = d[~np.isnan(d)]
        n = d.size
        if n == 0:
            continue
        ints = d.astype(np.int32)
        for idx, bit in enumerate((7, 6, 5, 4)):
            out[f"diag75.{idx}"] = float(n - int(np.sum((ints >> bit) & 1)))
        # AGC from the 4-bit field: (bits * 6.25) + 6.25 %, the LI-7500 manual's
        # pre-5.3 firmware form.
        out["agc75"] = float(np.sum(((ints & 0xF) * 6.25) + 6.25)) / n
    if "agc72" not in out:
        # Without the LI-7200's word, a user column named AGC or RSSI on it stands in.
        for var, mean in state.products.get("user_means", {}).items():
            model = s.variables[var].model or ""
            if var.lower() in ("agc", "rssi") and model.startswith("li7200"):
                out["agc72"] = mean
                break
    return state.evolve(products={**state.products, "diagnostic_counts": out})


def reference_gas(state: PeriodState) -> PeriodState:
    """Reference-gas calibration (plan 08, COR-5): a gas naming a reference-gas
    variable is scaled by the reference's period mean over the gas's raw mean (times
    `reference_scale`). The reference's mean is its despiked mean when it is a user
    variable, else its raw mean; nothing changes when either is missing or zero."""
    s, f = state.settings, state.frame
    st = state.raw_stats
    if st is None:
        return state
    raw = dict(zip(st.ids, st.mean, strict=True))
    user = state.products.get("user_means", {})
    data = None
    for v in s.sample_ids:
        info = s.variables[v]
        ref = info.reference_gas
        if info.role is not Role.GAS or ref is None:
            continue
        ref_mean = user.get(ref, raw.get(ref, math.nan))
        if ref not in user and ref not in raw and f.has(ref):
            x = f.col(ref)
            ref_mean = float(np.nanmean(x)) if (~np.isnan(x)).any() else math.nan
        gas_mean = raw.get(v, math.nan)
        if math.isnan(gas_mean) or gas_mean == 0.0 or math.isnan(ref_mean):
            continue
        if data is None:
            data = f.data.copy()
        data[f.row(v)] *= ref_mean / gas_mean * info.reference_scale
    return state if data is None else state.evolve(frame=f.with_data(data))
