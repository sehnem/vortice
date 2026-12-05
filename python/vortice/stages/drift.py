# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibration-drift correction of CO2 and H2O analyzers (Fratini et al. 2014; plan 08,
COR-4).

Dirt on the optics adds an offset that grows between cleanings. Field checks measure
it against a reference gas. The offset of a period is interpolated between the checks
of the unit installed (never across a swap): linearly in time, or in proportion to the
loss of signal strength since the last cleaning, corrected for its temperature
sensitivity. The samples are taken back to absorptance with the unit's inverse
calibration polynomial, the offset is removed from the mean and its effect on the
fluctuations undone, and they are brought forward again with the direct polynomial.

A unit is clean when installed; a check that includes cleaning resets the offset.
Periods after the last check are not corrected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from itertools import pairwise

import numpy as np

from ..config.processing import Processing
from ..config.station import Calibration, Check
from ..data.roles import Role
from ..engine.state import PeriodState
from ..physics.thermo import gas_means
from .timelag import ambient_from

_RU = 8.314


def poly_val(coeff: list[float] | np.ndarray, x: np.ndarray) -> np.ndarray:
    """Σ c_j x^j element-wise; NaN stays NaN."""
    valid = ~np.isnan(x)
    safe = np.where(valid, x, 0.0)
    out = np.zeros(len(x))
    for j, c in enumerate(coeff):
        out += c * safe**j
    out[~valid] = np.nan
    return out


def absorptance_offset(
    ref: float, offset: float, tcell: float, inverse: list[float], scale: float
) -> float:
    """A concentration offset (µmol/mol CO2, mmol/mol H2O with `scale` 1e3) at the
    check's reference concentration and temperature, as absorptance."""
    biased = float(poly_val(inverse, np.array([abs(ref + offset) / tcell / _RU * scale]))[0])
    unbiased = float(poly_val(inverse, np.array([ref / tcell / _RU * scale]))[0])
    if math.isnan(biased) or math.isnan(unbiased):
        return math.nan
    if ref + offset < 0.0:
        biased = -biased
    return biased - unbiased


@dataclass(frozen=True)
class DriftEvent:
    """A check (or the installation, `start`): absorptance offsets per species, whether
    the optics were cleaned, the signal strength per species before and after."""

    ts: datetime
    cleaning: bool
    offset: dict[str, float] = field(default_factory=dict)
    start: bool = False


def events(
    checks: list[tuple[datetime, Check]], cal: Calibration, installed: datetime
) -> list[DriftEvent]:
    """The unit's drift events: its installation (clean, no offset), then its checks."""
    out = [DriftEvent(installed, True, {"co2": 0.0, "h2o": 0.0}, start=True)]
    for ts, chk in sorted(checks, key=lambda c: c[0]):
        off: dict[str, float] = {}
        t = chk.temperature_k
        if t is not None and t > 0.0:
            if cal.co2_inverse and None not in (
                chk.co2_reference_umol_mol,
                chk.co2_offset_umol_mol,
            ):
                off["co2"] = absorptance_offset(
                    chk.co2_reference_umol_mol or 0.0,
                    chk.co2_offset_umol_mol or 0.0,
                    t,
                    cal.co2_inverse,
                    1.0,
                )
            if cal.h2o_inverse and None not in (
                chk.h2o_reference_mmol_mol,
                chk.h2o_offset_mmol_mol,
            ):
                off["h2o"] = absorptance_offset(
                    chk.h2o_reference_mmol_mol or 0.0,
                    chk.h2o_offset_mmol_mol or 0.0,
                    t,
                    cal.h2o_inverse,
                    1e3,
                )
        out.append(DriftEvent(ts, chk.cleaning, off))
    return out


def _n_periods(t0: datetime, t1: datetime, step_days: float) -> int:
    return round((t1 - t0).total_seconds() / 86400.0 / step_days) if step_days > 0.0 else 0


def linear_offset(evs: list[DriftEvent], t: datetime, species: str, step_days: float) -> float:
    """The offset at `t`, linear between the checks around it: from zero after the
    installation or a cleaning, else from the earlier check's offset."""
    for a, b in pairwise(evs):
        if a.ts <= t <= b.ts:
            o0 = 0.0 if (a.start or a.cleaning) else a.offset.get(species, math.nan)
            o1 = b.offset.get(species, math.nan)
            n = _n_periods(a.ts, b.ts, step_days)
            if math.isnan(o0) or math.isnan(o1) or n <= 0:
                return math.nan
            return o0 + (o1 - o0) / n * _n_periods(a.ts, t, step_days)
    return math.nan


def signal_offset(
    evs: list[DriftEvent],
    t: datetime,
    species: str,
    signal: float,
    signal_at: dict[datetime, dict[str, tuple[float, float]]],
    temp_factor: float,
) -> float:
    """The offset at `t` in proportion to the signal strength lost since the last
    cleaning: (s − sᵢ·f)/(s_f − sᵢ·f) of the next check's offset, with sᵢ right after
    the cleaning, s_f right before the check and f the temperature factor."""
    for a, b in pairwise(evs):
        if a.ts <= t <= b.ts:
            s_i = signal_at.get(a.ts, {}).get(species, (math.nan, math.nan))[1]
            s_f = signal_at.get(b.ts, {}).get(species, (math.nan, math.nan))[0]
            off = b.offset.get(species, math.nan)
            if any(math.isnan(x) for x in (signal, s_i, s_f, off)):
                return math.nan
            denom = s_f - s_i * temp_factor
            return (signal - s_i * temp_factor) / denom * off if denom != 0.0 else math.nan
    return math.nan


def drift(state: PeriodState, config: Processing) -> PeriodState:
    """Correct each analyzer's CO2 and H2O for the drift of its unit (plan 08, COR-4)."""
    method = config.processing.drift.method
    if method == "none":
        return state
    s, f = state.settings, state.frame
    timeline = state.products.get("timeline")
    if timeline is None:
        return state
    removed = state.products.get("removed", {})
    st = state.products["pre_rotation_stats"]
    mean = dict(zip(st.ids, st.mean, strict=True))
    amb = ambient_from(state, config, mean)
    gases = {
        v: s.variables[v].species or ""
        for v in s.sample_ids
        if s.variables[v].role is Role.GAS and v not in removed
    }
    va = {v: amb["cell_va"].get(v, amb["Va"]) for v in gases}
    gm = gas_means(mean, {v: state.quantity(v) for v in gases}, gases, va)
    step_days = s.expected_samples * s.interval_us / 1e6 / 86400.0
    data = f.data.copy()
    positions = {s.variables[v].position for v in gases}
    for pos in positions:
        here = {sp: v for v, sp in gases.items() if s.variables[v].position == pos}
        if not ({"co2", "h2o"} & set(here)) or pos is None:
            continue
        unit = state.station.unit_at(pos)
        cal = state.station.calibrations.get(unit.id) if unit else None
        if unit is None or cal is None:
            continue
        installed = _installed(timeline, pos, unit.id)
        checks = [(t, c) for (t, uid, c) in timeline.checks if uid == unit.id and t >= installed]
        evs = events(checks, cal, installed)
        any_gas = here.get("h2o") or here.get("co2") or ""
        if s.path_type.get(any_gas) == "closed":
            tcell, pcell = amb["cell_tp"][any_gas]
        else:
            tcell, pcell = amb["T"], amb["Pr"]
        if math.isnan(tcell) or math.isnan(pcell):
            continue
        offsets: dict[str, float] = {}
        if method == "linear":
            offsets = {sp: linear_offset(evs, f.start, sp, step_days) for sp in ("co2", "h2o")}
        else:
            tf = 1.0
            b, c = cal.temperature_sensitivity_b, cal.temperature_sensitivity_c
            if tcell > 0.0 and b is not None and c is not None:
                tf = 0.6 + 0.4 / (1.0 + b * math.exp(c * (tcell - 273.15)))
            signal_at = state.products.get("drift_signal", {}).get(unit.id, {})
            for sp in ("co2", "h2o"):
                sig = _signal_mean(state, pos, sp)
                offsets[sp] = signal_offset(evs, f.start, sp, sig, signal_at, tf)
        chi_w = gm.chi.get(here.get("h2o", ""), math.nan)
        _correct(
            data, f, here, cal, offsets, tcell, pcell, 0.0 if math.isnan(chi_w) else chi_w, state
        )
    return state.evolve(frame=f.with_data(data))


def _installed(timeline, position: str, unit_id: str) -> datetime:
    """When the unit was put in this position (the start of its run there)."""
    since = timeline.times[0]
    for t, st in zip(timeline.times, timeline.states, strict=True):
        u = st.unit_at(position)
        if u is None or u.id != unit_id:
            since = None
        elif since is None:
            since = t
    return since or timeline.times[0]


def _signal_mean(state: PeriodState, position: str, species: str) -> float:
    """The period mean of the analyzer's signal strength for a species (a variable
    without species serves both)."""
    s = state.settings
    cands = [
        v
        for v, i in s.variables.items()
        if i.role is Role.SIGNAL_STRENGTH
        and i.position == position
        and i.species in (species, None)
    ]
    cands.sort(key=lambda v: s.variables[v].species is None)
    if not cands:
        return math.nan
    x = state.frame.col(cands[0])
    x = x[~np.isnan(x)]
    return float(np.mean(x)) if x.size else math.nan


def _correct(
    data: np.ndarray,
    f,
    here: dict[str, str],
    cal: Calibration,
    offsets: dict[str, float],
    tcell: float,
    pcell: float,
    chi_w: float,
    state: PeriodState,
) -> None:
    """Remove the offsets from one analyzer's CO2 and H2O, in place."""
    pk = pcell / 1e3
    for sp, scale_h2o in (("co2", False), ("h2o", True)):
        v = here.get(sp)
        direct = cal.co2_direct if sp == "co2" else cal.h2o_direct
        inverse = cal.co2_inverse if sp == "co2" else cal.h2o_inverse
        if v is None or not direct or not inverse:
            continue
        r = f.row(v)
        x = data[r].copy()
        dens = state.quantity(v) == "molar_density"
        if scale_h2o:
            factor = pk if dens else _RU * tcell / 1e3
        else:
            factor = (pk if dens else _RU * tcell) * (1.0 + 0.15 * chi_w * 1e-3)
        x = np.where(~np.isnan(x), x / factor, np.nan)
        x = poly_val(inverse, x)
        valid = x[~np.isnan(x)]
        m = float(np.mean(valid)) if valid.size else math.nan
        o = offsets.get(sp, math.nan)
        if not math.isnan(o) and not math.isnan(m):
            x = np.where(~np.isnan(x), (m - o) + (x - m) / (1.0 - o * pk), x)
        x = poly_val(direct, x)
        data[r] = np.where(~np.isnan(x), x * factor, np.nan)
