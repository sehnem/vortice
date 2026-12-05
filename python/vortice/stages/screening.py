# SPDX-License-Identifier: AGPL-3.0-or-later
"""Screening (plan 07): absolute limits, despiking, the statistical tests."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import _core
from ..config.processing import AttackAngle, Qc
from ..data.roles import Role
from ..engine.state import PeriodState
from ..io.timing import interval_us
from ..numerics import compensated

# Standard molar volume of air used to judge molar densities against mole-fraction
# limits, m3 mol-1 (the reference's constant).
STD_MOLAR_VOLUME = 0.02245
_KELVIN = 273.15
# π to the reference's 21 digits (a float literal; equal to math.pi in float64).
PI_REF = 3.14159265358979323846

# Gas limits: (species, rough upper limit used to remove samples, scale to the limit's unit)
_GAS = {
    "co2": (2000.0, 1000.0),
    "h2o": (80.0, 1.0),
    "ch4": (2000.0, 1000.0),
    "n2o": (2000.0, 1000.0),
}


@dataclass(frozen=True)
class Screening:
    """Screening results per variable id; flags are 0 (pass), 1 (hard) or 9 (absent)."""

    limit_counts: dict[str, int] = field(default_factory=dict)
    limit_flags: dict[str, int] = field(default_factory=dict)
    spikes: dict[str, int] = field(default_factory=dict)
    spike_samples: dict[str, int] = field(default_factory=dict)
    spike_flags: dict[str, int] = field(default_factory=dict)
    test_flags: dict[str, dict[str, int]] = field(default_factory=dict)


def _ids_by_role(state: PeriodState) -> dict[Role, list[str]]:
    out: dict[Role, list[str]] = {}
    for i in state.settings.sample_ids:
        out.setdefault(state.settings.variables[i].role, []).append(i)
    return out


def absolute_limits(state: PeriodState, qc: Qc) -> PeriodState:
    """Samples outside plausible ranges (plan 07, SCR-3)."""
    t = qc.tests.absolute_limits
    f, s = state.frame, state.settings
    data = f.data.copy()
    roles = _ids_by_role(state)
    counts: dict[str, int] = {}
    flags: dict[str, int] = {}
    (u_id,), (v_id,), (w_id,) = roles[Role.WIND_U], roles[Role.WIND_V], roles[Role.WIND_W]
    u, v, w = f.row(u_id), f.row(v_id), f.row(w_id)
    valid = ~np.isnan(data[u]) & ~np.isnan(data[v]) & ~np.isnan(data[w])
    exceed_u = valid & (np.hypot(data[u], data[v]) > t.u.max)
    exceed_w = valid & (np.abs(data[w]) > t.w.max)
    n_u, n_w = int(np.count_nonzero(exceed_u)), int(np.count_nonzero(exceed_w))
    flags[u_id] = flags[v_id] = int(n_u > 0)
    flags[w_id] = int(n_w > 0)
    counts[u_id] = counts[v_id] = n_u
    counts[w_id] = n_w
    if t.filter:
        data[u] = np.where(exceed_u, np.nan, data[u])
        data[v] = np.where(exceed_u, np.nan, data[v])
        data[w] = np.where(exceed_w, np.nan, data[w])
    for ts_id in roles.get(Role.SONIC_TEMPERATURE, []):
        r = f.row(ts_id)
        mask = ~np.isnan(data[r]) & (
            (data[r] < t.ts.min + _KELVIN) | (data[r] > t.ts.max + _KELVIN)
        )
        counts[ts_id] = int(np.count_nonzero(mask))
        flags[ts_id] = int(counts[ts_id] > 0)
        if t.filter:
            data[r] = np.where(mask, np.nan, data[r])
    for gid in roles.get(Role.GAS, []):
        info = s.variables[gid]
        species = info.species or ""
        if species not in _GAS:
            continue
        rough, scale = _GAS[species]
        lim = getattr(t, species)
        r = f.row(gid)
        ok = ~np.isnan(data[r])
        if info.quantity == "molar_density":
            # Densities are judged against mole-fraction limits through the standard
            # molar volume; only the rough limits remove samples here (the
            # ambient-volume check after the time lag removes the rest).
            converted = data[r] * STD_MOLAR_VOLUME * scale
            mask = ok & ((converted < lim.min) | (converted > lim.max))
            rough_mask = ok & ((converted < 0.0) | (converted > rough))
            data[r] = np.where(rough_mask, np.nan, data[r])
        else:
            mask = ok & ((data[r] < lim.min) | (data[r] > lim.max))
            if t.filter:
                data[r] = np.where(mask, np.nan, data[r])
        counts[gid] = int(np.count_nonzero(mask))
        flags[gid] = int(counts[gid] > 0)
    if t.filter:
        # With filtering on, the reported counts are of samples left outside the
        # limits after filtering: none.
        counts = dict.fromkeys(counts, 0)
    prev = state.products.get("screening") or Screening()
    sc = Screening(
        counts, flags, prev.spikes, prev.spike_samples, prev.spike_flags, prev.test_flags
    )
    return state.evolve(frame=f.with_data(data), products={**state.products, "screening": sc})


def despike(state: PeriodState, qc: Qc, averaging_min: int) -> PeriodState:
    """Vickers & Mahrt (1997) despiking of every sample variable (plan 07, SCR-4)."""
    t = qc.tests.spikes
    f, s = state.frame, state.settings
    ids = s.sample_ids
    th = t.threshold_sd
    removed = state.products.get("removed", {})
    ids = tuple(i for i in ids if i not in removed)
    limits = []
    for i in ids:
        info = s.variables[i]
        if info.role is Role.WIND_W:
            limits.append(th.w)
        elif info.role is Role.GAS:
            limits.append(getattr(th, info.species or "default", th.default))
        else:
            limits.append(th.default)
    freq = 1e6 / s.interval_us
    win_min = max(averaging_min // 6, 1)
    window = int(float(win_min) * freq * 60.0)
    rows = [f.row(i) for i in ids]
    sub = np.ascontiguousarray(f.data[rows])
    if t.method == "mauder_13":
        out, spikes, samples = mauder_13(sub, t.mad_threshold, t.filter)
    else:
        out, spikes, samples, _passes = _core.despike(
            sub,
            limits,
            window,
            100,
            t.max_consecutive,
            t.filter,
            10 if t.filter else 1,
            0.1,
            compensated=compensated(),
        )
    data = f.data.copy()
    data[rows] = out
    n = f.n
    sp = {i: int(spikes[k]) for k, i in enumerate(ids)}
    samp = {i: int(samples[k]) if t.filter else 0 for k, i in enumerate(ids)}
    flags = {i: int(n > 0 and 100.0 * float(sp[i]) / float(n) >= t.hard_flag_pct) for i in ids}
    prev = state.products.get("screening") or Screening()
    sc = Screening(prev.limit_counts, prev.limit_flags, sp, samp, flags, prev.test_flags)
    return state.evolve(frame=f.with_data(data), products={**state.products, "screening": sc})


def mauder_13(x: np.ndarray, q: float, replace: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mauder et al. (2013) spikes: samples outside the period's median +- q MAD /
    0.6745 (per row). With `replace`, each is replaced by linear interpolation between
    its valid neighbours (the nearest one at an end), as in the moving-window method.
    Returns the data, the spikes and the replaced samples per row."""
    out = x.copy()
    spikes = np.zeros(len(x), dtype=np.int64)
    replaced = np.zeros(len(x), dtype=np.int64)
    idx = np.arange(x.shape[1])
    for k, row in enumerate(x):
        ok = ~np.isnan(row)
        if not ok.any():
            continue
        med = float(np.median(row[ok]))
        mad = float(np.median(np.abs(row[ok] - med)))
        if mad == 0.0:
            continue
        bad = ok & (np.abs(row - med) > q * mad / 0.6745)
        spikes[k] = int(bad.sum())
        good = ok & ~bad
        if replace and spikes[k] and good.any():
            out[k, bad] = np.interp(idx[bad], idx[good], row[good])
            replaced[k] = spikes[k]
    return out, spikes, replaced


def user_variables(state: PeriodState) -> PeriodState:
    """User variables despiked (one shared limit) and averaged per period."""
    s, f = state.settings, state.frame
    ids = [i for i, v in s.variables.items() if v.role is Role.USER and f.has(i)]
    if not ids:
        return state
    rows = [f.row(i) for i in ids]
    window = int(5.0 * (1e6 / s.interval_us) * 60.0)
    out = _core.despike_user(np.ascontiguousarray(f.data[rows]), 3.5, window, 100, 4, 10, 0.1)
    data = f.data.copy()
    data[rows] = out
    n, mean, *_ = _core.moments(np.ascontiguousarray(out), True, compensated=compensated())
    means = {i: float(mean[k]) for k, i in enumerate(ids) if n[k] > 0}
    return state.evolve(frame=f.with_data(data), products={**state.products, "user_means": means})


def averaging_minutes(text: str) -> int:
    return round(interval_us(text) / 60e6)


# "Test not performed" codes, per test, as the reference reports them.
NOT_PERFORMED = {
    "ar": 99999999,
    "do": 99999999,
    "sk": 99999999,
    "sk_sf": 99999999,
    "ds": 99999999,
    "ds_sf": 99999999,
    "tl": 9999,
    "tl_sf": 9999,
    "aa": 9,
    "ns": 9,
}
_FLUX_SLOTS = ("wind_u", "wind_v", "wind_w", "sonic_temperature", "co2", "h2o", "ch4", "n2o")


def _slot(state: PeriodState, var: str) -> str:
    info = state.settings.variables[var]
    return (info.species or "") if info.role is Role.GAS else info.role.value


def _flux_vars(state: PeriodState) -> list[str]:
    return [i for i in state.settings.sample_ids if _slot(state, i) in _FLUX_SLOTS]


def statistical_tests(state: PeriodState, qc: Qc, averaging_s: float) -> PeriodState:
    """The statistical tests of Vickers & Mahrt (1997, sect. 6) (plan 07, SCR-5).

    Each test yields a flag per variable (or one per period for the wind tests);
    results are in `Screening.test_flags[test]`, keyed by variable id or "period".
    """
    t = qc.tests
    s, f = state.settings, state.frame
    freq = 1e6 / s.interval_us
    n = f.n
    out: dict[str, dict[str, int]] = {}
    ghg = _flux_vars(state)
    if t.amplitude_resolution.enabled or t.dropouts.enabled:
        ar, do = t.amplitude_resolution, t.dropouts
        win_min = max(1, int(averaging_s) // 900)
        nn = int(win_min * freq * 60.0)
        half = nn // 2
        count = max((n - nn) // half + 1, 0)
        thresh_dw = do.extreme_bins_pct * (nn // 100)
        thresh_up = (100.0 - do.extreme_bins_pct) * (nn // 100)
        ar_flags: dict[str, int] = {}
        do_flags: dict[str, int] = {}
        for v in ghg:
            mpt, ext, ctr = _core.amp_res_dropouts(
                np.ascontiguousarray(f.col(v)),
                nn,
                half,
                count,
                ar.range_sd,
                ar.bins,
                float(thresh_dw),
                float(thresh_up),
            )
            pct_ar = 1e2 * mpt / (ar.bins * count)
            ar_flags[v] = int(pct_ar >= ar.hard_flag_empty_bins_pct)
            pct_ctr = 100.0 * ctr / (nn * count)
            pct_ext = 100.0 * ext / (nn * count)
            do_flags[v] = int(
                pct_ctr >= do.hard_flag_central_pct or pct_ext >= do.hard_flag_extreme_pct
            )
        out["ar"], out["do"] = ar_flags, do_flags
    if t.skewness_kurtosis.enabled:
        sk = t.skewness_kurtosis
        chunk = int(averaging_s) * int(freq)
        rows = [f.row(v) for v in ghg]
        primes = _core.linear_detrend(np.ascontiguousarray(f.data[rows]), chunk)
        _sd, skw, kur = _core.fluctuation_moments(primes)
        hard: dict[str, int] = {}
        soft: dict[str, int] = {}
        for k, v in enumerate(ghg):
            a, b = float(skw[k]), float(kur[k])
            if np.isnan(a) or np.isnan(b):
                hard[v] = soft[v] = 1
                continue
            h, so = sk.hard, sk.soft
            hard[v] = int(
                a <= h.skewness_min
                or a >= h.skewness_max
                or b <= h.kurtosis_min
                or b >= h.kurtosis_max
            )
            soft[v] = int(
                a <= so.skewness_min
                or a >= so.skewness_max
                or b <= so.kurtosis_min
                or b >= so.kurtosis_max
            )
        out["sk"], out["sk_sf"] = hard, soft
    if t.discontinuities.enabled:
        ds = t.discontinuities
        nn = int(max(1, int(averaging_s) // 360) * freq * 60.0)
        hard, soft = {}, {}
        for v in ghg:
            info = s.variables[v]
            slot = _slot(state, v)
            key = {"wind_u": "uv", "wind_v": "uv", "wind_w": "w", "sonic_temperature": "ts"}.get(
                slot, slot
            )
            scaling = "none"
            if info.role is Role.GAS and info.quantity == "molar_density":
                scaling = "water" if info.species == "h2o" else "trace"
            h, so = _core.discontinuities(
                np.ascontiguousarray(f.col(v)),
                nn,
                scaling,
                STD_MOLAR_VOLUME,
                getattr(ds.hard, key),
                getattr(ds.soft, key),
                ds.hard.variance,
                ds.soft.variance,
            )
            hard[v], soft[v] = int(h), int(so)
        out["ds"], out["ds_sf"] = hard, soft
    if t.timelag.enabled:
        out["tl"], out["tl_sf"] = _timelag_test(state, qc, freq)
    if t.non_steady_wind.enabled:
        out["ns"] = {"period": _non_steady_wind(state, t.non_steady_wind.hard_flag_relative)}
    if t.attack_angle.enabled:
        out["aa"] = {"period": _attack_angle(state, t.attack_angle)}
    prev = state.products.get("screening") or Screening()
    sc = Screening(
        prev.limit_counts, prev.limit_flags, prev.spikes, prev.spike_samples, prev.spike_flags, out
    )
    return state.evolve(products={**state.products, "screening": sc})


def _nint(x: float) -> int:
    return int(np.floor(x + 0.5)) if x >= 0.0 else int(np.ceil(x - 0.5))


def _timelag_test(state: PeriodState, qc: Qc, freq: float) -> tuple[dict[str, int], dict[str, int]]:
    """The lag of maximum w-gas covariance against the expected lag (V&M 1997, 6h).

    The search window is the one declared on the analyzer's position, else 0 to 0 s, as
    in the reference at this point of the processing.
    """
    tl = qc.tests.timelag
    s, f = state.settings, state.frame
    w = f.col(next(i for i in s.sample_ids if s.variables[i].role is Role.WIND_W))
    hard: dict[str, int] = {}
    soft: dict[str, int] = {}
    for v in s.sample_ids:
        info = s.variables[v]
        if info.role is not Role.GAS:
            continue
        window = state.products.get("lag_windows", {}).get(v, (0.0, 0.0))
        lo, hi = _nint(window[0] * freq), _nint(window[1] * freq)
        ref = _nint(tl.expected_s.get(info.species or "", 0.0) * freq)
        x = f.col(v)
        n = len(w)
        max_cov = def_cov = 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            for i in range(lo, hi + 1):
                n2 = n - abs(i)
                c1, c2 = (w[-i : -i + n2], x[:n2]) if i < 0 else (w[:n2], x[i : i + n2])
                cov = float(np.dot(c1 - c1.mean(), c2 - c2.mean())) / (n2 - 1)
                if i == ref:
                    def_cov = cov
                if abs(cov) > abs(max_cov):
                    max_cov = cov
            rel = (max_cov - def_cov) * 100.0 / def_cov if def_cov != 0.0 else float("nan")
            if def_cov == 0.0 and max_cov != def_cov:
                rel = float("inf")
        hard[v] = int(rel >= tl.hard_flag_pct)
        soft[v] = int(rel >= tl.soft_flag_pct)
    return hard, soft


def _attack_angle(state: PeriodState, aa: AttackAngle) -> int:
    """Share of samples whose angle of attack atan(w/√(u²+v²)) is out of range, or
    whose w is not 0 under a zero horizontal wind (V&M 1997, 6g); 9 without samples."""
    s, f = state.settings, state.frame
    roles = {s.variables[i].role: i for i in s.sample_ids}
    u, v, w = (f.col(roles[r]) for r in (Role.WIND_U, Role.WIND_V, Role.WIND_W))
    valid = ~np.isnan(u) & ~np.isnan(v) & ~np.isnan(w)
    cnt = int(np.count_nonzero(valid))
    if cnt == 0:
        return 9
    uv, vv, wv = u[valid], v[valid], w[valid]
    hwind = np.sqrt(uv**2 + vv**2)
    nonzero = hwind != 0.0
    out = ~nonzero & (wv != 0.0)
    aoa = np.degrees(np.arctan(np.divide(wv, hwind, out=np.zeros_like(hwind), where=nonzero)))
    out |= nonzero & ((aoa < aa.min_deg) | (aoa > aa.max_deg))
    pct = float(np.count_nonzero(out)) / cnt * 1e2
    return 1 if pct >= aa.hard_flag_pct else 0


def _non_steady_wind(state: PeriodState, limit: float) -> int:
    """Relative change of the along- and cross-wind components over the period from a
    linear fit (V&M 1997, 6i); 9 when the mean wind is zero or missing."""
    s, f = state.settings, state.frame
    roles = {s.variables[i].role: i for i in s.sample_ids}
    u_all, v_all = f.col(roles[Role.WIND_U]), f.col(roles[Role.WIND_V])
    ok = ~np.isnan(u_all) & ~np.isnan(v_all)
    u, v = u_all[ok], v_all[ok]
    n = int(np.count_nonzero(ok))
    if n == 0:
        return 9
    u_mean, v_mean = float(np.mean(u)), float(np.mean(v))
    speed = math.sqrt(u_mean**2 + v_mean**2)
    if speed == 0.0 or math.isnan(speed):
        return 9
    sin_phi, cos_phi = v_mean / speed, u_mean / speed
    yaw = math.degrees(math.acos(max(-1.0, min(1.0, cos_phi))))
    if sin_phi < 0.0:
        yaw = 360.0 - yaw
    c = np.cos(PI_REF * yaw / 180.0)
    sn = np.sin(PI_REF * yaw / 180.0)
    u_rot = c * u + sn * v
    v_rot = -sn * u + c * v
    ur_mean, vr_mean = float(np.mean(u_rot)), float(np.mean(v_rot))
    tt = np.arange(n, dtype=np.float64)
    t_sum, t2_sum = float(np.sum(tt)), float(np.sum(tt * tt))
    denom = t2_sum - (t_sum * t_sum) / n
    b_u = (float(np.sum(u_rot * tt)) - ur_mean * t_sum) / denom
    b_v = (float(np.sum(v_rot * tt)) - vr_mean * t_sum) / denom
    du = (ur_mean + b_u * ((n - 1) - t_sum / n)) - (ur_mean + b_u * (0.0 - t_sum / n))
    dv = (vr_mean + b_v * ((n - 1) - t_sum / n)) - (vr_mean + b_v * (0.0 - t_sum / n))
    along = abs(du / ur_mean)
    cross = abs(dv / ur_mean)
    total = abs(math.sqrt(du**2 + dv**2) / ur_mean)
    return int(along >= limit or cross >= limit or total >= limit)


def sample_tests(state: PeriodState, qc: Qc) -> PeriodState:
    """More sample-level tests (plan 11, QC-7): `kid` (the kurtosis index of the first
    differences, repeated values left out), `lg` (the longest gap) and `rv` (repeated
    values), a flag per flux variable (0 pass, 1 hard) in `Screening.test_flags`."""
    from ..physics import vitale as vt

    t = qc.tests
    s, f = state.settings, state.frame
    interval_s = s.interval_us / 1e6
    out: dict[str, dict[str, int]] = {}
    for v in _flux_vars(state):
        x = f.col(v)
        if t.kurtosis_index.enabled:
            kid = vt.kurtosis_of_differences(x)[1]
            out.setdefault("kid", {})[v] = int(kid > t.kurtosis_index.hard_flag)
        if t.longest_gap.enabled:
            lgd = vt.missing(x, interval_s)[2]
            out.setdefault("lg", {})[v] = int(lgd > t.longest_gap.hard_flag_s)
        if t.repeated_values.enabled:
            ok = ~np.isnan(x)
            rep = (x[1:] == x[:-1]) & ok[1:] & ok[:-1]
            share = 100.0 * float(rep.sum()) / max(int(ok.sum()) - 1, 1)
            out.setdefault("rv", {})[v] = int(share > t.repeated_values.hard_flag_pct)
    prev = state.products.get("screening") or Screening()
    flags = {**prev.test_flags, **out}
    sc = Screening(
        prev.limit_counts,
        prev.limit_flags,
        prev.spikes,
        prev.spike_samples,
        prev.spike_flags,
        flags,
    )
    return state.evolve(products={**state.products, "screening": sc})


def feed_sample_flags(state: PeriodState, qc: Qc) -> PeriodState:
    """Sample tests that feed the flag scheme raise the fluxes their flagged variables
    feed to 2: a wind component every flux, the sonic temperature H, a gas its own."""
    t = qc.tests
    fed = [
        name
        for name, test in (
            ("kid", t.kurtosis_index),
            ("lg", t.longest_gap),
            ("rv", t.repeated_values),
        )
        if test.enabled and test.feed_flags
    ]
    sc = state.products.get("screening")
    q = state.products.get("qc")
    if not fed or sc is None or q is None:
        return state
    s = state.settings
    flags = dict(q["qc_flag"])
    for name in fed:
        for v, flag in sc.test_flags.get(name, {}).items():
            if not flag:
                continue
            role = s.variables[v].role
            keys = (
                list(flags)
                if role in (Role.WIND_U, Role.WIND_V, Role.WIND_W)
                else ["H"]
                if role is Role.SONIC_TEMPERATURE
                else [v]
            )
            for k in keys:
                if flags.get(k) is not None:
                    flags[k] = 2
    return state.evolve(products={**state.products, "qc": {**q, "qc_flag": flags}})
