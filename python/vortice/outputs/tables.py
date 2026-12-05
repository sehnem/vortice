# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rows of the native tables from a period's final state, and the writer (plan 12)."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import tomli_w

from .. import __version__
from ..data.roles import Role
from ..engine.state import PeriodState
from ..stages.logbook import column as logbook_column
from ..stages.parameters import column as parameters_column

if TYPE_CHECKING:
    from ..config.loader import Config
    from ..engine.passes import Fits
from .columns import (
    FLUX_COLUMNS,
    PERIOD_COLUMNS,
    SERIES_QUANTITIES,
    describe,
    gas_columns,
    heat_columns,
    water_columns,
)


def _f(x: Any) -> float | None:
    if x is None:
        return None
    v = float(x)
    return None if math.isnan(v) else v


def flux_row(state: PeriodState) -> dict[str, Any]:
    """The `fluxes` row of one processed period."""
    s = state.settings
    p = state.products
    a = p["air"]
    f3 = p["flux_l3"]
    ru = p["ru_scaled"]
    stor = p.get("storage", {})
    q = p["qc"]["qc_flag"]
    fac = p["spectral"]["factors"]
    fp = p["footprint"]
    height, d = p["heights"]
    pre = p["pre_rotation_stats"]
    gm = p["gas_means"]
    lags = p["lags"]
    amb = p["ambient"]
    row: dict[str, Any] = {
        "period_start": state.frame.start,
        "period_end": state.frame.end,
        "system": s.system,
        "deployment": s.deployment,
        "h": _f(f3["H"]),
        "le": _f(f3["LE"]),
        "et": _f(f3["ET"]),
        "tau": _f(f3["tau"]),
        "ustar": _f(f3["ustar"]),
        "qc_h": q.get("H"),
        "qc_tau": q.get("tau"),
        "rand_err_h": _f(ru.get("sonic_temperature")),
        "rand_err_le": _f(ru.get("LE")),
        "rand_err_tau": _f(ru.get("wind_u")),
        "h_strg": _f(stor.get("H")),
        "le_strg": _f(stor.get("LE")),
        "spectral_factor_tau": _f(fac.get("u")),
        "spectral_factor_h": _f(fac.get("ts")),
        "monin_obukhov_length": _f(a.L),
        "zeta": _f(a.zL),
        "bowen_ratio": _f(a.Bowen),
        "tstar": _f(a.Ts),
        "wind_speed": _f(a.WS),
        "max_wind_speed": _f(a.MWS),
        "wind_dir": _f(pre.wind_dir),
        "wind_dir_stdev": _f(pre.wind_dir_stdev),
        **_winds(state),
        "yaw": _f(p["rotation"]["yaw"]),
        "pitch": _f(p["rotation"]["pitch"]),
        "roll": _f(p["rotation"]["roll"]),
        "sonic_temperature": _f(_mean(p["fluctuation_stats"], _of(state, Role.SONIC_TEMPERATURE))),
        "air_temperature": _f(a.Ta),
        "air_pressure": _f(amb["Pr"]),
        "rh": _f(p["rh"]),
        "vpd": _f(a.VPD),
        "e": _f(a.e),
        "es": _f(a.es),
        "dew_point": _f(a.Td),
        "air_density": _f(p["rho"].a),
        "water_vapor_density": _f(p["rho"].w),
        "specific_humidity": _f(a.Q),
        "air_molar_volume": _f(a.Va),
        "rho_cp": _f(a.RhoCp),
        "latent_heat_vaporization": _f(a.lambda_),
        "tke": _f(p["tke"]),
        "canopy_height": _f(p["canopy_height"]),
        "displacement_height": _f(d),
        "measurement_height": _f(height),
        "roughness_length": _f(p["roughness_length"]),
        "leaf_area_index": _f(p.get("lai", math.nan)),
        "footprint_peak": _f(fp.peak),
        "footprint_offset": _f(fp.offset),
        **{f"footprint_x{k}": _f(getattr(fp, f"x{k}")) for k in (10, 30, 50, 70, 80, 90)},
        "footprint_model": fp.model,
        "daytime": int(p["aligned_extra"]["daytime"]),
    }
    h2o = next((v for v in s.sample_ids if s.variables[v].species == "h2o"), None)
    row["qc_le"] = q.get(h2o) if h2o else None
    row |= energy_balance(state, row)
    rot = p.get("rotated_stats")
    v_id = _of(state, Role.WIND_V)
    row["v_sigma"] = (
        _f(float(dict(zip(rot.ids, rot.stdev, strict=True)).get(v_id, math.nan)))
        if rot is not None and v_id is not None
        else None
    )
    vit = p["qc"].get("vitale")
    if vit is not None:
        for key, name in (("H", "h"), ("tau", "tau")):
            rec = vit.get(key, {})
            row[f"vitale_{name}"] = rec.get("statement")
            row[f"vitale_tests_{name}"] = rec.get("tests") or None
            row[f"vitale_outlier_{name}"] = None
    og = p.get("ogive", {})
    for name in ("h", "tau"):
        row[f"ogive_low_fraction_{name}"] = _f(og.get("low_fraction", {}).get(name, math.nan))
        row[f"ogive_flag_{name}"] = og.get("flag", {}).get(name)
    del height
    for g in gases(state):
        sl = s.variables[g].species or g
        row[f"{g}_flux"] = _f(f3.get(g))
        row[f"qc_{g}_flux"] = q.get(g)
        row[f"rand_err_{g}_flux"] = _f(ru.get(sl))
        row[f"{g}_strg"] = _f(stor.get(g))
        row[f"{g}_spectral_factor"] = _f(fac.get(sl))
        # The LI-7700's mole fractions take its spectroscopic multiplier (McDermitt
        # et al. 2011).
        mul = p["li7700"][0] if s.variables[g].model == "li7700" else 1.0
        row[f"{g}_mole_fraction"] = _f(gm.chi.get(g, math.nan) * mul)
        row[f"{g}_mixing_ratio"] = _f(gm.r.get(g, math.nan) * mul)
        row[f"{g}_molar_density"] = _f(gm.d.get(g))
        lag = lags.get(g)
        removed = g in p.get("removed", {})
        row[f"{g}_time_lag"] = _f(lag.used_s) if lag and not removed else None
        row[f"{g}_time_lag_default_used"] = int(lag.default_used) if lag else None
        row[f"{g}_time_lag_source"] = lag.source if lag else None
        row[f"{g}_time_lag_snr"] = _f(lag.snr) if lag else None
        if vit is not None:
            rec = vit.get(g, {})
            row[f"{g}_vitale"] = rec.get("statement")
            row[f"{g}_vitale_tests"] = rec.get("tests") or None
            row[f"{g}_vitale_outlier"] = None
        og = p.get("ogive", {})
        row[f"{g}_ogive_low_fraction"] = _f(og.get("low_fraction", {}).get(g, math.nan))
        row[f"{g}_ogive_flag"] = og.get("flag", {}).get(g)
        det = p.get("detection", {})
        row[f"{g}_flux_lod"] = _f(det.get("lod", {}).get(g, math.nan))
        row[f"{g}_noise_sd"] = _f(det.get("noise_sd", {}).get(g, math.nan))
        w_rot = row["w_rot"]
        dg = gm.d.get(g)
        scale = 1.0 if sl == "h2o" else 1e3
        row[f"{g}_v_adv"] = (
            w_rot * dg * scale
            if w_rot is not None and dg is not None and not math.isnan(dg) and dg >= 0.0
            else None
        )
    return row


def energy_balance(state: PeriodState, row: dict[str, Any]) -> dict[str, float | None]:
    """The surface energy balance (Foken 2008; plan 12, OUT-11) when the station has
    net radiation and soil heat flux: available energy Rn - G (less the H and LE
    storage when they exist), H + LE, their ratio and the residual."""
    bio = state.products.get("biomet")
    rn = bio.get("rn") if bio is not None else math.nan
    g = bio.get("g") if bio is not None else math.nan
    out: dict[str, float | None] = {
        "net_radiation": _f(rn),
        "soil_heat_flux": _f(g),
        "available_energy": None,
        "h_plus_le": None,
        "energy_balance_ratio": None,
        "energy_balance_residual": None,
    }
    h, le = row.get("h"), row.get("le")
    if math.isnan(rn) or math.isnan(g):
        return out
    available = rn - g
    for s in (row.get("h_strg"), row.get("le_strg")):
        if s is not None and math.isfinite(s):
            available -= s
    out["available_energy"] = available
    if h is None or le is None or math.isnan(h) or math.isnan(le):
        return out
    out["h_plus_le"] = h + le
    out["energy_balance_ratio"] = (h + le) / available if available != 0.0 else None
    out["energy_balance_residual"] = available - (h + le)
    return out


def _of(state: PeriodState, role: Role) -> str | None:
    s = state.settings
    return next((v for v in s.sample_ids if s.variables[v].role is role), None)


def _mean(st, var: str | None) -> float:
    if var is None:
        return math.nan
    return float(dict(zip(st.ids, st.mean, strict=True)).get(var, math.nan))


def _winds(state: PeriodState) -> dict[str, float | None]:
    p = state.products
    out = {}
    for stage, suffix in (("pre_rotation_stats", "unrot"), ("rotated_stats", "rot")):
        st = p[stage]
        for c, role in zip("uvw", (Role.WIND_U, Role.WIND_V, Role.WIND_W), strict=True):
            out[f"{c}_{suffix}"] = _f(_mean(st, _of(state, role)))
    return out


def statistics_row(state: PeriodState) -> dict[str, Any]:
    """Moments of every variable at the fluctuation stage, covariances with w,
    quartiles of the aligned samples."""
    p = state.products
    st = p["fluctuation_stats"]
    ex = p["aligned_extra"]
    w = _of(state, Role.WIND_W)
    row: dict[str, Any] = {"period_start": state.frame.start, "system": state.settings.system}
    for k, v in enumerate(st.ids):
        row[f"{v}_mean"] = _f(st.mean[k])
        row[f"{v}_stdev"] = _f(st.stdev[k])
        row[f"{v}_skewness"] = _f(st.skewness[k])
        row[f"{v}_kurtosis"] = _f(st.kurtosis[k])
        row[f"{v}_var"] = _f(st.cov.get((v, v)))
        if w is not None:
            row[f"cov_w_{v}"] = _f(st.cov.get((w, v), st.cov.get((v, w))))
    ids = p["aligned_stats"].ids
    for name in ("median", "q1", "q3"):
        for i, v in enumerate(ids):
            row[f"{v}_{name}"] = _f(ex[name][i])
    return row


def flux_levels_row(state: PeriodState) -> dict[str, Any]:
    """Every flux at levels 0-3."""
    p = state.products
    row: dict[str, Any] = {"period_start": state.frame.start, "system": state.settings.system}
    for n, lvl in enumerate(("flux_l0", "flux_l1", "flux_l2", "flux_l3")):
        f = p[lvl]
        row[f"h_l{n}"] = _f(f.get("H"))
        row[f"le_l{n}"] = _f(f.get("LE"))
        row[f"tau_l{n}"] = _f(f.get("tau"))
        row[f"ustar_l{n}"] = _f(f.get("ustar"))
        for g in gases(state):
            row[f"{g}_flux_l{n}"] = _f(f.get(g))
            row[f"e_{g}_l{n}"] = _f(f.get(f"E_{g}"))
            row[f"hi_{g}_l{n}"] = _f(f.get(f"Hi_{g}"))
    return row


def qc_tests_row(state: PeriodState) -> dict[str, Any]:
    """Every screening test's flag per variable, spike and limit counts, diagnostic
    counts, steady-state and ITC values and classes."""
    p = state.products
    sc = p.get("screening")
    row: dict[str, Any] = {"period_start": state.frame.start, "system": state.settings.system}
    if sc is not None:
        row.update({f"spikes_{v}": c for v, c in sc.spikes.items()})
        row.update({f"absolute_limits_{v}": c for v, c in sc.limit_counts.items()})
        row.update({f"sr_{v}": f for v, f in sc.spike_flags.items()})
        row.update({f"al_{v}": f for v, f in sc.limit_flags.items()})
        for test, flags in sc.test_flags.items():
            for v, flag in flags.items():
                row[test if v == "period" else f"{test}_{v}"] = flag
    for k, c in p.get("diagnostic_counts", {}).items():
        row[f"diag_{k.replace('.', '_')}"] = _f(c)
    qc = p.get("qc", {})
    for kind in ("st", "dt"):
        for v, x in qc.get(f"{kind}_diff", {}).items():
            row[f"{kind}_diff_{v}"] = x
        for v, x in qc.get(f"{kind}_flg", {}).items():
            row[f"{kind}_flag_{v}"] = x
    return row


def biomet_row(state: PeriodState) -> dict[str, Any] | None:
    bio = state.products.get("biomet")
    if bio is None or not bio.values:
        return None
    row: dict[str, Any] = {"period_start": state.frame.start, "system": state.settings.system}
    row.update({k: _f(v) for k, v in bio.values.items()})
    row.update({f"coverage_{k}": _f(c) for k, c in bio.coverage.items()})
    return row


def user_variables_row(state: PeriodState) -> dict[str, Any] | None:
    means = state.products.get("user_means", {})
    if not means:
        return None
    row: dict[str, Any] = {"period_start": state.frame.start, "system": state.settings.system}
    row.update({f"{v}_mean": _f(m) for v, m in means.items()})
    return row


def spectra_rows(state: PeriodState, only: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    """The period's binned spectra and cospectra with w (SPC-9), one row per variable
    and bin; `only` keeps those variables (a secondary channel's reported ones)."""
    out = state.products.get("spectral_output")
    if out is None:
        return []
    ids, sp = out
    rows = []
    for j, v in enumerate(ids):
        if only is not None and v not in only:
            continue
        for b in range(len(sp.count)):
            rows.append(
                {
                    "period_start": state.frame.start,
                    "system": state.settings.system,
                    "variable": v,
                    "bin": b,
                    "frequency": _f(sp.freq[b]),
                    "count": int(sp.count[b]),
                    "spectrum": _f(sp.spectra[j, b]),
                    "cospectrum": _f(sp.cospectra[j, b]),
                }
            )
    return rows


_WATER_FIXED = ("le", "et", "qc_le", "rand_err_le", "le_strg")
_HEAT_FIXED = ("h", "qc_h", "rand_err_h", "h_strg", "spectral_factor_h")


def vitale_outliers(rows: list[dict[str, Any]], config) -> None:
    """Stage 2 of the robust cleaning (Vitale et al. 2020; plan 11, QC-11), in place:
    per system and flux, the outliers of the run's half-hourly series; an outlier
    with a ModEr statement is rejected (its quality flag set to 2)."""
    from datetime import timedelta

    import numpy as np

    from ..io.timing import interval_us
    from ..physics.vitale import MOD, outliers

    if not rows:
        return
    step = timedelta(microseconds=interval_us(config.processing.processing.averaging))
    per_day = round(timedelta(days=1) / step)
    by_system: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_system.setdefault(r["system"], []).append(r)
    for part in by_system.values():
        part.sort(key=lambda r: r["period_start"])
        t0 = part[0]["period_start"]
        n = (part[-1]["period_start"] - t0) // step + 1
        index = [(r["period_start"] - t0) // step for r in part]
        fluxes = [
            ("h", "qc_h", "vitale_h", "vitale_outlier_h"),
            ("tau", "qc_tau", "vitale_tau", "vitale_outlier_tau"),
        ]
        keys = {k for r in part for k in r}
        for key in sorted(keys):
            if key.endswith("_vitale"):
                g = key[: -len("_vitale")]
                fluxes.append((f"{g}_flux", f"qc_{g}_flux", key, f"{g}_vitale_outlier"))
        for value, qc, statement, flag in fluxes:
            y = np.full(n, np.nan)
            for i, r in zip(index, part, strict=True):
                v = r.get(value)
                if v is not None and (r.get(qc) or 0) < 2:  # rejected ones don't shape it
                    y[i] = v
            out = outliers(y, per_day)
            for i, r in zip(index, part, strict=True):
                if statement not in r:
                    continue
                r[flag] = int(out[i]) if r.get(value) is not None else None
                if out[i] and r.get(statement) == MOD:
                    r[qc] = 2


def _supertype(dtypes: list[pl.DataType]) -> pl.DataType:
    """One dtype for a column across parts: the non-null ones' common type."""
    real = [d for d in dtypes if d != pl.Null]
    if not real:
        return pl.Null()
    if all(d == real[0] for d in real):
        return real[0]
    if all(d.is_numeric() for d in real):
        return pl.Float64()
    return pl.String()


def _assemble(
    paths: list[Path], into: Path, order: list[str] | None, updates: pl.DataFrame | None
) -> list[str]:
    """Rewrite parts with one schema (the columns of `order`, else every column in
    first-seen order), `updates` applied by (system, period_start); returns the
    columns."""
    schemas = [pl.read_parquet_schema(p) for p in paths]
    cols: list[str] = list(order) if order is not None else []
    if order is None:
        for sc in schemas:
            cols += [c for c in sc if c not in cols]
    extra = [updates.schema] if updates is not None else []
    dtypes = {c: _supertype([sc[c] for sc in [*schemas, *extra] if c in sc]) for c in cols}
    for c in ("period_start", "period_end"):
        if c in dtypes:
            dtypes[c] = pl.Datetime("us")
    into.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(paths):
        df = pl.read_parquet(p)
        if updates is not None and updates.width > 2:
            upd = updates.select(
                [c for c in updates.columns if c in ("system", "period_start") or c in df.columns]
            )
            upd = upd.with_columns(pl.col("period_start").cast(df.schema["period_start"]))
            df = df.update(upd, on=["system", "period_start"], how="left", include_nulls=True)
        df = df.select(
            [
                (pl.col(c) if c in df.columns else pl.lit(None)).cast(dtypes[c]).alias(c)
                for c in cols
            ]
        )
        df.write_parquet(into / f"{i:06d}.parquet")
    return cols


def _merge_channel(
    row: dict[str, Any],
    other: dict[str, Any],
    reported: tuple[str, ...],
    state: PeriodState,
    water: bool = False,
) -> None:
    """A secondary channel's columns into the primary channel's row (plan 15, S2):
    those naming one of its reported gases, and for a reported H2O its own latent
    heat (`le_<id>`, …)."""
    import re

    pats = [re.compile(rf"(^|_){re.escape(g)}(_|$)") for g in reported]
    for key, val in other.items():
        if any(p.search(key) for p in pats):
            row[key] = val
    if water and any(state.settings.variables[g].role is Role.SONIC_TEMPERATURE for g in reported):
        g = reported[0]  # a fast thermocouple's own sensible heat (plan 15, S12)
        for name in _HEAT_FIXED:
            row[f"{name}_{g}"] = other.get(name)
        return
    if water and any(state.settings.variables[g].species == "h2o" for g in reported):
        g = next(g for g in reported if state.settings.variables[g].species == "h2o")
        for name in _WATER_FIXED:
            row[f"{name}_{g}"] = other.get(name)


def gases(state: PeriodState) -> list[str]:
    s = state.settings
    return [v for v in s.sample_ids if s.variables[v].role is Role.GAS]


OPTIONAL = ("statistics", "qc_tests", "flux_levels", "biomet", "user_variables", "spectra")


class TableWriter:
    """Collects rows and writes the tables, the data dictionary and the run record."""

    def __init__(self, out: Path, tables: tuple[str, ...] = ("biomet", "user_variables")) -> None:
        self.out = out
        self.tables = tables
        self.fluxes: list[dict[str, Any]] = []
        self.periods: list[dict[str, Any]] = []
        self.extra: dict[str, list[dict[str, Any]]] = {t: [] for t in OPTIONAL}
        self.gas_ids: list[str] = []
        self.fits: Fits | None = None  # the passes' results, written beside the tables
        self.system_fits: dict[str, Fits | None] = {}  # several systems: each one's
        self.formats: tuple[str, ...] = ("parquet",)
        self.missing = ""
        self.config: Config | None = None  # the station tables are written from it
        self.species: dict[str, str] = {}  # gas variable id → species
        self.roles: dict[str, str] = {}  # role → variable id (wind, sonic temperature)
        self.water_channels: list[str] = []  # secondary H2O variables (their own LE)
        self.heat_channels: list[str] = []  # fast thermocouples (their own H)
        # Each system's deployments, as first seen (resolved.toml).
        self.deployments: dict[tuple[str, str], dict] = {}
        # Streaming (plan 12, OUT-2): with a spill folder the rows of each block go to
        # part files; only the run's small metadata stays in memory.
        self.spill_dir: Path | None = None
        self._parts: dict[str, list[Path]] = {}
        self._ids_all: set[str] = set()
        self._windows: dict[str, tuple[datetime, datetime]] = {}
        self._spilled_status: dict[str, int] = {}

    def add(
        self,
        start: datetime,
        status: str,
        reason: str | None,
        state: PeriodState | None,
        system: str = "",
        numerics: str = "",
    ) -> None:
        if state is not None:
            key = (state.settings.system, state.settings.deployment)
            if key not in self.deployments:
                from .resolved import deployment

                self.deployments[key] = deployment(state)
            row = flux_row(state)
            channels = state.products.get("channels", ())
            for reported, sec in channels:
                _merge_channel(row, flux_row(sec), reported, sec, water=True)
                if sec.settings.variables[reported[0]].role is Role.SONIC_TEMPERATURE:
                    if reported[0] not in self.heat_channels:
                        self.heat_channels.append(reported[0])
                    continue
                for g in reported:
                    if g not in self.gas_ids:
                        self.gas_ids.append(g)
                    self.species[g] = sec.settings.variables[g].species or g
                    if self.species[g] == "h2o" and g not in self.water_channels:
                        self.water_channels.append(g)
            self.fluxes.append(row)
            for g in gases(state):
                if g not in self.gas_ids:
                    self.gas_ids.append(g)
                self.species[g] = state.settings.variables[g].species or g
            for role in (Role.WIND_U, Role.WIND_V, Role.WIND_W, Role.SONIC_TEMPERATURE):
                if (v := _of(state, role)) is not None:
                    self.roles[role.value] = v
            builders = {
                "statistics": statistics_row,
                "qc_tests": qc_tests_row,
                "flux_levels": flux_levels_row,
                "biomet": biomet_row,
                "user_variables": user_variables_row,
            }
            for t, build in builders.items():
                if t in self.tables and (r := build(state)) is not None:
                    for reported, sec in channels:
                        if (sr := build(sec)) is not None:
                            _merge_channel(r, sr, reported, sec)
                    self.extra[t].append(r)
            if "spectra" in self.tables:
                self.extra["spectra"] += spectra_rows(state)
                for reported, sec in channels:
                    self.extra["spectra"] += spectra_rows(sec, reported)
        amb = state.products.get("ambient", {}) if state else {}
        sectors = state.settings.excluded_sectors if state else ()
        removed = state.products.get("removed", {}) if state else {}
        origins = state.products.get("origins", {}) if state else {}
        rms = state.products.get("fit_rms", {}) if state else {}
        clocks = state.products.get("clock_offsets", {}) if state else {}
        self.periods.append(
            {
                "period_start": start,
                "system": state.settings.system if state else system,
                "status": status,
                "reason": reason,
                "records_expected": state.settings.expected_samples if state else None,
                "records_used": state.used_records if state else None,
                "deployment": state.settings.deployment if state else None,
                "station_state": state.station.digest if state else None,
                "numerics": state.settings.numerics if state else numerics,
                "vortice_version": __version__,
                "records_read": int((~state.frame.padding).sum()) if state else None,
                "ambient_temperature_source": amb.get("T_source"),
                "ambient_pressure_source": amb.get("Pr_source"),
                "excluded_sectors": ";".join(f"{a:g}-{b:g}" for a, b in sectors) or None,
                "north_offset": state.settings.north_offset_deg if state else None,
                "declination": state.settings.declination[0] if state else None,
                "declination_origin": state.settings.declination[1] if state else None,
                "removed": ";".join(f"{v}:{r}" for v, r in removed.items()) or None,
                **{f"{q}_origin": origins.get(q) for q in SERIES_QUANTITIES},
                "storage_method": state.products.get("storage_method") if state else None,
                "water_source": state.settings.water_source if state else None,
                "sonic_temperature_source": state.products.get("sonic_temperature_source")
                if state
                else None,
                "split_period": state.products.get("split") if state else None,
                "_ids": tuple(state.settings.sample_ids) if state else None,
                "logbook": logbook_column(state),
                "parameters_from_data": parameters_column(state),
                "clock_offsets": ";".join(f"{k}:{v:+.3f}" for k, v in clocks.items()) or None,
                "series_fit_rms": ";".join(f"{q}:{r:.6g}" for q, r in rms.items()) or None,
            }
        )

    def _write_fits(self) -> None:
        """Each system's fits in the fit envelope (plan 03, CFG-9)."""
        from dataclasses import replace

        from ..engine import fit_file

        each = self.system_fits or {"": self.fits}
        for name, f in each.items():
            if f is None:
                continue
            tag = f"_{name}" if name else ""
            window = self._window(name)
            cfg = self.config
            if cfg is not None and name:
                cfg = replace(cfg, system=name)
            for kind, data, periods in (
                ("planar_fit", f.planar_fit, lambda d: sum(d.counts)),
                ("timelag_optimization", f.lag_optimization, lambda d: d.periods),
                (
                    "spectral_assessment",
                    f.spectral_assessment,
                    lambda d: max(d.periods.values(), default=0),
                ),
            ):
                if data is None:
                    continue
                path = self.out / f"{kind}{tag}.toml"
                if cfg is None:
                    path.write_text(tomli_w.dumps({"payload": data.to_doc()}))
                else:
                    fit_file.write(path, kind, data.to_doc(), cfg, window, periods(data))

    def spill(self) -> None:
        """Write the rows held so far to part files and drop them (OUT-2)."""
        if self.spill_dir is None:
            return
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        for r in self.fluxes:
            a, b = r["period_start"], r["period_end"]
            lo, hi = self._windows.get(r["system"], (a, b))
            self._windows[r["system"]] = (min(lo, a), max(hi, b))
        for r in self.periods:
            self._ids_all |= set(r.get("_ids") or ())
            self._spilled_status[r["status"]] = self._spilled_status.get(r["status"], 0) + 1
        batches = {
            "fluxes": self.fluxes,
            "periods": [
                {**r, "_ids": None if r.get("_ids") is None else ";".join(r["_ids"])}
                for r in self.periods
            ],
            **self.extra,
        }
        for t, rows in batches.items():
            if not rows:
                continue
            paths = self._parts.setdefault(t, [])
            path = self.spill_dir / f"{t}-{len(paths):06d}.parquet"
            pl.DataFrame(rows, infer_schema_length=None).write_parquet(path)
            paths.append(path)
        self.fluxes, self.periods = [], []
        self.extra = {t: [] for t in OPTIONAL}

    def status_counts(self) -> dict[str, int]:
        """Periods per status, those already spilled included."""
        out = dict(self._spilled_status)
        for r in self.periods:
            out[r["status"]] = out.get(r["status"], 0) + 1
        return out

    def _window(self, system: str) -> tuple[datetime, datetime] | None:
        rows = [r for r in self.fluxes if not system or r["system"] == system]
        spans = [(r["period_start"], r["period_end"]) for r in rows]
        spans += [w for s, w in self._windows.items() if not system or s == system]
        if not spans:
            return None
        return min(a for a, _ in spans), max(b for _, b in spans)

    def extend(self, other: TableWriter) -> None:
        for t, paths in other._parts.items():
            self._parts.setdefault(t, []).extend(paths)
        self._ids_all |= other._ids_all
        for k, n in other._spilled_status.items():
            self._spilled_status[k] = self._spilled_status.get(k, 0) + n
        for s, (a, b) in other._windows.items():
            lo, hi = self._windows.get(s, (a, b))
            self._windows[s] = (min(lo, a), max(hi, b))
        for g in other.water_channels:
            if g not in self.water_channels:
                self.water_channels.append(g)
        for g in other.heat_channels:
            if g not in self.heat_channels:
                self.heat_channels.append(g)
        for k, d in other.deployments.items():
            if k not in self.deployments or d["first_period"] < self.deployments[k]["first_period"]:
                self.deployments[k] = d
        self.fluxes += other.fluxes
        self.periods += other.periods
        for t, rows in other.extra.items():
            self.extra[t] += rows
        for g in other.gas_ids:
            if g not in self.gas_ids:
                self.gas_ids.append(g)
        self.species |= other.species
        self.roles |= other.roles

    def _close_streaming(self, record: dict[str, Any]) -> None:
        """close() over the part files: unified schemas, the cross-period steps from
        the columns they need only, each table sorted by period on Polars' streaming
        engine."""
        import shutil

        self.spill()
        names = [
            c.name
            for c in [
                *FLUX_COLUMNS,
                *gas_columns(self.gas_ids),
                *water_columns(self.water_channels),
                *heat_columns(self.heat_channels),
            ]
        ]
        updates = None
        if self.config is not None and self.config.processing.qc.scheme == "vitale_20":
            updates = self._vitale_updates()
        tmp = self.out / ".assemble"
        shutil.rmtree(tmp, ignore_errors=True)
        written: dict[str, list[str]] = {}
        for t, paths in self._parts.items():
            if t not in ("fluxes", "periods") and t not in self.tables:
                continue
            order = names if t == "fluxes" else None
            cols = _assemble(paths, tmp / t, order, updates if t == "fluxes" else None)
            if t == "periods":
                cols = [c for c in cols if c != "_ids"] + ["not_deployed"]
            target = self.out / f"{t}.parquet"
            lf = pl.scan_parquet(tmp / t / "*.parquet")
            if t == "periods":
                everywhere = sorted(self._ids_all)
                lf = lf.with_columns(
                    pl.col("_ids")
                    .map_elements(
                        lambda s, every=everywhere: (
                            ";".join(i for i in every if i not in s.split(";")) or None
                        ),
                        return_dtype=pl.String,
                    )
                    .alias("not_deployed")
                ).drop("_ids")
            lf.sort("period_start", maintain_order=True).sink_parquet(target)
            written[t] = cols
        shutil.rmtree(tmp, ignore_errors=True)
        if "fluxes" not in written:
            pl.DataFrame({n: [] for n in names}).write_parquet(self.out / "fluxes.parquet")
            written["fluxes"] = names
        self._write_fits()
        tables: dict[str, Path] = {t: self.out / f"{t}.parquet" for t in written}
        if self.config is not None:
            from .resolved import write as write_resolved
            from .station import tables as station_tables

            write_resolved(
                self.out / "resolved.toml",
                self.config,
                sorted(self.deployments.values(), key=lambda d: (d["system"], d["first_period"])),
            )
            for t, df in station_tables(self.config).items():
                df.write_parquet(self.out / f"{t}.parquet")
                tables[t] = self.out / f"{t}.parquet"
        if "csv" in self.formats:
            for t, path in tables.items():
                pl.scan_parquet(path).sink_csv(self.out / f"{t}.csv", null_value=self.missing)
        cols = [
            *FLUX_COLUMNS,
            *gas_columns(self.gas_ids),
            *water_columns(self.water_channels),
            *heat_columns(self.heat_channels),
        ]
        dictionary = [
            {"name": c.name, "table": c.table, "unit": c.unit, "description": c.description}
            for c in [*cols, *PERIOD_COLUMNS]
        ]
        for t, names_t in written.items():
            if t in ("fluxes", "periods"):
                continue
            for name in names_t:
                c = describe(t, name)
                dictionary.append(
                    {"name": name, "table": t, "unit": c.unit, "description": c.description}
                )
        (self.out / "columns.json").write_text(json.dumps(dictionary, indent=2, ensure_ascii=False))
        record = {**record, "species": self.species, "roles": self.roles}
        (self.out / "run.json").write_text(json.dumps(record, indent=2, default=str))
        if self.spill_dir is not None:
            shutil.rmtree(self.spill_dir, ignore_errors=True)

    def _vitale_updates(self) -> pl.DataFrame:
        """Stage 2 of the robust cleaning over the flux parts' columns it needs."""
        need = {"period_start", "system", "h", "qc_h", "vitale_h", "vitale_outlier_h", "tau"}
        need |= {"qc_tau", "vitale_tau", "vitale_outlier_tau"}
        for g in self.gas_ids:
            need |= {f"{g}_flux", f"qc_{g}_flux", f"{g}_vitale", f"{g}_vitale_outlier"}
        frames = []
        for p in self._parts["fluxes"]:
            have = [c for c in pl.read_parquet_schema(p) if c in need]
            frames.append(pl.read_parquet(p, columns=have))
        rows = pl.concat(frames, how="diagonal_relaxed").to_dicts()
        assert self.config is not None
        vitale_outliers(rows, self.config)
        keep = (
            [
                c
                for c in rows[0]
                if c.startswith(("qc_", "vitale_outlier")) or c.endswith("_vitale_outlier")
            ]
            if rows
            else []
        )
        return pl.DataFrame(
            [{k: r.get(k) for k in ("system", "period_start", *keep)} for r in rows],
            infer_schema_length=None,
        )

    def close(self, record: dict[str, Any]) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        if self._parts:
            self._close_streaming(record)
            return
        if self.config is not None and self.config.processing.qc.scheme == "vitale_20":
            vitale_outliers(self.fluxes, self.config)
        cols = [
            *FLUX_COLUMNS,
            *gas_columns(self.gas_ids),
            *water_columns(self.water_channels),
            *heat_columns(self.heat_channels),
        ]
        names = [c.name for c in cols]
        fl = (
            pl.DataFrame(
                [
                    {n: r.get(n) for n in names}
                    for r in sorted(self.fluxes, key=lambda r: r["period_start"])
                ],
                schema_overrides={
                    "period_start": pl.Datetime("us"),
                    "period_end": pl.Datetime("us"),
                },
                infer_schema_length=None,
            )
            if self.fluxes
            else pl.DataFrame({n: [] for n in names})
        )
        fl.write_parquet(self.out / "fluxes.parquet")
        self._write_fits()
        if self.config is not None:
            from .resolved import write as write_resolved

            write_resolved(
                self.out / "resolved.toml",
                self.config,
                sorted(self.deployments.values(), key=lambda d: (d["system"], d["first_period"])),
            )
        # One schema across deployments: a variable of the run that a period's
        # deployment doesn't have is reported as not deployed (plan 04, STN-4).
        everywhere = {i for r in self.periods for i in (r.get("_ids") or ())}
        rows = [
            {
                **{k: v for k, v in r.items() if k != "_ids"},
                "not_deployed": ";".join(sorted(everywhere - set(r["_ids"]))) or None
                if r.get("_ids") is not None
                else None,
            }
            for r in self.periods
        ]
        pr = pl.DataFrame(sorted(rows, key=lambda r: r["period_start"]), infer_schema_length=None)
        pr.write_parquet(self.out / "periods.parquet")
        written = {"fluxes": fl, "periods": pr}
        for t, rows in self.extra.items():
            if t in self.tables and rows:
                df = pl.DataFrame(
                    sorted(rows, key=lambda r: r["period_start"]), infer_schema_length=None
                )
                df.write_parquet(self.out / f"{t}.parquet")
                written[t] = df
        if self.config is not None:
            from .station import tables as station_tables

            for t, df in station_tables(self.config).items():
                df.write_parquet(self.out / f"{t}.parquet")
                written[t] = df
        if "csv" in self.formats:
            for t, df in written.items():
                df.write_csv(self.out / f"{t}.csv", null_value=self.missing)
        dictionary = [
            {"name": c.name, "table": c.table, "unit": c.unit, "description": c.description}
            for c in [*cols, *PERIOD_COLUMNS]
        ]
        for t, df in written.items():
            if t in ("fluxes", "periods") or t.startswith("station_"):
                continue
            for name in df.columns:
                c = describe(t, name)
                dictionary.append(
                    {"name": name, "table": t, "unit": c.unit, "description": c.description}
                )
        (self.out / "columns.json").write_text(json.dumps(dictionary, indent=2, ensure_ascii=False))
        record = {**record, "species": self.species, "roles": self.roles}
        (self.out / "run.json").write_text(json.dumps(record, indent=2, default=str))
