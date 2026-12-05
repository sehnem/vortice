# SPDX-License-Identifier: AGPL-3.0-or-later
"""The checkpoint probe (plan 13): writes the oracle's store format
(`debug/oracle/checkpoint.py`) so vortice runs compare with the reference."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import polars as pl

from ..data.roles import Role
from ..stages.screening import NOT_PERFORMED as _NOT_PERFORMED
from .state import PeriodState, Statistics

# The reference packs per-variable test flags into one decimal digit each, in this
# slot order; the probe packs vortice's per-variable flags the same way to compare.
_FLAG_SLOTS = ("wind_u", "wind_v", "wind_w", "sonic_temperature", "co2", "h2o", "ch4", "n2o")


def _slot(state: PeriodState, var: str) -> str:
    info = state.settings.variables[var]
    return (info.species or "") if info.role is Role.GAS else info.role.value


def pack_gas_flags(state: PeriodState, flags: dict[str, int]) -> float:
    """The time-lag test's four-digit word: CO2, H2O, CH4, N2O; absent gases are 0."""
    by_slot = {_slot(state, v): f for v, f in flags.items()}
    word = 0
    for slot in ("co2", "h2o", "ch4", "n2o"):
        word = word * 10 + by_slot.get(slot, 0)
    return float(word)


def pack_flags(state: PeriodState, flags: dict[str, int], absent: int = 9) -> float:
    by_slot = {_slot(state, v): f for v, f in flags.items()}
    word = 0
    for slot in _FLAG_SLOTS:
        word = word * 10 + by_slot.get(slot, absent)
    return float(word)


_PERIOD = {
    "period_start": pl.Datetime("us"),
    "status": pl.String,
    "error": pl.String,
    "n_raw_records": pl.Int64,
    "used_records": pl.Int64,
}
_SCALAR = {
    "period_start": pl.Datetime("us"),
    "stage": pl.String,
    "quantity": pl.String,
    "value": pl.Float64,
}


def statistics_quantities(st: Statistics) -> Iterable[tuple[str, float]]:
    for k, i in enumerate(st.ids):
        yield f"mean.{i}", float(st.mean[k])
        yield f"stdev.{i}", float(st.stdev[k])
        yield f"skw.{i}", float(st.skewness[k])
        yield f"kur.{i}", float(st.kurtosis[k])
    for (a, b), c in st.cov.items():
        yield f"cov.{a}.{b}", c
    if st.wind_dir is not None:
        yield "wind_dir", st.wind_dir
    if st.wind_dir_stdev is not None:
        yield "wind_dir_stdev", st.wind_dir_stdev


_REF_SLOT = {"co2": "co2", "h2o": "h2o", "ch4": "ch4", "n2o": "gas4"}


def _side(state: PeriodState) -> list[tuple[str, float]]:
    """The closed-path side covariances under the reference's names."""
    side = state.products.get("side_cov", {})
    out = []
    for kind, prefix in (("h2o", "h2ocov_tl_"), ("tc", "tc_cov_tl_")):
        for v, c in side.get(kind, {}).items():
            sp = state.settings.variables[v].species or v
            out.append((prefix + _REF_SLOT.get(sp, sp), c))
    return out


def fit_quantities(data: object) -> Iterable[tuple[str, float]]:
    """A pass's result in the reference's layout. A planar fit: matrices
    `(3, 3, sector)` and planes `(3, sector)` flattened in C order."""
    from ..physics.in_situ import SpectralAssessment
    from ..stages.lag_optimization import LagOptimizationData
    from ..stages.planar_fit import PlanarFitData

    if isinstance(data, SpectralAssessment):
        ref = {"co2": "co2", "h2o": "h2o", "ch4": "ch4", "n2o": "gas4"}
        nan = float("nan")
        yield from ((f"month_classes.{i}", float(c)) for i, c in enumerate(data.month_classes))
        for sp, classes in data.cutoffs.items():
            for i, c in enumerate(classes):
                yield f"cutoffs.{ref[sp]}.{i}", nan if c is None else c
        for i, c in enumerate(data.h2o_rh_cutoffs):
            yield f"h2o_rh_cutoffs.{i}", nan if c is None else c
        if data.h2o_rh_fit is None:
            yield "h2o_rh_fit", nan
        else:
            yield from ((f"h2o_rh_fit.{i}", v) for i, v in enumerate(data.h2o_rh_fit))
        yield from ((f"h2o_rh_range.{i}", v) for i, v in enumerate(data.h2o_rh_range))
        for name in ("ibrom_unstable", "ibrom_stable"):
            m = getattr(data, name)
            if m is None:
                yield name, nan
            else:
                yield from ((f"{name}.{i}", v) for i, v in enumerate(m))
        for sp, n in data.periods.items():
            yield f"periods.{ref[sp]}", float(n)
        return

    if isinstance(data, LagOptimizationData):
        for sp, w in data.gases.items():
            yield from (
                (f"gases.{sp}.{k}", float(getattr(w, k))) for k in ("nominal", "min", "max", "n")
            )
        for i, w in enumerate(data.h2o_classes):
            if w is not None:
                yield from (
                    (f"h2o_classes.{i}.{k}", float(getattr(w, k)))
                    for k in ("nominal", "min", "max", "n")
                )
        yield "rh_class_size", data.rh_class_size
        yield "periods", float(data.periods)
        return
    assert isinstance(data, PlanarFitData)
    n = len(data.ends)
    for idx in range(9 * n):
        rc, sec = divmod(idx, n)
        yield f"pfmat.{idx}", data.matrices[sec][rc]
    for idx in range(3 * n):
        i, sec = divmod(idx, n)
        yield f"pfb.{idx}", data.b[sec][i]
    for sec in range(n):
        yield f"go_planar_fit.{sec}", float(data.fitted[sec])
    yield "pf_subtract_b0", float(data.subtract_b0)
    for sec in range(n):
        yield f"wsect_end.{sec}", data.ends[sec]
    yield "num_sec", float(n)


class CheckpointProbe:
    """Collects checkpoints in memory and writes the store on `close`."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._periods: list[dict[str, object]] = []
        self._scalars: list[tuple[datetime, str, str, float]] = []
        self._fits: list[tuple[datetime, str, str, float]] = []

    def fit(self, name: str, data: object) -> None:
        """A pass before the run, stored apart (`fits/`) at the epoch."""
        epoch = datetime(1970, 1, 1)
        for q, v in fit_quantities(data):
            self._fits.append((epoch, name, q, v))

    def stage(self, start: datetime, name: str, state: PeriodState) -> None:
        if name == "raw_stats" and state.raw_stats is not None:
            self._add(start, name, statistics_quantities(state.raw_stats))
        elif name in ("pre_rotation_stats", "rotated_stats"):
            self._add(start, name, statistics_quantities(state.products[name]))
        elif name == "timelag":
            items: list[tuple[str, float]] = []
            removed = state.products.get("removed", {})
            for v, lag in state.products["lags"].items():
                items += [
                    (f"used_s.{v}", lag.used_s),
                    (f"found_s.{v}", lag.found_s),
                    (f"default_used.{v}", float(lag.default_used)),
                ]
                if v not in removed:
                    items.append((f"samples.{v}", float(lag.samples)))
            self._add(start, name, items)
        elif name == "aligned_stats":
            st = state.products["aligned_stats"]
            ex = state.products["aligned_extra"]
            q = [
                (f"{k}.{v}", float(ex[k][i]))
                for k in ("median", "q1", "q3")
                for i, v in enumerate(st.ids)
            ]
            scal = [(k, float(ex[k])) for k in ("T", "Pr", "daytime")]
            self._add(start, name, [*statistics_quantities(st), *q, *scal, *_side(state)])
        elif name == "random_uncertainty":
            p = state.products
            ghg = {}
            for v in state.settings.sample_ids:
                ghg.setdefault(_slot(state, v), v)
            items = []
            for sl, (raw, nr) in p["ru_raw"].items():
                if sl in ghg:
                    v = ghg[sl]
                    items += [
                        (f"raw.{v}", raw),
                        (f"mahrt98_nr.{v}", nr),
                        (f"scaled.{v}", p["ru_scaled"][sl]),
                    ]
            items += [("scaled.LE", p["ru_scaled"]["LE"]), ("scaled.ET", p["ru_scaled"]["ET"])]
            self._add(start, name, items)
            rho = p["rho"]
            self._add(start, "air_density", [("d", rho.d), ("a", rho.a), ("w", rho.w)])
            self._add(start, "flux_l0", p["flux_l0"].items())
            st = p["fluctuation_stats"]
            gm = p["gas_means"]
            a_mul = p["li7700"][0]
            items = list(statistics_quantities(st))
            for v in gm.chi:
                mult = a_mul if state.settings.variables[v].model == "li7700" else 1.0
                items += [
                    (f"chi.{v}", gm.chi[v] * mult),
                    (f"r.{v}", gm.r[v] * mult),
                    (f"d.{v}", gm.d[v]),
                ]
            amb = p["ambient"]
            items += [
                ("tke", p["tke"]),
                ("T", amb["T"]),
                ("Pr", amb["Pr"]),
                ("RH", p["rh"]),
                ("daytime", p["aligned_extra"]["daytime"]),
                *_side(state),
            ]
            self._add(start, "fluctuation_stats", items)
        elif name == "spectral_factors":
            sp = state.products["spectral"]
            ghg = {}
            for v in state.settings.sample_ids:
                ghg.setdefault(_slot(state, v), v)
            names = {"u": "wind_u", "ts": "sonic_temperature"}
            items = [
                (f"factor.{ghg[names.get(k, k)]}", f)
                for k, f in sp["factors"].items()
                if names.get(k, k) in ghg
            ]
            items.append(("z_d", sp["z_d"]))
            self._add(start, name, items)
        elif name == "flux_levels":
            for lvl in ("flux_l1", "flux_l2", "flux_l3"):
                self._add(start, lvl, state.products[lvl].items())
        elif name == "footprint":
            fp = state.products["footprint"]
            self._add(
                start,
                name,
                [
                    (k, getattr(fp, k))
                    for k in ("peak", "offset", "x10", "x30", "x50", "x70", "x80", "x90")
                ],
            )
        elif name == "qc":
            q = state.products["qc"]
            names = {"wind_u": "u", "sonic_temperature": "ts"}
            items = [(f"qc_flag.{k}", float(v)) for k, v in q["qc_flag"].items() if v is not None]
            items += [(f"st_flg.{names.get(k, k)}", float(v)) for k, v in q["st_flg"].items()]
            items += [(f"dt_flg.{k}", float(v)) for k, v in q["dt_flg"].items()]
            items += [(f"dt_diff.{k}", float(v)) for k, v in q["dt_diff"].items() if v is not None]
            self._add(start, name, items)
        elif name == "storage":
            self._add(start, name, state.products["storage"].items())
        elif name == "ambient":
            a = state.products["air"]
            self._add(start, name, ((k, float(v)) for k, v in vars(a).items()))
        elif name == "rotation":
            self._add(start, name, state.products["rotation"].items())
        elif name == "user_variables":
            pos = {i: v.position for i, v in state.settings.variables.items()}
            means = state.products.get("user_means", {})
            self._add(start, name, ((f"mean.{i}.{pos[i]}", m) for i, m in means.items()))
        elif name == "diagnostics":
            self._add(start, name, state.products.get("diagnostic_counts", {}).items())
        elif name == "biomet":
            bio = state.products.get("biomet")
            if bio is not None and bio.values:
                roles = ("ta", "pa", "rh", "rg", "lwin", "ppfd")
                items = [(k, bio.get(k)) for k in roles]
                items += [(f"passthrough.{k}", v) for k, v in bio.values.items() if k not in roles]
                items += [(f"coverage.{k}", c) for k, c in bio.coverage.items()]
                self._add(start, name, items)
        elif name == "screening":
            sc = state.products["screening"]
            items: list[tuple[str, float]] = []
            items += [(f"absolute_limits.{v}", float(c)) for v, c in sc.limit_counts.items()]
            items += [(f"spikes.{v}", float(c)) for v, c in sc.spikes.items()]
            items += [(f"despiking_passes.{v}", float(c)) for v, c in sc.spike_samples.items()]
            if sc.limit_flags:
                items.append(("flag.al", pack_flags(state, sc.limit_flags)))
            if sc.spike_flags:
                ghg = {v: f for v, f in sc.spike_flags.items() if _slot(state, v) in _FLAG_SLOTS}
                items.append(("flag.sr", pack_flags(state, ghg)))
            for test, code in _NOT_PERFORMED.items():
                flags = sc.test_flags.get(test)
                if flags is None:
                    items.append((f"flag.{test}", float(code)))
                elif "period" in flags:
                    items.append((f"flag.{test}", float(flags["period"])))
                elif test in ("tl", "tl_sf"):
                    items.append((f"flag.{test}", pack_gas_flags(state, flags)))
                else:
                    items.append((f"flag.{test}", pack_flags(state, flags)))
            items += [
                ("records.raw", float(state.n_records)),
                ("records.used", float(state.used_records)),
                ("records.expected", float(state.settings.expected_samples)),
            ]
            self._add(start, name, items)

    def _add(self, start: datetime, stage: str, items: Iterable[tuple[str, float]]) -> None:
        for q, v in items:
            self._scalars.append((start, stage, q, v if not math.isinf(v) else math.nan))

    def period(
        self,
        start: datetime,
        status: str,
        *,
        error: str | None = None,
        n_raw: int | None = None,
        used: int | None = None,
    ) -> None:
        self._periods.append(
            {
                "period_start": start,
                "status": status,
                "error": error,
                "n_raw_records": n_raw,
                "used_records": used,
            }
        )

    def close(self, manifest: dict[str, object]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if self._fits:
            fits = self.root / "fits"
            fits.mkdir(exist_ok=True)
            pl.DataFrame([], schema=_PERIOD).write_parquet(fits / "periods.parquet")
            pl.DataFrame(self._fits, schema=_SCALAR, orient="row").write_parquet(
                fits / "scalars.parquet"
            )
        pl.DataFrame(self._periods, schema=_PERIOD).write_parquet(self.root / "periods.parquet")
        pl.DataFrame(self._scalars, schema=_SCALAR, orient="row").write_parquet(
            self.root / "scalars.parquet"
        )
        (self.root / "manifest.json").write_text(
            json.dumps(
                {"format_version": 1, "writer": "vortice", **manifest}, default=str, indent=2
            )
        )
