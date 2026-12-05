# SPDX-License-Identifier: AGPL-3.0-or-later
"""Biomet: slow meteorological variables reduced to one value per averaging period
(plan 05, IO-9).

A biomet variable is one on a stream other than the EC system's, or one with a slow
role (radiation, humidity, …) recorded in the fast stream itself. A slow stream's
record belongs to the period its interval ends in, (start, end]; each variable's
value is the mean (or sum, minimum, maximum) of its valid records when they cover
enough of the period's expected ones. Air temperature, pressure and relative
humidity outside physical bounds count as missing.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ..config.loader import Config
from ..data.roles import ROLES, Role
from ..data.units import conversion
from ..io.clock import clock_for
from ..io.stream import StreamSource, discover
from ..io.timing import interval_us
from ..station.state import Timeline

RH_MAX = 130.0
# Role → the key the period values are reported under.
ROLE_KEY = {
    Role.AIR_TEMPERATURE: "ta",
    Role.AIR_PRESSURE: "pa",
    Role.RELATIVE_HUMIDITY: "rh",
    Role.GLOBAL_RADIATION: "rg",
    Role.LONGWAVE_IN: "lwin",
    Role.PPFD: "ppfd",
    Role.NET_RADIATION: "rn",
    Role.SOIL_HEAT_FLUX: "g",
}
_GATES = {"ta": (220.0, 340.0), "pa": (40000.0, 110000.0), "rh": (0.0, RH_MAX)}
# Default share of a period's expected records a value needs, %.
_COVERAGE = {
    "ta": 20.0,
    "rh": 20.0,
    "pa": 0.0,
    "rg": 75.0,
    "ppfd": 75.0,
    "lwin": 50.0,
    "rn": 75.0,
    "g": 75.0,
}
_PASSTHROUGH_COVERAGE = 50.0
_EPOCH = datetime(1970, 1, 1)
_US = timedelta(microseconds=1)


@dataclass(frozen=True)
class BiometVariable:
    id: str
    key: str  # ta/pa/rh/rg/lwin/ppfd, or the variable id for the others
    stream: str
    column: str
    units: str | None
    species: str | None
    role: Role
    aggregate: str
    min_coverage_pct: float
    gated: bool


@dataclass
class BiometValues:
    """One period: each variable's value and coverage (%), by key."""

    values: dict[str, float] = field(default_factory=dict)
    coverage: dict[str, float] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)  # key → variable id
    removed: dict[str, str] = field(default_factory=dict)  # key → reason

    def get(self, key: str) -> float:
        return self.values.get(key, math.nan)


def is_biomet(role: Role, stream: str, ec_stream: str) -> bool:
    """A variable outside the fast period frame."""
    return stream != ec_stream or not ROLES[role].sample_level


def variables(config: Config, timeline: Timeline, ec_stream: str) -> list[BiometVariable]:
    """The biomet variables of the station, each once, with its period rules. When
    several variables have one role, `biomet.sources` orders them; else the first."""
    from .settings import aux_variable

    run_default = config.processing.biomet.min_coverage_pct
    sources = config.processing.biomet.sources
    seen: dict[str, BiometVariable] = {}
    by_key: dict[str, list[str]] = {}
    for st in timeline.states:
        owned = st.profile_owned()  # a profile's analyzer and valve
        for v in st.variables.values():
            if v.stream is None or v.column is None or v.id in seen or v.id in owned:
                continue
            if aux_variable(st, v, ec_stream):  # a fast variable on its own stream
                continue
            if v.role in (Role.DIAGNOSTIC,) or not is_biomet(v.role, v.stream, ec_stream):
                continue
            key = (
                ROLE_KEY.get(v.role, v.id) if v.stream != ec_stream or v.role in ROLE_KEY else v.id
            )
            agg = v.aggregate or "mean"
            default = _COVERAGE.get(key, _PASSTHROUGH_COVERAGE)
            cov = 100.0 if agg == "sum" else (run_default if run_default is not None else default)
            seen[v.id] = BiometVariable(
                v.id, key, v.stream, v.column, v.units, v.species, v.role, agg, cov, key in _GATES
            )
            by_key.setdefault(key, []).append(v.id)
    out: list[BiometVariable] = []
    for key, ids in by_key.items():
        order = sources.get(key) or sources.get(_role_name(key)) or ids
        chosen = next((i for i in order if i in ids), ids[0])
        out.append(seen[chosen])
    return out


def _role_name(key: str) -> str:
    return next((r.value for r, k in ROLE_KEY.items() if k == key), key)


def _converted(var: BiometVariable, x: np.ndarray) -> np.ndarray:
    dim = ROLES[var.role].dimension
    if var.units and dim is not None:
        return np.asarray(conversion(dim, var.units, var.species)(x), dtype=np.float64)
    return x


def modal_step_s(ts: pl.Series) -> float:
    """The most frequent interval between consecutive records, s (ties: the first)."""
    steps = (ts.diff().dt.total_microseconds() / 1e6).round(0).drop_nulls()
    if steps.is_empty():
        return 0.0
    counts = (
        pl.DataFrame({"step": steps})
        .with_row_index("first")
        .group_by("step")
        .agg(pl.len().alias("n"), pl.col("first").min())
        .sort(["n", "first"], descending=[True, False])
    )
    return float(counts["step"][0])


@dataclass
class BiometSeries:
    """One slow stream's records: each record's interval end (µs since the epoch,
    ascending) and the values of its variables, in internal units."""

    step_s: float
    ends: np.ndarray
    values: dict[str, np.ndarray]


def load(config: Config, stream_id: str, bvars: list[BiometVariable]) -> BiometSeries:
    stream = next(s for s in config.station.streams if s.id == stream_id)
    src = StreamSource(
        stream,
        discover(stream, config.resolve),
        timedelta(minutes=30),
        zone=config.station.site.timezone,
        clock=clock_for(config, stream_id),
    )
    cols = sorted({v.column for v in bvars})
    frames = [src.reader.read(s.path, cols) for s in src.spans]
    ts = stream.timestamp.column
    if not frames:
        return BiometSeries(0.0, np.empty(0, np.int64), {})
    df = pl.concat(frames, how="diagonal_relaxed")
    step = interval_us(stream.sampling) / 1e6 if stream.sampling else modal_step_s(df[ts])
    return series_of(df, ts, step, stream.timestamp.reference, bvars, stream_id)


def series_of(
    df: pl.DataFrame,
    ts: str,
    step: float,
    reference: str,
    bvars: list[BiometVariable],
    stream_id: str,
) -> BiometSeries:
    """A slow stream's records as a series: duplicated timestamps dropped (the first
    kept), each stamp moved to the end of its `step`-long interval by its `reference`
    (start, middle or end), in time order."""
    deduped = df.unique(subset=ts, keep="first", maintain_order=True)
    if deduped.height < df.height:
        warnings.warn(
            f"biomet stream {stream_id!r}: "
            f"{df.height - deduped.height} duplicate record(s) dropped",
            RuntimeWarning,
            stacklevel=3,
        )
    adjust = {"start": step, "middle": step / 2.0, "end": 0.0}[reference]
    stamps = deduped[ts].dt.epoch("us").to_numpy() + round(adjust * 1e6)
    order = np.argsort(stamps, kind="stable")
    values = {}
    for v in bvars:
        if v.column in deduped.columns:
            x = deduped[v.column].cast(pl.Float64).to_numpy()[order]
            values[v.id] = _converted(v, x)
    return BiometSeries(step, stamps[order], values)


def _reduce(x: np.ndarray, var: BiometVariable, expected: float) -> tuple[float, float]:
    valid = ~np.isnan(x)
    gate = _GATES.get(var.key) if var.gated else None
    if gate is not None:
        valid &= (x > gate[0]) & (x < gate[1])
    n = int(valid.sum())
    coverage = min(100.0, 100.0 * n / expected) if expected > 0 else 0.0
    if n == 0 or coverage < var.min_coverage_pct:
        return math.nan, coverage
    v = x[valid]
    if var.aggregate == "sum":
        return float(v.sum()), coverage
    if var.aggregate == "min":
        return float(v.min()), coverage
    if var.aggregate == "max":
        return float(v.max()), coverage
    if var.aggregate == "last":  # the records are in time order
        return float(v[-1]), coverage
    return float(v.mean()), coverage


def period(
    series: dict[str, BiometSeries],
    bvars: list[BiometVariable],
    start: datetime,
    end: datetime,
    frame_cols: dict[str, np.ndarray] | None = None,
    samples: int = 0,
) -> BiometValues:
    """The period's biomet values; variables in the fast stream are reduced over its
    samples (`frame_cols`, `samples` expected)."""
    out = BiometValues()
    lo_us, hi_us = (start - _EPOCH) // _US, (end - _EPOCH) // _US
    for v in bvars:
        s = series.get(v.stream)
        if s is not None and v.id in s.values:
            lo = np.searchsorted(s.ends, lo_us, side="right")
            hi = np.searchsorted(s.ends, hi_us, side="right")
            expected = (end - start).total_seconds() / s.step_s if s.step_s > 0 else 0.0
            value, cov = _reduce(s.values[v.id][lo:hi], v, expected)
        elif frame_cols is not None and v.id in frame_cols:
            value, cov = _reduce(frame_cols[v.id], v, float(samples))
        else:
            continue
        out.values[v.key] = value
        out.coverage[v.key] = cov
        out.sources[v.key] = v.id
    return out
