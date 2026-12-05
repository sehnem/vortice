# SPDX-License-Identifier: AGPL-3.0-or-later
"""Concentration profiles (plan 04, STN-12; plan 11, QC-5b): each inlet level's
period-mean concentration from a switched-inlet analyzer.

A profile (`profiles.<id>` in the station) names the analyzer's position, the
variable that records the valve state, the valve of each inlet with its height, and
the flush time after a switch. The analyzer's gas variables are the variables at that
position; they and the valve variable stay out of the EC sample set and the biomet
values. A sample belongs to the level whose valve it was recorded on; samples within
the flush time after a valve change are discarded. Every block is read with the
period before it, so a switch just before the block is seen whatever the block size.

Concentrations are taken as mole fractions or mixing ratios in the internal units
(µmol mol-1, mmol mol-1 for H2O); molar densities are converted with the period's
air molar volume when the storage is computed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ..config.loader import Config
from ..config.station import Profile
from ..data.roles import ROLES, Role
from ..data.units import conversion
from ..io.clock import clock_for
from ..io.stream import StreamSource, discover
from ..station.state import StationState, Timeline


@dataclass(frozen=True)
class ProfileGas:
    id: str
    column: str
    species: str
    quantity: str | None
    units: str | None
    scale: tuple[float, float] | None


@dataclass
class ProfileMeans:
    """One period: per species, (height, mean) per level, and the samples used."""

    profile: str
    levels: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    quantity: dict[str, str | None] = field(default_factory=dict)
    used: dict[int, int] = field(default_factory=dict)  # valve → samples kept
    flushed: int = 0


def _gases(state: StationState, profile: Profile) -> list[ProfileGas]:
    out = []
    for v in state.variables.values():
        if v.position != profile.position or v.role is not Role.GAS or v.column is None:
            continue
        out.append(
            ProfileGas(
                v.id,
                v.column,
                v.species or "",
                v.quantity,
                v.units,
                (v.scale.gain, v.scale.offset) if v.scale else None,
            )
        )
    return out


class ProfileReader:
    """The profile streams of a run, read a block at a time."""

    def __init__(self, config: Config, timeline: Timeline, period: timedelta) -> None:
        self.config, self.period = config, period
        self.sources: dict[str, StreamSource] = {}
        self.columns: dict[str, set[str]] = {}
        for st in timeline.states:
            for p in st.profiles.values():
                valve = st.variables.get(p.valve_variable)
                if valve is None or valve.stream is None or valve.column is None:
                    raise ValueError(f"profile valve variable {p.valve_variable!r} is not recorded")
                sid = valve.stream
                cols = self.columns.setdefault(sid, set())
                cols.add(valve.column)
                for g in _gases(st, p):
                    if st.variables[g.id].stream != sid:
                        raise ValueError(
                            f"profile gas {g.id!r} must be on the valve's stream {sid!r}"
                        )
                    cols.add(g.column)
                if sid not in self.sources:
                    stream = next(s for s in config.station.streams if s.id == sid)
                    self.sources[sid] = StreamSource(
                        stream,
                        discover(stream, config.resolve),
                        period,
                        zone=config.station.site.timezone,
                        clock=clock_for(config, sid),
                    )

    def block(self, keys: list[datetime]) -> dict[str, pl.DataFrame]:
        """Each profile stream's records for the block and the period before it, in
        order, with the period each belongs to (`_k`)."""
        out = {}
        for sid, src in self.sources.items():
            ks = [keys[0] - self.period, *keys]
            parts = src.read_block(ks, sorted(self.columns[sid]))
            frames = [p.with_columns(pl.lit(k).alias("_k")) for k, p in parts.items() if p.height]
            out[sid] = (
                pl.concat(frames, how="diagonal_relaxed").sort(src.ts, maintain_order=True)
                if frames
                else pl.DataFrame()
            )
        return out

    def means(self, data: dict[str, pl.DataFrame], k: datetime, state: StationState):
        """The period's ProfileMeans per profile id."""
        out = {}
        for pid, p in state.profiles.items():
            valve = state.variables[p.valve_variable]
            df = data.get(valve.stream or "")
            if df is None or df.is_empty():
                continue
            src = self.sources[valve.stream or ""]
            out[pid] = period_means(pid, p, _gases(state, p), df, src.ts, valve.column or "", k)
        return out


def _converted(g: ProfileGas, x: np.ndarray) -> np.ndarray:
    if g.scale is not None:
        x = x * g.scale[0] + g.scale[1]
    dim = ROLES[Role.GAS].dimension
    if g.units and dim is not None:
        x = np.asarray(conversion(dim, g.units, g.species)(x), dtype=np.float64)
    return x


def period_means(
    pid: str,
    profile: Profile,
    gases: list[ProfileGas],
    df: pl.DataFrame,
    ts: str,
    valve_column: str,
    k: datetime,
) -> ProfileMeans:
    """Level means of period `k` from the ordered records `df` (with context)."""
    t = df[ts].dt.epoch("us").to_numpy()
    valve = df[valve_column].cast(pl.Float64).to_numpy()
    # Time since the last valve change; the first record counts as one.
    change = np.ones(len(valve), dtype=bool)
    change[1:] = valve[1:] != valve[:-1]
    idx = np.where(change, np.arange(len(valve)), 0)
    last = np.maximum.accumulate(idx)
    since_s = (t - t[last]) / 1e6
    mine = (df["_k"] == k).to_numpy()
    keep = mine & (since_s >= profile.flush_s) & ~np.isnan(valve)
    out = ProfileMeans(pid, flushed=int(np.count_nonzero(mine & (since_s < profile.flush_s))))
    for g in gases:
        x = _converted(g, df[g.column].cast(pl.Float64).to_numpy())
        levels = []
        for lv in profile.levels:
            sel = keep & (np.rint(valve) == lv.valve) & ~np.isnan(x)
            n = int(np.count_nonzero(sel))
            out.used[lv.valve] = max(out.used.get(lv.valve, 0), n)
            levels.append((lv.height_m, float(x[sel].mean()) if n else math.nan))
        out.levels[g.species] = levels
        out.quantity[g.species] = g.quantity
    return out
