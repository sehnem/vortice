# SPDX-License-Identifier: AGPL-3.0-or-later
"""Period state, stage results and skips (plan 06, ENG-1)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from ..station.state import StationState
from .frame import Frame
from .settings import PeriodSettings


@dataclass(frozen=True)
class Skip:
    """A period that is not processed further, with its reason code."""

    reason: str


@dataclass(frozen=True)
class Statistics:
    """A statistics snapshot over the frame's variables (immutable arrays)."""

    ids: tuple[str, ...]
    n: Any
    mean: Any
    stdev: Any
    skewness: Any
    kurtosis: Any
    cov: dict[tuple[str, str], float]
    wind_dir: float | None = None
    wind_dir_stdev: float | None = None


@dataclass(frozen=True)
class PeriodState:
    settings: PeriodSettings
    frame: Frame
    station: StationState
    n_records: int = 0
    used_records: int = 0
    raw_stats: Statistics | None = None
    products: dict[str, Any] = field(default_factory=dict)

    def quantity(self, var: str) -> str | None:
        """What a gas variable holds now: as declared, or a mixing ratio once
        converted point by point (plan 08, COR-7)."""
        return self.products.get("quantities", {}).get(var, self.settings.variables[var].quantity)

    def evolve(self, **changes: Any) -> PeriodState:
        return replace(self, **changes)
