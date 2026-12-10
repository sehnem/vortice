# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run events and cancellation (plan 14, API-1, API-2).

Events are typed records for a caller to render; none carries text meant for
parsing. A `CancelToken` is checked between blocks: a cancelled run stops within one
block and its output holds the blocks that finished.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class PlanReady:
    system: str
    periods: int
    blocks: int
    fits: tuple[str, ...]


@dataclass(frozen=True)
class FitStarted:
    system: str
    kind: str


@dataclass(frozen=True)
class FitFinished:
    system: str
    kind: str
    periods_used: int | None = None


@dataclass(frozen=True)
class PeriodFinished:
    period: datetime
    system: str
    status: str  # ok, skipped, error
    reason: str | None = None


@dataclass(frozen=True)
class BlockFinished:
    system: str
    index: int
    total: int
    start: datetime
    end: datetime


@dataclass(frozen=True)
class BlockReused:
    system: str
    periods: int
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Warning:
    code: str
    message: str
    where: str | None = None


@dataclass(frozen=True)
class RunSummary:
    periods: int = 0
    ok: int = 0
    skipped: int = 0
    errors: int = 0
    cancelled: bool = False
    seconds: float = 0.0


@dataclass(frozen=True)
class RunFinished:
    summary: RunSummary


type Event = (
    PlanReady
    | FitStarted
    | FitFinished
    | PeriodFinished
    | BlockFinished
    | BlockReused
    | Warning
    | RunFinished
)


@dataclass
class CancelToken:
    """Thread-safe; checked between blocks."""

    _event: threading.Event = field(default_factory=threading.Event)

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


def emit(handler: Any, event: Event) -> None:
    if handler is not None:
        handler(event)
