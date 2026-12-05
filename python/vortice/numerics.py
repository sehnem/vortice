# SPDX-License-Identifier: AGPL-3.0-or-later
"""The run's numerics mode (plan 06; master plan D1-D9): `sequential`, the reference's
arithmetic, or `compensated`. Set once per run from `[processing] numerics`; the
statistics kernels read it."""

from __future__ import annotations

from contextvars import ContextVar

_COMPENSATED: ContextVar[bool] = ContextVar("vortice_compensated", default=False)


def set_mode(numerics: str) -> None:
    _COMPENSATED.set(numerics == "compensated")


def compensated() -> bool:
    return _COMPENSATED.get()
