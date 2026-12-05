# SPDX-License-Identifier: AGPL-3.0-or-later
"""Durations and sampling rates written as text ("10 Hz", "30 min")."""

from __future__ import annotations

import re
from datetime import datetime, timedelta

_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*(hz|us|ms|s|sec|min|h)\s*$", re.IGNORECASE)
_US = {
    "us": 1,
    "ms": 1_000,
    "s": 1_000_000,
    "sec": 1_000_000,
    "min": 60_000_000,
    "h": 3_600_000_000,
}


def interval_us(text: str) -> int:
    """Microseconds between samples (for a rate) or in a duration."""
    m = _RE.match(text)
    if not m:
        raise ValueError(f"not a duration or rate: {text!r}")
    value, unit = float(m.group(1)), m.group(2).lower()
    if unit == "hz":
        return round(1e6 / value)
    return round(value * _US[unit])


def frequency_hz(text: str) -> float:
    return 1e6 / interval_us(text)


_EPOCH = datetime(1970, 1, 1)


def floor_to(t: datetime, period_us: int) -> datetime:
    """`t` truncated to a multiple of the period since the Unix epoch."""
    us = (t - _EPOCH) // timedelta(microseconds=1)
    return _EPOCH + timedelta(microseconds=us - us % period_us)
