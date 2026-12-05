# SPDX-License-Identifier: AGPL-3.0-or-later
"""Day or night from measured radiation, else from potential radiation (plan 11, QC-8).

Potential radiation uses Spencer's (1971) series for the solar declination and the
eccentricity factor, on a table of 366 days x 48 half-hours without longitude or the
equation of time, at the period end as recorded.
"""

from __future__ import annotations

import calendar
import math
from datetime import datetime
from functools import cache

_SOLAR_CONSTANT = 1376.0  # W m-2
_RG_THRESHOLD = 12.0  # W m-2
_PPFD_THRESHOLD = 100.0  # µmol m-2 s-1
_POT_RAD_THRESHOLD = 10.0  # W m-2
_SIZE = 366 * 48


@cache
def _table(latitude: float) -> tuple[float, ...]:
    lat = math.radians(latitude)
    out = [0.0] * _SIZE
    for i in range(1, _SIZE + 1):
        doy = (i // 48) + 1
        theta = 2.0 * math.pi * (doy - 1) / 365.0
        delta = (
            0.006918
            - 0.399912 * math.cos(theta)
            + 0.070257 * math.sin(theta)
            - 0.006758 * math.cos(2 * theta)
            + 0.000907 * math.sin(2 * theta)
            - 0.002697 * math.cos(3 * theta)
            + 0.00148 * math.sin(3 * theta)
        )
        las = abs(12.0 - (float(i % 48) / 2.0 + 0.25))
        omega = math.radians(-15.0 * las)
        cos_z = math.sin(delta) * math.sin(lat) + math.cos(delta) * math.cos(lat) * math.cos(omega)
        z = math.acos(max(-1.0, min(1.0, cos_z)))
        rpot = _SOLAR_CONSTANT * (
            1.00011
            + 0.034221 * math.cos(theta)
            + 0.00128 * math.sin(theta)
            + 0.000719 * math.cos(2 * theta)
            + 0.000077 * math.sin(2 * theta)
        )
        out[i - 1] = max(0.0, rpot * math.cos(z))
    return tuple(out)


def _half_hour_index(t: datetime) -> int:
    before = sum(calendar.monthrange(t.year, m)[1] for m in range(1, t.month))
    i = before * 48 + (t.day - 1) * 48 + t.hour * 2
    if 16 <= t.minute <= 45:
        i += 1
    elif t.minute >= 46:
        i += 2
    return i if i != 0 else 1


def is_daytime(
    period_end: datetime, latitude: float, rg: float = math.nan, ppfd: float = math.nan
) -> bool:
    """Measured global radiation or PPFD decide when either exists; otherwise the
    potential radiation of the half hour before the period end."""
    if not math.isnan(rg) and rg > _RG_THRESHOLD:
        return True
    if not math.isnan(ppfd) and ppfd > _PPFD_THRESHOLD:
        return True
    if not (math.isnan(rg) and math.isnan(ppfd)):
        return False
    table = _table(latitude)
    i = max(_half_hour_index(period_end) - 1, 2)
    return (table[i - 1] + table[i - 2]) / 2.0 > _POT_RAD_THRESHOLD
