# SPDX-License-Identifier: AGPL-3.0-or-later
"""LI-7700 spectroscopic multipliers A, B, C (McDermitt et al. 2011), by bilinear
interpolation in the instrument's tables of equivalent pressure and temperature.

The tables (`instruments/data/li7700_*.npy`) were taken from the reference
implementation; their published source is to be confirmed (master plan, OD2).
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np

_DATA = Path(__file__).resolve().parent.parent / "instruments" / "data"
_DIMS = {"key": (66, 106), "keyt": (66, 105), "keyp": (65, 101)}


@functools.cache
def _table(name: str) -> np.ndarray:
    return np.load(_DATA / f"li7700_{name}.npy")


def _lookup(t: np.ndarray, nx: int, ny: int, x: float, y: float) -> float:
    xa = t[2 : nx + 1, 1]
    k = int(np.searchsorted(xa, x, side="left"))
    if k == 0 or k >= len(xa):
        return math.nan
    i = k + 1
    ya = t[1, 1 : ny + 1]
    kj = int(np.searchsorted(ya, y, side="left"))
    if kj == 0 or kj >= len(ya):
        return math.nan
    j = kj
    x0, x1, y0, y1 = t[i, 1], t[i + 1, 1], t[1, j], t[1, j + 1]
    top = (t[i, j + 1] - t[i, j]) / (y1 - y0) * (y - y0) + t[i, j]
    bot = (t[i + 1, j + 1] - t[i + 1, j]) / (y1 - y0) * (y - y0) + t[i + 1, j]
    return (bot - top) / (x1 - x0) * (x - x0) + top


def multipliers(pressure: float, temperature: float, chi_h2o: float) -> tuple[float, float, float]:
    """(A, B, C) for air pressure (Pa), temperature (K) and H2O mole fraction (mmol mol-1);
    (1, 1, 1) when an input or the table lookup is missing."""
    if math.isnan(chi_h2o) or math.isnan(temperature) or math.isnan(pressure):
        return 1.0, 1.0, 1.0
    peq = pressure * (1.0 + 0.455 * chi_h2o * 1e-3) * 1e-3
    tc = temperature - 273.15
    key = _lookup(_table("key"), *_DIMS["key"], peq, tc)
    coll_t = _lookup(_table("keyt"), *_DIMS["keyt"], peq, tc)
    coll_p = _lookup(_table("keyp"), *_DIMS["keyp"], peq, tc)
    if math.isnan(key):
        return 1.0, 1.0, 1.0
    return key, 1.0 + (1.0 - 1.46 * chi_h2o * 1e-3) * coll_p, 1.0 + (1.0 - chi_h2o * 1e-3) * coll_t
