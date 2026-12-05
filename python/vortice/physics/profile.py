# SPDX-License-Identifier: AGPL-3.0-or-later
"""Profile storage (plan 11, QC-5b): the vertical integral, from the ground to the EC
measurement height, of the change in period-mean concentration at each inlet.

The change is integrated with the trapezoidal rule over the inlet heights; below the
lowest inlet its change holds down to the ground, above the highest one its change
holds up to the measurement height, and an inlet above the measurement height only
serves to interpolate the change at that height.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def integral(heights: Sequence[float], changes: Sequence[float], top: float) -> float:
    """∫₀^top Δc(z) dz for Δc known at `heights` (any order); NaN if any is."""
    if not heights or any(math.isnan(c) for c in changes) or not top > 0.0:
        return math.nan
    pts = sorted(zip(heights, changes, strict=True))
    zs = [0.0] + [z for z, _ in pts]
    cs = [pts[0][1]] + [c for _, c in pts]
    total = 0.0
    for i in range(len(zs) - 1):
        z0, z1, c0, c1 = zs[i], zs[i + 1], cs[i], cs[i + 1]
        if z0 >= top:
            break
        if z1 > top:
            c1 = c0 + (c1 - c0) * (top - z0) / (z1 - z0)
            z1 = top
        total += 0.5 * (c0 + c1) * (z1 - z0)
    if zs[-1] < top:
        total += cs[-1] * (top - zs[-1])
    return total
