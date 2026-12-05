# SPDX-License-Identifier: AGPL-3.0-or-later
"""The period frame (plan 02): one contiguous float64 block, one row per variable."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt

type F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Frame:
    """Samples of one period: `data[i]` holds variable `ids[i]`, C order."""

    ids: tuple[str, ...]
    data: F64
    padding: npt.NDArray[np.bool_]
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.data.shape[0] != len(self.ids) or not self.data.flags.c_contiguous:
            raise ValueError("frame data must be C-contiguous (n_vars, n_samples)")

    def row(self, var: str) -> int:
        return self.ids.index(var)

    def col(self, var: str) -> F64:
        return self.data[self.ids.index(var)]

    def has(self, var: str) -> bool:
        return var in self.ids

    @property
    def n(self) -> int:
        return self.data.shape[1]

    def with_data(self, data: F64) -> Frame:
        return Frame(self.ids, np.ascontiguousarray(data), self.padding, self.start, self.end)

    def select(self, ids: tuple[str, ...]) -> Frame:
        rows = [self.ids.index(i) for i in ids]
        return Frame(ids, np.ascontiguousarray(self.data[rows]), self.padding, self.start, self.end)
