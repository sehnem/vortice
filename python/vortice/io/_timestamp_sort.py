# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact timestamp-step counts with bounded arrays and disk-backed sorted runs."""

from __future__ import annotations

import struct
import tempfile
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

import numpy as np
import numpy.typing as npt

Ints = npt.NDArray[np.int64]


class _Run:
    def __init__(self, file: BinaryIO, count: int) -> None:
        self.file, self.count, self.position = file, count, 0

    def at(self, index: int) -> int:
        self.file.seek(index * 8)
        return struct.unpack("=q", self.file.read(8))[0]

    def bound(self, value: int, *, right: bool) -> int:
        lo, hi = self.position, self.count
        while lo < hi:
            mid = (lo + hi) // 2
            v = self.at(mid)
            if v < value or (right and v == value):
                lo = mid + 1
            else:
                hi = mid
        return lo


def _merge(paths: list[Path], budget: int) -> Iterator[Ints]:
    with ExitStack() as stack:
        runs = [
            _Run(stack.enter_context(p.open("rb", buffering=0)), p.stat().st_size // 8)
            for p in paths
        ]
        quota = max(1, budget // len(runs))
        while active := [r for r in runs if r.position < r.count]:
            cutoff = min(r.at(min(r.position + quota - 1, r.count - 1)) for r in active)
            segments: list[Ints] = []
            equal = 0
            for run in active:
                left = run.bound(cutoff, right=False)
                right = run.bound(cutoff, right=True)
                if left > run.position:
                    run.file.seek(run.position * 8)
                    segments.append(
                        np.fromfile(run.file, dtype=np.int64, count=left - run.position)
                    )
                equal += right - left
                run.position = right
            if segments:
                merged = np.concatenate(segments) if len(segments) > 1 else segments[0]
                if len(segments) > 1:
                    merged.sort()
                yield merged
            # Repeated timestamps can be arbitrarily numerous. Emit bounded
            # blocks rather than allocating one array for all equal records.
            while equal:
                count = min(equal, budget)
                yield np.full(count, cutoff, dtype=np.int64)
                equal -= count


def sorted_steps(
    chunks: Iterator[Ints], *, run_rows: int = 2_000_000, merge_rows: int = 1_000_000
) -> tuple[int | None, int | None, Counter[int]]:
    """Sort an integer timestamp multiset on disk; retain duplicates and every step."""
    with tempfile.TemporaryDirectory(prefix="vortice-timestamps-") as temporary:
        root = Path(temporary)
        paths: list[Path] = []
        pending: list[Ints] = []
        size = 0

        def flush() -> None:
            nonlocal size
            if not pending:
                return
            values = np.concatenate(pending)
            values.sort()
            target = root / f"run-{len(paths):06}.bin"
            values.tofile(target)
            paths.append(target)
            pending.clear()
            size = 0

        for chunk in chunks:
            if not chunk.size:
                continue
            # Own the timestamp bytes, rather than retaining the entire Arrow
            # input batch through a zero-copy view of its timestamp column.
            pending.append(chunk.copy())
            size += chunk.size
            if size >= run_rows:
                flush()
        flush()
        if not paths:
            return None, None, Counter()
        level = 0
        while len(paths) > 32:
            reduced = []
            for i in range(0, len(paths), 32):
                target = root / f"merge-{level}-{i:06}.bin"
                with target.open("wb") as f:
                    for values in _merge(paths[i : i + 32], merge_rows):
                        values.tofile(f)
                reduced.append(target)
            paths, level = reduced, level + 1
        counts: Counter[int] = Counter()
        first = previous = None
        for values in _merge(paths, merge_rows):
            if first is None:
                first = int(values[0])
            if previous is not None:
                counts[int(values[0]) - previous] += 1
            steps, frequency = np.unique(np.diff(values), return_counts=True)
            counts.update({int(v): int(n) for v, n in zip(steps, frequency, strict=True)})
            previous = int(values[-1])
        return first, previous, counts
