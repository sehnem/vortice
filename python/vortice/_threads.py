# SPDX-License-Identifier: AGPL-3.0-or-later
"""One thread per pool (plan 16, P9), set before NumPy or Polars are first imported.

vortice runs in parallel across worker processes, one core each. A BLAS or Polars
pool inside a worker oversubscribes the cores: idle OpenBLAS threads busy-wait after
each call and slow the kernels on their cores by about a third. A threaded BLAS
reduction also sums in an order that depends on the thread count (rule 6). A value
the user has set is kept.
"""

import os

THREAD_VARS = (
    "POLARS_MAX_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
)


def pin_threads() -> None:
    """One thread per pool; effective only before NumPy or Polars are first imported."""
    for v in THREAD_VARS:
        os.environ.setdefault(v, "1")


pin_threads()
