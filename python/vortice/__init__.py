# SPDX-License-Identifier: AGPL-3.0-or-later
"""vortice: raw high-frequency eddy-covariance data to fluxes.

The public API (plan 14) is what this module exports; anything else may change
without notice.
"""

__version__ = "0.1.0"

from . import (
    _threads,  # noqa: F401  (first: pins thread pools before NumPy and Polars load)
    station,
)
from .api import (
    CheckReport,
    DeploymentPlan,
    Explanation,
    PeriodError,
    Periods,
    RunResult,
    check,
    explain,
    fit,
    footprint_climatology,
    load,
    plan,
    run,
    schema,
    timeline,
)
from .config.loader import ConfigError
from .events import (
    BlockFinished,
    CancelToken,
    FitFinished,
    FitStarted,
    PeriodFinished,
    PlanReady,
    RunFinished,
    RunSummary,
    Warning,
)

__all__ = [
    "BlockFinished",
    "CancelToken",
    "CheckReport",
    "ConfigError",
    "DeploymentPlan",
    "Explanation",
    "FitFinished",
    "FitStarted",
    "PeriodError",
    "PeriodFinished",
    "Periods",
    "PlanReady",
    "RunFinished",
    "RunResult",
    "RunSummary",
    "Warning",
    "__version__",
    "check",
    "explain",
    "fit",
    "footprint_climatology",
    "load",
    "plan",
    "run",
    "schema",
    "station",
    "timeline",
]
