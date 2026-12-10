# SPDX-License-Identifier: AGPL-3.0-or-later
"""vortice: raw high-frequency eddy-covariance data to fluxes.

The public API (plan 14) is what this module exports; anything else may change
without notice.
"""

__version__ = "0.1.0"

from . import (
    _threads,  # noqa: F401  (first: pins thread pools before NumPy and Polars load)
    processing,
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
    BlockReused,
    CancelToken,
    FitFinished,
    FitStarted,
    PeriodFinished,
    PlanReady,
    RunFinished,
    RunSummary,
    Warning,
)
from .io.convert import Conversion, convert_file
from .io.facts import Fact, Inspection, file_tables, inspect, read_facts, read_file
from .io.preview import StreamPreview, preview_stream

__all__ = [
    "BlockFinished",
    "BlockReused",
    "CancelToken",
    "CheckReport",
    "ConfigError",
    "Conversion",
    "DeploymentPlan",
    "Explanation",
    "Fact",
    "FitFinished",
    "FitStarted",
    "Inspection",
    "PeriodError",
    "PeriodFinished",
    "Periods",
    "PlanReady",
    "RunFinished",
    "RunResult",
    "RunSummary",
    "StreamPreview",
    "Warning",
    "__version__",
    "check",
    "convert_file",
    "explain",
    "file_tables",
    "fit",
    "footprint_climatology",
    "inspect",
    "load",
    "plan",
    "preview_stream",
    "processing",
    "read_facts",
    "read_file",
    "run",
    "schema",
    "station",
    "timeline",
]
