# SPDX-License-Identifier: AGPL-3.0-or-later
"""The fit envelope (plan 03, CFG-9): planar fit, time-lag optimization and spectral
assessment files share one format, a `[fit]` header with what produced the fit and a
kind-specific `[payload]`:

    [fit]
    kind = "planar_fit"
    format_version = 1
    vortice_version = "…"
    system = "ec"
    processing_sha256 = "…"   # of `[fit.settings]`, the settings that shaped it
    station_sha256 = "…"
    window = { start = …, end = … }
    periods_used = 812
    created = …
    [fit.settings]
    …

A fit is used only when its kind and system match the run and the settings that
shaped it equal the run's; otherwise the run stops and names each setting that
differs.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

import tomli_w

from ..config.loader import Config

FORMAT_VERSION = 1
KINDS = ("planar_fit", "timelag_optimization", "spectral_assessment")


class FitMismatch(ValueError):
    """A fit file that doesn't belong to the run."""


def settings(config: Config, kind: str) -> dict[str, Any]:
    """The processing settings a fit of `kind` depends on (its file path excluded)."""
    proc = config.processing
    pp = proc.processing
    if kind == "planar_fit":
        part: dict[str, Any] = {
            "averaging": pp.averaging,
            "rotation": pp.rotation.model_dump(mode="json"),
        }
        part["rotation"]["planar_fit"].pop("file", None)
    elif kind == "timelag_optimization":
        part = {"averaging": pp.averaging, "timelag": pp.timelag.model_dump(mode="json")}
        part["timelag"]["optimization"].pop("file", None)
    elif kind == "spectral_assessment":
        part = {
            "averaging": pp.averaging,
            "high_frequency": proc.spectral.high_frequency,
            "in_situ": proc.spectral.in_situ.model_dump(mode="json"),
        }
        part["in_situ"].pop("file", None)
    else:
        raise ValueError(f"unknown fit kind {kind!r}")
    return _clean(part)


def _clean(x: Any) -> Any:
    """Without the unset (None) values, which TOML can't hold."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _sha(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def _system(config: Config) -> str:
    from .settings import systems

    names = systems(config)
    return config.system or (names[0] if names else "")


def write(
    path: Path,
    kind: str,
    payload: dict,
    config: Config,
    window: tuple[datetime, datetime] | None = None,
    periods_used: int | None = None,
) -> None:
    from .. import __version__

    shaping = settings(config, kind)
    header: dict[str, Any] = {
        "kind": kind,
        "format_version": FORMAT_VERSION,
        "vortice_version": __version__,
        "system": _system(config),
        "processing_sha256": _sha(shaping),
        "station_sha256": hashlib.sha256(config.station_path.read_bytes()).hexdigest(),
        "created": datetime.now().replace(microsecond=0),
        "settings": shaping,
    }
    if window is not None:
        header["window"] = {"start": window[0], "end": window[1]}
    if periods_used is not None:
        header["periods_used"] = periods_used
    path.write_text(tomli_w.dumps({"fit": header, "payload": payload}), encoding="utf-8")


def _diff(a: Any, b: Any, prefix: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(a.keys() | b.keys()):
            out += _diff(a.get(k), b.get(k), f"{prefix}.{k}" if prefix else k)
        return out
    return [] if a == b else [f"{prefix}: fit {a!r}, run {b!r}"]


def read(path: Path, kind: str, config: Config) -> dict:
    """The payload of a fit file, after checking it belongs to the run."""
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    head = doc.get("fit")
    if head is None or "payload" not in doc:
        raise FitMismatch(f"{path}: not a fit file (no [fit] header)")
    problems = []
    if head.get("kind") != kind:
        problems.append(f"kind: fit {head.get('kind')!r}, run needs {kind!r}")
    if head.get("format_version") != FORMAT_VERSION:
        problems.append(f"format_version: {head.get('format_version')!r}")
    if head.get("system") != _system(config):
        problems.append(f"system: fit {head.get('system')!r}, run {_system(config)!r}")
    problems += _diff(head.get("settings", {}), json.loads(json.dumps(settings(config, kind))))
    if problems:
        raise FitMismatch(f"{path} doesn't match the run:\n  " + "\n  ".join(problems))
    return doc["payload"]
