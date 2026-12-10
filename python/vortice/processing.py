# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validated processing-file edits for configuration tools, preserving comments."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .config._edit import edited
from .config.loader import load as load_config
from .config.processing import Processing


@dataclass(frozen=True)
class ProcessingFile:
    """A processing definition and its original text, ready for validated edits."""

    processing: Processing
    text: str
    path: Path

    def update(self, processing: Processing) -> ProcessingFile:
        """Return a validated replacement, retaining unchanged TOML and comments.

        References to station variables are checked when the written file is
        loaded together with its station, using :func:`vortice.load`.
        """
        value = Processing.model_validate(processing.model_dump())
        text = edited(self.text, self.processing.model_dump(), value.model_dump())
        return replace(self, processing=value, text=text)

    def write(self, path: str | Path | None = None) -> Path:
        """Write to the given path, or the original file; path meanings are retained."""
        target = Path(path) if path is not None else self.path
        target.write_text(self.text, encoding="utf-8")
        return target


def load(path: str | Path) -> ProcessingFile:
    """Load a processing file, validating it together with its referenced station."""
    p = Path(path)
    cfg = load_config(p)
    if cfg.processing_path == cfg.station_path:
        raise ValueError("Expected a processing file, not a station file")
    return ProcessingFile(cfg.processing, p.read_text(encoding="utf-8"), p)


__all__ = ["ProcessingFile", "load"]
