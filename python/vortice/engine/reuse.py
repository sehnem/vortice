# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pre-finalization block reuse, with conservative scientific dependencies (ENG-8)."""

from __future__ import annotations

import hashlib
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .. import __version__
from ..config.loader import Config
from ..io.stream import StreamSource, discover
from ..outputs.tables import TableWriter
from ..station.state import replay


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _stamp(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def _files(value: Any, resolve) -> list[tuple[str, int, int]]:
    """File-valued schema references, including provided fits and profile inputs."""
    if isinstance(value, dict):
        out = []
        for key, item in value.items():
            if key == "file" and isinstance(item, str):
                out.append(_stamp(resolve(item)))
            else:
                out.extend(_files(item, resolve))
        return out
    if isinstance(value, list):
        return [p for item in value for p in _files(item, resolve)]
    return []


class BlockCache:
    def __init__(self, folder: Path, cfg: Config, source: StreamSource, *, global_ec: bool):
        self.folder, self.source = folder, source
        station = cfg.station.model_dump(mode="json")
        for stream in station["streams"]:
            stream["files"], stream["paths"], stream["pattern"] = [], [], None
        processing = cfg.processing.model_dump(mode="json")
        processing["station"] = ""
        processing["output"]["path"] = ""
        extra = [
            _stamp(path)
            for stream in cfg.station.streams
            if stream.id != source.stream.id
            for path in discover(stream, cfg.resolve)
        ]
        extra += _files(station, cfg.resolve)
        extra += _files(processing, lambda p: cfg.resolve(p, from_station=False))
        if global_ec:
            extra += [_stamp(span.path) for span in source.spans]
        self.fingerprint = _digest((2, __version__, cfg.system, station, processing, extra))
        self.digests = [state.digest for state in replay(cfg.station).states]
        self.keys = source.period_keys()
        self.stamps = {s.path: _stamp(s.path) for s in source.spans}

    def key(self, keys: list[datetime]) -> str:
        first, last = keys[0], keys[-1]
        seed = next((k for k in reversed(self.keys) if k < first), None)
        # Inclusive overlap is intentionally conservative at file boundaries.
        spans = [
            (self.stamps[s.path], s.first, s.last)
            for s in self.source._overlapping(seed or first, last + self.source.period)
        ]
        return _digest((self.fingerprint, keys, seed, spans))

    def load(self, key: str) -> TableWriter | None:
        try:
            writer, digests = pickle.loads((self.folder / f"{key}.pkl").read_bytes())
            if isinstance(writer, TableWriter) and all(
                p["status"] != "error" for p in writer.periods
            ):
                # Inventory-only changes leave computed values valid, but the owner
                # state digest includes that inventory. Refresh provenance to the
                # current snapshot without touching any scientific result.
                updated = dict(zip(digests, self.digests, strict=True))
                for row in [*writer.periods, *writer.deployments.values()]:
                    if row.get("station_state") is not None:
                        row["station_state"] = updated[row["station_state"]]
                return writer
        except (OSError, ValueError, EOFError, pickle.UnpicklingError, AttributeError, KeyError):
            pass
        return None

    def store(self, key: str, writer: TableWriter) -> None:
        if any(p["status"] == "error" for p in writer.periods):
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / f"{key}.{uuid4().hex}.tmp"
        tmp.write_bytes(pickle.dumps((writer, self.digests)))
        tmp.replace(self.folder / f"{key}.pkl")
