# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parallel runs (plan 06, ENG-4): contiguous blocks of periods, each preceded by its
seed period, run in spawned worker processes with every thread pool pinned to one
thread (plan 16, P9). Results never depend on the worker count."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .passes import Fits

from .._threads import pin_threads

# glibc's allocator returns freed memory at the top of the heap to the system and maps
# large blocks one by one, so every period's arrays fault their pages in again (about
# 4 % of a worker's time). Workers keep their heap instead; read at process start, so
# set before spawning. A value the user has set is kept.
_WORKER_MALLOC = {"MALLOC_MMAP_THRESHOLD_": str(32 << 20), "MALLOC_TRIM_THRESHOLD_": str(256 << 20)}


def _spawn_context():
    for k, v in _WORKER_MALLOC.items():
        os.environ.setdefault(k, v)
    return multiprocessing.get_context("spawn")


@dataclass(frozen=True)
class Block:
    config_path: Path
    start: datetime
    end: datetime
    spans: list | None = None  # the stream's file spans, indexed once by the parent
    fits: Fits | None = None  # the passes' results, computed once by the parent
    system: str | None = None  # the EC system, when the station has several
    channel_fits: dict | None = None  # each secondary channel's fits (plan 15, S2)


@dataclass(frozen=True)
class PassBlock:
    config_path: Path
    name: str  # "planar_fit", "lag_optimization" or "spectral_assessment"
    keys: list[datetime]
    spans: list | None = None
    fits: Fits | None = None  # the earlier passes' results
    system: str | None = None
    channel: tuple[str, ...] | None = None


def _load(path: Path, system: str | None, channel: tuple[str, ...] | None = None):
    from dataclasses import replace

    from ..config.loader import load
    from .settings import for_system

    cfg = load(path)
    cfg = for_system(cfg, system) if system is not None else cfg
    return replace(cfg, channel=channel) if channel is not None else cfg


def _run_block(block: Block):
    from functools import partial

    from ..outputs.tables import TableWriter
    from .run import run

    cfg = _load(block.config_path, block.system)
    writer = TableWriter(Path(), tuple(cfg.processing.output.tables))
    sink = partial(writer.add, system=block.system or "")
    run(
        cfg,
        start=block.start,
        end=block.end,
        sink=sink,
        spans=block.spans,
        fits=block.fits,
        channel_fits=block.channel_fits,
    )
    return writer


def _pass_block(block: PassBlock) -> list:
    from .passes import lag_samples, planar_fit_winds, shared_samples, spectral_samples

    cfg = _load(block.config_path, block.system, block.channel)
    if block.name == "shared":
        return shared_samples(cfg, block.keys, block.spans)
    if block.name == "planar_fit":
        return planar_fit_winds(cfg, block.keys, block.spans)
    if block.name == "lag_optimization":
        return lag_samples(cfg, block.keys, block.spans)
    return spectral_samples(cfg, block.keys, block.spans, fits=block.fits)


@dataclass(frozen=True)
class IndexChunk:
    config_path: Path
    system: str | None
    paths: list[Path]


def _source(cfg, spans: list | None, files: list[Path]):
    from datetime import timedelta

    from ..io.clock import clock_for
    from ..io.stream import StreamSource
    from ..io.timing import interval_us
    from .settings import ec_stream

    stream = ec_stream(cfg)
    avg = timedelta(microseconds=interval_us(cfg.processing.processing.averaging))
    zone, clock = cfg.station.site.timezone, clock_for(cfg, stream.id)
    return StreamSource(stream, files, avg, spans, zone=zone, clock=clock)


def _index_chunk(chunk: IndexChunk) -> list:
    src = _source(_load(chunk.config_path, chunk.system), [], [])
    return [src.span_of(p) for p in chunk.paths]


def _index(config_path: Path, system: str | None, files: list[Path], pool, workers: int) -> list:
    """The file index built by the workers (each file is parsed to find its span),
    in the order the parent would build it."""
    from ..io.stream import ordered

    size = max(1, -(-len(files) // (workers * 4)))
    chunks = [
        IndexChunk(config_path, system, files[i : i + size]) for i in range(0, len(files), size)
    ]
    return ordered(s for part in _map(_index_chunk, chunks, pool) for s in part)


def _warm() -> None:
    """Imports a worker needs, done while the parent loads the configuration."""
    from . import run  # noqa: F401


def _pool(workers: int) -> ProcessPoolExecutor | None:
    """The run's worker processes, started at once so they import while the parent
    loads the configuration; shared by the file index, the passes and the run."""
    if workers <= 1:
        return None
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=_spawn_context())
    for _ in range(workers):
        pool.submit(_warm)
    return pool


def _map_blocks(blocks: list, pool: ProcessPoolExecutor | None, workers: int, cancel) -> Iterator:
    """`(index, writer)` of each run block as it finishes; no block starts after
    `cancel` is set (one block per worker may still be running then)."""
    if pool is None or len(blocks) <= 1:
        for i, b in enumerate(blocks):
            if cancel is not None and cancel.cancelled:
                return
            yield i, _run_block(b)
        return
    from concurrent.futures import FIRST_COMPLETED, wait

    pending: dict = {}
    nxt = 0
    while nxt < len(blocks) or pending:
        while (
            nxt < len(blocks)
            and len(pending) < workers
            and not (cancel is not None and cancel.cancelled)
        ):
            pending[pool.submit(_run_block, blocks[nxt])] = nxt
            nxt += 1
        if not pending:
            return
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for fut in done:
            yield pending.pop(fut), fut.result()


def _map(fn, items: list, pool: ProcessPoolExecutor | None) -> list:
    if pool is None or len(items) <= 1:
        return [fn(i) for i in items]
    return list(pool.map(fn, items))


def fits(
    config_path: Path,
    pool: ProcessPoolExecutor | None,
    block_size: int,
    spans: list | None,
    system: str | None = None,
    channel: tuple[str, ...] | None = None,
) -> Fits:
    """The passes before the run, their blocks spread across the workers."""
    from .passes import compute

    def blocks(name: str, earlier: Fits):
        return lambda keys: PassBlock(config_path, name, keys, spans, earlier, system, channel)

    def mapper(make, key_blocks: list) -> list:
        return _map(_pass_block, [make(k) for k in key_blocks], pool)

    cfg = _load(config_path, system, channel)
    return compute(cfg, spans, block=block_size, blocks=blocks, mapper=mapper)


def run_parallel(
    config_path: Path,
    keys: list[datetime] | None,
    workers: int,
    block_size: int,
    spans: list | None = None,
    system: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    on_event=None,
    cancel=None,
    spill_dir: Path | None = None,
    resume: bool = False,
    reuse: Path | None = None,
):
    """Process `keys` (every period in [start, end] when None) in blocks across
    `workers` processes, after the passes; returns one TableWriter with every block's
    rows (and the fits). `spans` (the file index) is built once if not given. A
    station with several EC systems runs each in turn over the same window."""
    pool = _pool(workers)
    try:
        return _run_parallel(
            config_path,
            keys,
            workers,
            block_size,
            spans,
            system,
            start,
            end,
            on_event,
            cancel,
            spill_dir,
            resume,
            pool,
            reuse,
        )
    finally:
        if pool is not None:
            pool.shutdown()


def _run_parallel(
    config_path: Path,
    keys: list[datetime] | None,
    workers: int,
    block_size: int,
    spans: list | None,
    system: str | None,
    start: datetime | None,
    end: datetime | None,
    on_event,
    cancel,
    spill_dir: Path | None,
    resume: bool,
    pool: ProcessPoolExecutor | None,
    reuse: Path | None = None,
):

    from ..io.stream import discover
    from ..outputs.tables import TableWriter
    from .settings import ec_stream, systems

    cfg = _load(config_path, system)
    out_cfg = cfg.processing.output
    merged = TableWriter(Path(), tuple(out_cfg.tables))
    merged.formats = tuple(out_cfg.formats)
    merged.missing = out_cfg.missing
    merged.spill_dir = spill_dir
    if system is None and len(names := systems(cfg)) > 1:
        if keys:
            start, end = start or keys[0], end or keys[-1]
        for name in names:
            if cancel is not None and cancel.cancelled:
                break
            part = _run_parallel(
                config_path,
                None,
                workers,
                block_size,
                None,
                name,
                start,
                end,
                on_event,
                cancel,
                spill_dir / name if spill_dir is not None else None,
                resume,
                pool,
                reuse / name if reuse is not None else None,
            )
            merged.extend(part)
            merged.system_fits[name] = part.fits
        return merged
    if spans is None and pool is not None:
        spans = _index(config_path, system, discover(ec_stream(cfg), cfg.resolve), pool, workers)
    src = _source(cfg, spans, discover(ec_stream(cfg), cfg.resolve) if spans is None else [])
    spans = src.spans
    if keys is None:
        keys = [
            k
            for k in src.period_keys()
            if (start is None or k >= start) and (end is None or k <= end)
        ]
    pin_threads()
    from .. import events as ev

    label = system or ""
    needed = _fits_needed(cfg)
    for kind in needed:
        ev.emit(on_event, ev.FitStarted(label, kind))
    found = fits(config_path, pool, block_size, spans, system)
    for kind, data in (
        ("planar_fit", found.planar_fit),
        ("timelag_optimization", found.lag_optimization),
        ("spectral_assessment", found.spectral_assessment),
    ):
        if data is not None:
            ev.emit(on_event, ev.FitFinished(label, kind))
    from .run import channels

    channel_fits = {
        ch.positions: fits(config_path, pool, block_size, spans, system, ch.positions)
        for ch in channels(cfg)
    }
    blocks = [
        Block(
            config_path,
            keys[i],
            keys[min(i + block_size, len(keys)) - 1],
            spans,
            found,
            system,
            channel_fits,
        )
        for i in range(0, len(keys), block_size)
    ]
    merged.fits = found
    ev.emit(on_event, ev.PlanReady(label, len(keys), len(blocks), tuple(needed)))
    manifest = _Manifest(spill_dir, cfg, keys, block_size) if spill_dir is not None else None
    done: set[tuple[str, str]] = set()
    if manifest is not None:
        done = manifest.open(merged, resume)
    todo = [i for i, b in enumerate(blocks) if (b.start.isoformat(), b.end.isoformat()) not in done]
    from .reuse import BlockCache

    cache = (
        BlockCache(
            reuse,
            cfg,
            src,
            global_ec=bool(needed)
            or cfg.processing.processing.drift.method == "signal_strength"
            or any(entry.profiles for entry in cfg.station.log),
        )
        if reuse is not None
        else None
    )
    cache_keys = (
        {i: cache.key(keys[i * block_size : (i + 1) * block_size]) for i in todo}
        if cache is not None
        else {}
    )

    def parts():
        pending = []
        for i in todo:
            if cancel is not None and cancel.cancelled:
                return
            part = cache.load(cache_keys[i]) if cache is not None else None
            if part is None:
                pending.append(i)
            else:
                ev.emit(
                    on_event,
                    ev.BlockReused(label, len(part.periods), blocks[i].start, blocks[i].end),
                )
                yield i, part
        for j, part in _map_blocks([blocks[i] for i in pending], pool, workers, cancel):
            i = pending[j]
            if cache is not None:
                cache.store(cache_keys[i], part)
            yield i, part

    for i, part in parts():
        merged.extend(part)
        merged.spill()  # with a spill folder, the block's rows leave memory
        b = blocks[i]
        if manifest is not None:
            manifest.record(merged, (b.start.isoformat(), b.end.isoformat()))
        for p in part.periods:
            ev.emit(
                on_event,
                ev.PeriodFinished(p["period_start"], p["system"], p["status"], p["reason"]),
            )
        ev.emit(on_event, ev.BlockFinished(label, i, len(blocks), b.start, b.end))
    return merged


_STATE = (
    "_parts",
    "_ids_all",
    "_windows",
    "_spilled_status",
    "gas_ids",
    "species",
    "roles",
    "water_channels",
    "heat_channels",
    "deployments",
)


class _Manifest:
    """The blocks a run has finished and the writer's state after each (plan 06,
    ENG-8), in its spill folder, so an interrupted run can resume. A resume is
    refused (the run starts over) when the processing or station file, the periods
    or the block size changed."""

    def __init__(self, folder: Path, cfg, keys: list, block_size: int) -> None:
        import hashlib

        self.folder = folder
        h = hashlib.sha256()
        for p in (cfg.processing_path, cfg.station_path):
            h.update(Path(p).read_bytes())
        h.update(repr((keys[:1], keys[-1:], len(keys), block_size, cfg.system)).encode())
        self.fingerprint = h.hexdigest()

    def open(self, writer, resume: bool) -> set[tuple[str, str]]:
        import json
        import pickle
        import shutil

        path = self.folder / "manifest.json"
        if resume and path.exists():
            doc = json.loads(path.read_text())
            if doc.get("fingerprint") == self.fingerprint:
                state = pickle.loads((self.folder / "writer.pkl").read_bytes())
                for k in _STATE:
                    setattr(writer, k, state[k])
                return {tuple(x) for x in doc["done"]}
        shutil.rmtree(self.folder, ignore_errors=True)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._done: list[tuple[str, str]] = []
        return set()

    def record(self, writer, block: tuple[str, str]) -> None:
        import json
        import pickle

        path = self.folder / "manifest.json"
        done = json.loads(path.read_text())["done"] if path.exists() else []
        done.append(list(block))
        tmp = self.folder / "writer.pkl.tmp"
        tmp.write_bytes(pickle.dumps({k: getattr(writer, k) for k in _STATE}))
        tmp.replace(self.folder / "writer.pkl")
        tmp = self.folder / "manifest.json.tmp"
        tmp.write_text(json.dumps({"fingerprint": self.fingerprint, "done": done}))
        tmp.replace(path)


def _fits_needed(cfg) -> list[str]:
    pp = cfg.processing.processing
    out = []
    if pp.rotation.method in ("planar_fit", "planar_fit_no_bias"):
        out.append("planar_fit")
    if pp.timelag.method == "optimization":
        out.append("timelag_optimization")
    if cfg.processing.spectral.high_frequency in ("horst_97", "ibrom_07", "fratini_12"):
        out.append("spectral_assessment")
    return out
