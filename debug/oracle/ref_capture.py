# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the prototype on a config and capture every stage of every period into a
checkpoint store (see ``checkpoint.py``).

Runs under **the prototype's** interpreter, because it imports the prototype:

    ../../vortice-prototype/.venv/bin/python -m oracle.ref_capture CONFIG.toml -o STORE [options]

(from ``debug/``; ``make -C debug capture`` does this for a scenario).

The prototype is driven through its own public pieces (config loader, period source, fits,
``process_one_period``, the output builder), the same sequence ``vortice run`` uses.
Intermediate state that the prototype keeps local to ``process_period`` is read by wrapping a
handful of its module-level stage functions for the duration of the capture; the prototype's
source is never modified.

Only the prototype's default physics is captured: a config that turns on its
bug-reproduction settings is refused, since vortice implements only the corrected
physics.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from .checkpoint import PeriodRecord, StoreWriter, merge_parts, write_manifest
from .names import REF_FLUX_VARIABLES, REF_VARIABLES

# ---------------------------------------------------------------------------
# Flattening the prototype result objects into (quantity, value) pairs
# ---------------------------------------------------------------------------


def _var_name(key: object) -> str:
    return REF_VARIABLES[int(key)]  # type: ignore[arg-type]


def flatten(obj: object, prefix: str = "") -> Iterator[tuple[str, float]]:
    """Walk a prototype result object and yield ``(quantity, value)`` pairs.

    The prototype's per-variable containers (``VarMap``, ``CovMatrix``, 14- and 8-long arrays)
    are keyed by the shared variable names; everything else by field name or index.
    Strings are skipped.
    """
    p = f"{prefix}." if prefix else ""
    if obj is None:
        if prefix:
            yield prefix, math.nan
        return
    if isinstance(obj, bool | np.bool_):
        yield prefix, float(obj)
        return
    if isinstance(obj, int | float | np.integer | np.floating):
        yield prefix, float(obj)
        return
    if isinstance(obj, str):
        return
    if type(obj).__name__ == "CovMatrix":
        m = obj.to_numpy()  # type: ignore[attr-defined]
        n = m.shape[0]
        for i in range(n):
            for j in range(i, n):
                yield f"{p}{REF_VARIABLES[i]}.{REF_VARIABLES[j]}", float(m[i, j])
        return
    if type(obj).__name__ == "VarMap":
        for k, v in obj.items():  # type: ignore[attr-defined]
            yield from flatten(v, f"{p}{_var_name(k)}")
        return
    if isinstance(obj, np.ndarray):
        if obj.ndim == 1 and obj.shape[0] == len(REF_VARIABLES):
            names: tuple[str, ...] | None = REF_VARIABLES
        elif obj.ndim == 1 and obj.shape[0] == len(REF_FLUX_VARIABLES):
            names = REF_FLUX_VARIABLES
        else:
            names = None
        flat = obj.ravel()
        for i, v in enumerate(flat):
            yield f"{p}{names[i] if names else i}", float(v)
        return
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            if f.name in {"nfold", "date", "time", "level", "Filename", "model"}:
                continue
            yield from flatten(getattr(obj, f.name), f"{p}{f.name}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key = (
                k
                if isinstance(k, str)
                else ".".join(str(x) for x in k)
                if isinstance(k, tuple)
                else _var_name(k)
                if type(k).__name__ == "Var"
                else str(k)
            )
            yield from flatten(v, f"{p}{key}")
        return
    if isinstance(obj, list | tuple):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{p}{i}")
        return
    # Unknown type: record nothing rather than guess.


# ---------------------------------------------------------------------------
# Taps: wrap the prototype stage functions to read state process_period keeps local
# ---------------------------------------------------------------------------

_CTX: dict[str, object] = {}
_SERIES_ON = False


def _series_frame(arr: np.ndarray) -> pl.DataFrame:
    a = np.asarray(arr, dtype=np.float64)
    return pl.DataFrame({name: a[:, i] for i, name in enumerate(REF_VARIABLES[: a.shape[1]])})


def _tap(module: object, name: str, after: Callable[[object, tuple], None]) -> None:
    original = getattr(module, name)

    def wrapper(*args: object, **kwargs: object) -> object:
        out = original(*args, **kwargs)
        after(out, args)
        return out

    wrapper.__wrapped__ = original  # type: ignore[attr-defined]
    setattr(module, name, wrapper)


def install_taps() -> None:
    import vortice.pipeline as pl_mod

    def raw_stats(out: object, args: tuple) -> None:
        _CTX["raw_stats"] = out
        if _SERIES_ON:
            _CTX["series.converted"] = _series_frame(args[0])  # type: ignore[arg-type]

    def screened(out: object, _args: tuple) -> None:
        if _SERIES_ON:
            _CTX["series.screened"] = _series_frame(out[0])  # type: ignore[index]

    def rotated(out: object, _args: tuple) -> None:
        if _SERIES_ON:
            _CTX["series.rotated"] = _series_frame(out[0])  # type: ignore[index]

    def aligned(out: object, _args: tuple) -> None:
        if _SERIES_ON:
            _CTX["series.aligned"] = _series_frame(out[0])  # type: ignore[index]

    def detrended(out: object, _args: tuple) -> None:
        _CTX["random_uncertainty_raw"] = out[2]  # type: ignore[index]
        if _SERIES_ON:
            _CTX["series.fluctuations"] = _series_frame(out[0])  # type: ignore[index]

    _tap(pl_mod, "_compute_raw_stats", raw_stats)
    _tap(pl_mod, "_run_screening", screened)
    _tap(pl_mod, "_apply_tilt_correction", rotated)
    _tap(pl_mod, "_run_timelag_handling", aligned)
    _tap(pl_mod, "_run_detrending_and_random_uncertainty", detrended)


# ---------------------------------------------------------------------------
# One PipelineResult -> checkpoint rows
# ---------------------------------------------------------------------------


def record_result(w: StoreWriter, dt: datetime, r: object, biomet: object) -> None:
    S = w.scalars
    S(dt, "biomet", flatten(biomet))
    if "raw_stats" in _CTX:
        S(dt, "raw_stats", flatten(_CTX["raw_stats"]))
    S(
        dt,
        "diagnostics",
        flatten(
            {
                "diag77": r.diag77_counts,
                "diag75": r.diag75_counts,
                "agc75": r.agc75,
                "diag72": r.diag72_counts,
                "agc72": r.agc72,
            }
        ),
    )
    S(
        dt,
        "screening",
        flatten(
            {
                "absolute_limits": r.al_s,
                "spikes": r.e2spikes,
                "despiking_passes": r.m_despiking,
                "flag": r.int_hf,
                "records.raw": r.n_raw_records,
                "records.used": r.used_records,
                "records.expected": r.expected_records,
            }
        ),
    )
    S(dt, "pre_rotation_stats", flatten(r.post_aoa_stats))
    S(dt, "rotation", flatten({"yaw": r.yaw, "pitch": r.pitch, "roll": r.roll}))
    S(dt, "rotated_stats", flatten(r.post_tilt_stats))
    lags = {f"samples.{_var_name(k)}": v for k, v in r.lags.items()}
    S(
        dt,
        "timelag",
        flatten(
            {
                "used_s": r.used_timelag,
                "found_s": r.actual_timelag,
                "default_used": r.def_tlag_used,
                **lags,
            }
        ),
    )
    S(dt, "aligned_stats", flatten(r.post_timelag_stats))
    S(dt, "fluctuation_stats", flatten(r.fluctuation_stats))
    S(
        dt,
        "random_uncertainty",
        flatten(
            {
                "raw": _CTX.get("random_uncertainty_raw"),
                "scaled": r.rand_uncer,
                "scaled.LE": r.rand_uncer_LE,
                "scaled.ET": r.rand_uncer_ET,
                "mahrt98_nr": r.mahrt98_NR,
            }
        ),
    )
    S(dt, "spectral_factors", flatten({"factor": r.bpcf, "z_d": r.z_d}))
    for level, flux in enumerate((r.flux0, r.flux1, r.flux2, r.flux3)):
        S(dt, f"flux_l{level}", flatten(flux))
    S(dt, "ambient", flatten(r.ambient))
    S(dt, "air_density", flatten(r.rho))
    if r.qc_flags is not None:
        S(dt, "qc", flatten(dict(r.qc_flags)))
    S(dt, "footprint", flatten(r.foot))
    S(dt, "storage", flatten(r.stor))
    S(dt, "user_variables", flatten({"mean": dict(r.user_means)}))


# ---------------------------------------------------------------------------
# Running the prototype
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Job:
    cfg: object  # The prototype ResolvedConfig, fits already applied
    paths: list[Path]
    biomet: object
    out: Path
    keys: list[datetime]
    seed: datetime | None
    series: frozenset[datetime] | None  # None: every period
    want_series: bool
    part: str | None
    write_outputs: bool


def _prepare(config: Path, workers: int = 1):  # noqa: ANN202 - the prototype types
    """Resolve the config and run the pre-passes (fits) once, as ``vortice run`` does."""
    from vortice.config.loader import load_config
    from vortice.config.resolve import resolve
    from vortice.runner import (
        fit_planar_fit,
        fit_spectral_assessment,
        fit_timelag_optimization,
        load_biomet,
        resolve_input_paths,
    )

    cfg = resolve(load_config(config))
    if cfg.bugs or getattr(cfg.profile, "value", "native") != "native":
        raise SystemExit(
            "this config turns on the prototype's bug-reproduction settings; only its default "
            "physics is a valid reference. Remove the [compat] section."
        )
    paths = resolve_input_paths(cfg)
    if not paths:
        raise SystemExit("no input files match the config")
    biomet = load_biomet(cfg, paths)
    fits: dict[str, object] = {}
    proc = cfg.processing
    if proc.planar_fit is not None and proc.planar_fit_data is None:
        fit = fit_planar_fit(paths, cfg, max_workers=workers)
        fits["planar_fit"] = fit.data
        cfg = dataclasses.replace(
            cfg, processing=dataclasses.replace(proc, planar_fit_data=fit.data)
        )
    proc = cfg.processing
    if proc.timelag_optimization is not None and proc.timelag_optimization_data is None:
        opt = fit_timelag_optimization(paths, cfg, biomet=biomet, max_workers=workers)
        fits["timelag_optimization"] = opt
        cfg = dataclasses.replace(
            cfg, processing=dataclasses.replace(proc, timelag_optimization_data=opt)
        )
    if cfg.spectral.in_situ is not None and cfg.spectral.assessment is None:
        sa = fit_spectral_assessment(paths, cfg, biomet=biomet, max_workers=workers)
        fits["spectral_assessment"] = sa
        cfg = dataclasses.replace(cfg, spectral=dataclasses.replace(cfg.spectral, assessment=sa))
    return cfg, paths, biomet, fits


def run_job(job: Job) -> int:
    global _SERIES_ON
    from vortice.io.output_row import build_full_output_dataframe
    from vortice.io.signal_builder import absent_gases, user_variable_order
    from vortice.runner import PeriodOutputBuilder, run_periods_sequential

    install_taps()
    _SERIES_ON = job.want_series
    cfg, paths, biomet = job.cfg, job.paths, job.biomet
    order = user_variable_order(cfg, False)
    builder = PeriodOutputBuilder(cfg.processing.averaging_seconds, order, False, absent_gases(cfg))
    wanted = set(job.keys) | ({job.seed} if job.seed else set())
    w = StoreWriter(job.out, part=job.part)
    rows, row_keys = [], []
    for dt, result, means, err in run_periods_sequential(
        paths, cfg, biomet=biomet, period_filter=lambda k: k in wanted
    ):
        ctx = dict(_CTX)
        _CTX.clear()
        is_seed = dt == job.seed
        if result is not None:
            row = builder.add(dt, result)  # also fills result.stor from the previous period
        if is_seed:
            continue
        if err is not None:
            w.period(PeriodRecord(dt, "error", err))
            continue
        if result is None:
            w.period(PeriodRecord(dt, "skipped"))
            continue
        w.period(PeriodRecord(dt, "ok", None, result.n_raw_records, result.used_records))
        _CTX.update(ctx)
        record_result(w, dt, result, means)
        if job.want_series and (job.series is None or dt in job.series):
            for k, frame in ctx.items():
                if k.startswith("series."):
                    w.series(dt, k.removeprefix("series."), frame)  # type: ignore[arg-type]
        _CTX.clear()
        rows.append(row)
        row_keys.append(dt)
    if job.write_outputs and rows:
        df = build_full_output_dataframe(rows, user_var_order=order)
        df = df.with_columns(pl.Series("period_start", row_keys, dtype=pl.Datetime("us")))
        w.output("full_output", df)
    w.close()
    return len(job.keys)


def _git(repo: Path, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="oracle.ref_capture", description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path, help="the prototype TOML config")
    ap.add_argument("-o", "--out", type=Path, required=True, help="checkpoint store directory")
    ap.add_argument("--start", type=_parse_dt, help="first period start (inclusive)")
    ap.add_argument("--end", type=_parse_dt, help="last period start (inclusive)")
    ap.add_argument(
        "--period",
        type=_parse_dt,
        action="append",
        default=[],
        help="capture only this period start (repeatable)",
    )
    ap.add_argument(
        "--series",
        nargs="?",
        const="all",
        default=None,
        help="also store per-sample arrays: 'all', or a comma list of period starts",
    )
    ap.add_argument("-j", "--workers", type=int, default=1)
    ap.add_argument("--no-outputs", action="store_true", help="skip the final output table")
    a = ap.parse_args(argv)

    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty; choose a new store directory")

    from vortice.runner import LazyPeriodSource

    t0 = time.time()
    cfg, paths, biomet, fits = _prepare(a.config, max(1, a.workers))
    all_keys = list(LazyPeriodSource(paths, cfg).iter_period_keys())
    keys = [
        k
        for k in all_keys
        if (a.start is None or k >= a.start)
        and (a.end is None or k <= a.end)
        and (not a.period or k in set(a.period))
    ]
    if not keys:
        raise SystemExit("no periods selected")
    series = (
        None if a.series in (None, "all") else frozenset(_parse_dt(s) for s in a.series.split(","))
    )
    want_series = a.series is not None
    index = {k: i for i, k in enumerate(all_keys)}

    def seed_for(k: datetime) -> datetime | None:
        i = index[k]
        return all_keys[i - 1] if i > 0 else None

    n = max(1, min(a.workers, len(keys)))
    chunks = [list(c) for c in np.array_split(np.array(keys, dtype=object), n) if len(c)]
    jobs = [
        Job(
            cfg,
            paths,
            biomet,
            a.out,
            c,
            seed_for(c[0]),
            series,
            want_series,
            None if n == 1 else f"{i:03d}",
            not a.no_outputs,
        )
        for i, c in enumerate(chunks)
    ]
    if n == 1:
        run_job(jobs[0])
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n, mp_context=ctx) as ex:
            list(ex.map(_run_job_in_worker, jobs))
        merge_parts(a.out)

    fit_store = StoreWriter(a.out / "fits")
    epoch = datetime(1970, 1, 1)
    for name, obj in fits.items():
        fit_store.scalars(epoch, name, flatten(obj))
    fit_store.close()

    ref_root = Path(sys.modules["vortice"].__file__ or ".").resolve().parents[1]
    write_manifest(
        a.out,
        {
            "writer": "prototype",
            "reference_repo": str(ref_root),
            "reference_commit": _git(ref_root, "rev-parse", "HEAD"),
            "reference_dirty": bool(_git(ref_root, "status", "--porcelain")),
            "config": str(a.config.resolve()),
            "config_sha256": hashlib.sha256(a.config.read_bytes()).hexdigest(),
            "periods_selected": len(keys),
            "first_period": keys[0],
            "last_period": keys[-1],
            "series": a.series,
            "workers": n,
            "python": platform.python_version(),
            "host": platform.node(),
            "created": datetime.now().isoformat(timespec="seconds"),
            "elapsed_s": round(time.time() - t0, 1),
            "argv": sys.argv,
        },
    )
    print(f"captured {len(keys)} period(s) into {a.out} in {time.time() - t0:.1f} s")


def _run_job_in_worker(job: Job) -> int:
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    return run_job(job)


if __name__ == "__main__":
    main()
