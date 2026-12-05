# SPDX-License-Identifier: AGPL-3.0-or-later
"""The `vortice` command (plan 14). It renders results; the library never prints."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path


class _Renderer:
    """Run events as a progress line on a terminal, plain lines otherwise."""

    def __init__(self, stream=sys.stderr) -> None:
        self.stream = stream
        self.tty = stream.isatty()
        self.done = self.total = self.errors = 0

    def __call__(self, e) -> None:
        from . import events as ev

        if isinstance(e, ev.PlanReady):
            self.total += e.periods
            self._line(f"{e.system or 'run'}: {e.periods} periods in {e.blocks} blocks")
        elif isinstance(e, ev.FitStarted):
            self._line(f"fit {e.kind} ({e.system or 'run'})...")
        elif isinstance(e, ev.PeriodFinished):
            self.done += 1
            self.errors += e.status == "error"
            if self.tty:
                self.stream.write(f"\r{self.done}/{self.total} periods, {self.errors} errors")
                self.stream.flush()
        elif isinstance(e, ev.BlockFinished) and not self.tty:
            self._line(f"block {e.index + 1}/{e.total} done ({self.done} periods)")
        elif isinstance(e, ev.RunFinished) and self.tty:
            self.stream.write("\n")

    def _line(self, text: str) -> None:
        if self.tty and self.done:
            self.stream.write("\n")
        print(text, file=self.stream)


def _load(path: Path):
    from .config.loader import ConfigError, load

    try:
        return load(path)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return None


def _run(a: argparse.Namespace) -> int:
    from . import api, events

    cfg = _load(a.config)
    if cfg is None:
        return 1
    out = a.output or cfg.resolve(cfg.processing.output.path, from_station=False)
    if a.probe is not None:
        return _run_probed(cfg, Path(out), a)
    token = events.CancelToken()
    try:
        result = api.run(
            cfg,
            periods=api.Periods(a.start, a.end),
            workers=a.jobs,
            block=a.block,
            on_event=_Renderer(),
            cancel=token,
            output=out,
            resume=a.resume,
            fail_fast=a.fail_fast,
        )
    except api.PeriodError as e:
        print(f"stopped: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        token.cancel()
        print("cancelled", file=sys.stderr)
        return 130
    sm = result.summary
    print(
        f"{sm.periods} periods ({sm.ok} ok, {sm.skipped} skipped, {sm.errors} errors) "
        f"-> {out} in {sm.seconds:.1f} s"
    )
    if sm.cancelled:
        return 130
    return 2 if sm.errors else 0


def _run_probed(cfg, out: Path, a: argparse.Namespace) -> int:
    """In process, with a checkpoint probe writing every stage's quantities to a store
    (plan 13): for comparing runs stage by stage."""
    from . import __version__
    from .engine.checkpoint import CheckpointProbe
    from .engine.run import run
    from .outputs.tables import TableWriter

    probe = CheckpointProbe(a.probe)
    writer = TableWriter(out, tuple(cfg.processing.output.tables))
    writer.config = cfg
    summary = run(cfg, probe=probe, start=a.start, end=a.end, sink=writer.add, block=a.block)
    probe.close({"config": str(a.config), "vortice_version": __version__})
    writer.close({"vortice_version": __version__, "config": str(a.config), "probe": str(a.probe)})
    print(f"{summary.periods} periods ({summary.errors} errors) -> {out}; store {a.probe}")
    return 2 if summary.errors else 0


def _check(a: argparse.Namespace) -> int:
    from . import api

    cfg = _load(a.config)
    if cfg is None:
        return 1
    r = api.check(cfg, data=not a.no_data)
    for sid, n in r.files.items():
        print(f"stream {sid}: {n} files")
    for name in r.systems:
        print(f"system {name}: {r.periods.get(name, 0)} periods")
    for d in r.deployments:
        print(
            f"deployment {d.name}: from {d.start:%Y-%m-%d %H:%M}"
            + (f" to {d.end:%Y-%m-%d %H:%M}" if d.end else "")
        )
    print("fits: " + (", ".join(r.fits) or "none"))
    for f in r.findings:
        print(f)
    return 0 if r.ok else 1


def _fit(a: argparse.Namespace) -> int:
    from . import api
    from .engine import fit_file

    cfg = _load(a.config)
    if cfg is None:
        return 1
    kind = {"planar": "planar_fit", "timelag": "timelag_optimization"}.get(
        a.kind, "spectral_assessment"
    )
    window = (a.start, a.end) if a.start and a.end else None
    data = api.fit(cfg, kind, window=window, workers=a.jobs, on_event=_Renderer())
    if data is None:
        print(f"no {kind} could be computed", file=sys.stderr)
        return 2
    fit_file.write(Path(a.output), kind, data.to_doc(), cfg, window)
    print(a.output)
    return 0


def _timeline(a: argparse.Namespace) -> int:
    import polars as pl

    from . import api

    cfg = _load(a.config)
    if cfg is None:
        return 1
    df = api.timeline(cfg, a.start, a.end)
    if a.output:
        df.write_csv(a.output) if str(a.output).endswith(".csv") else df.write_parquet(a.output)
        print(a.output)
    else:
        with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
            print(df)
    return 0


def _explain(a: argparse.Namespace) -> int:
    from . import api

    cfg = _load(a.config)
    if cfg is None:
        return 1
    ex = api.explain(cfg, a.period)
    print(
        f"period {ex.period:%Y-%m-%d %H:%M}: {ex.status}" + (f" ({ex.reason})" if ex.reason else "")
    )
    if ex.settings is not None:
        s = ex.settings
        print(f"system {s.system}, deployment {s.deployment}, sonic {s.sonic_model}")
        print(f"variables: {', '.join(s.sample_ids)}")
        print(f"north offset {s.north_offset_deg:.2f} deg, {s.expected_samples} samples expected")
    print("stages: " + " > ".join(ex.stages))
    for k, v in ex.products.get("flux_l3", {}).items():
        if not k.startswith(("E_", "Hi_")):
            print(f"  {k} = {v:.6g}")
    return 0


def _export(a: argparse.Namespace) -> int:
    if a.kind == "wide":
        from .exports.wide import export

        print(export(a.source, a.output or a.source / "wide.parquet"))
    elif a.kind == "fluxnet":
        from .exports.fluxnet import export as fluxnet

        if not a.site_id:
            print("fluxnet export needs --site-id", file=sys.stderr)
            return 2
        for p in fluxnet(a.source, a.site_id, a.resolution, a.output or a.source / "fluxnet"):
            print(p)
    else:
        from .config.loader import load
        from .exports.badm import export as badm

        if not a.site_id:
            print("badm export needs --site-id", file=sys.stderr)
            return 2
        for p in badm(load(a.source), a.site_id, a.output or Path("badm")):
            print(p)
    return 0


def _station_new(a: argparse.Namespace) -> int:
    from .station.draft import from_files

    a.output.write_text(from_files(a.files, a.name), encoding="utf-8")
    print(a.output)
    return 0


def _station_from_ghg(a: argparse.Namespace) -> int:
    from .station.draft import from_ghg

    prop = from_ghg(a.files)
    if a.into is not None:
        from .config.station import Entry
        from .station.edit import load as load_station

        st = load_station(a.into)
        known = {e.id for e in st.station.equipment}
        for unit in prop.equipment:
            if unit["id"] not in known:
                st = st.add_equipment(unit)
        last = st.timeline().states[-1] if st.station.log else None
        added = 0
        for e in prop.entries:
            entry = Entry.model_validate(e)
            if last is not None and entry.time <= st.timeline().times[-1]:
                pv = st.preview(entry)
                if not pv.changes:
                    continue  # already in the log
            st = st.add(entry)
            added += 1
        st.write(a.into)
        print(f"{a.into}: {added} entries added")
        for n in prop.notes:
            print(n)
        return 0
    text = prop.to_toml()
    if a.output:
        a.output.write_text(text, encoding="utf-8")
        print(a.output)
    else:
        print(text, end="")
    return 0


def _inspect(a: argparse.Namespace) -> int:
    from .io.facts import inspect, read_facts

    i = inspect(a.file)
    print(f"{i.path.name}: {i.format}, {i.records} records")
    if i.first is not None:
        step = f", step {i.step_s:g} s" if i.step_s else ""
        print(f"from {i.first} to {i.last}{step}")
    print("columns: " + ", ".join(i.columns))
    for f in read_facts(a.file):
        if not f.key.startswith("column."):
            print(f"  {f.key} = {f.value}  ({f.source})")
    return 0


def _station(a: argparse.Namespace) -> int:
    from .config.loader import ConfigError, load

    try:
        cfg = load(a.config)
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 1
    if a.action == "check":
        from .station.check import check

        found = check(cfg, data=not a.no_data)
        for f in found:
            print(f)
        errors = sum(f.severity == "error" for f in found)
        print(f"{errors} error(s), {len(found) - errors} warning(s)")
        return 1 if errors else 0
    from .station.history import as_text, history, show

    if a.action == "history":
        for line in history(cfg.station):
            print(line)
    else:
        print(as_text(show(cfg.station, a.at)))
    return 0


def _fmt(a: argparse.Namespace) -> int:
    from .config.fmt import fmt

    changed = 0
    for path in a.files:
        text = path.read_text()
        new = fmt(text)
        if new != text:
            changed += 1
            if a.check:
                print(f"would reformat {path}")
            else:
                path.write_text(new)
                print(f"reformatted {path}")
    return 1 if a.check and changed else 0


def _schema(a: argparse.Namespace) -> int:
    import json

    from .config.schema import schema

    text = json.dumps(schema(a.kind), indent=2, ensure_ascii=False) + "\n"
    if a.output:
        Path(a.output).write_text(text)
    else:
        print(text, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    from . import __version__

    ap = argparse.ArgumentParser(prog="vortice", description="Eddy-covariance processing.")
    ap.add_argument("--version", action="version", version=f"vortice {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="process a processing config (or a station file)")
    r.add_argument("config", type=Path, help="a processing config, or a station file (defaults)")
    r.add_argument(
        "-o", "--output", type=Path, help="output folder (default: the config's output.path)"
    )
    r.add_argument("-j", "--jobs", type=int, default=1, help="worker processes (default 1)")
    r.add_argument("--block", type=int, default=48, help="periods per block")
    r.add_argument(
        "--resume", action="store_true", help="continue an interrupted run into the same output"
    )
    r.add_argument("--fail-fast", action="store_true", help="stop at the first period that errors")
    r.add_argument(
        "--probe", type=Path, help="also write a checkpoint store of every stage (in process)"
    )
    r.add_argument(
        "--start",
        type=datetime.fromisoformat,
        help="first period start, ISO 8601 (default: the first in the data)",
    )
    r.add_argument(
        "--end",
        type=datetime.fromisoformat,
        help="last period start, ISO 8601 (default: the last in the data)",
    )
    r.set_defaults(func=_run)
    c = sub.add_parser("check", help="dry run: files, systems, deployments, fits, station rules")
    c.add_argument("config", type=Path, help="a processing config (.toml)")
    c.add_argument("--no-data", action="store_true", help="don't open the data files")
    c.set_defaults(func=_check)
    f = sub.add_parser("fit", help="one pass before the run, written as a fit file")
    f.add_argument(
        "kind",
        choices=["planar", "timelag", "spectra"],
        help="planar fit, time-lag optimization or spectral assessment",
    )
    f.add_argument("config", type=Path, help="a processing config (.toml)")
    f.add_argument("-o", "--output", type=Path, required=True, help="the fit file to write")
    f.add_argument(
        "--start",
        type=datetime.fromisoformat,
        help="first period start, ISO 8601 (default: the first in the data)",
    )
    f.add_argument(
        "--end",
        type=datetime.fromisoformat,
        help="last period start, ISO 8601 (default: the last in the data)",
    )
    f.add_argument("-j", "--jobs", type=int, default=1, help="worker processes (default 1)")
    f.set_defaults(func=_fit)
    tl = sub.add_parser("timeline", help="per-period settings resolved from the station")
    tl.add_argument("action", choices=["show"])
    tl.add_argument("config", type=Path, help="a processing config (.toml)")
    tl.add_argument(
        "--start",
        type=datetime.fromisoformat,
        help="first period start, ISO 8601 (default: the first in the data)",
    )
    tl.add_argument(
        "--end",
        type=datetime.fromisoformat,
        help="last period start, ISO 8601 (default: the last in the data)",
    )
    tl.add_argument("-o", "--output", type=Path, help=".csv or .parquet")
    tl.set_defaults(func=_timeline)
    ex = sub.add_parser("explain", help="one period in detail")
    ex.add_argument("config", type=Path, help="a processing config (.toml)")
    ex.add_argument(
        "--period", type=datetime.fromisoformat, required=True, help="the period start, ISO 8601"
    )
    ex.set_defaults(func=_explain)
    e = sub.add_parser("export", help="standard exports of a run's tables or of a station")
    e.add_argument(
        "kind", choices=["wide", "fluxnet", "badm"], help="wide table, FLUXNET CSV or BADM sheet"
    )
    e.add_argument("source", type=Path, help="a run's output folder (badm: a station file)")
    e.add_argument("-o", "--output", type=Path, help="where to write (default: in the source)")
    e.add_argument("--site-id", help="FLUXNET site id, e.g. BR-Cs1")
    e.add_argument(
        "--resolution", default="HH", choices=["HH", "HR"], help="FLUXNET: half-hourly or hourly"
    )
    e.set_defaults(func=_export)
    fm = sub.add_parser("fmt", help="canonical layout of station and processing files")
    fm.add_argument("files", type=Path, nargs="+", help="station and processing files")
    fm.add_argument("--check", action="store_true", help="only report files that would change")
    fm.set_defaults(func=_fmt)
    sc = sub.add_parser("schema", help="the JSON Schema of a station or processing file")
    sc.add_argument("kind", choices=["station", "processing"])
    sc.add_argument("-o", "--output", type=Path, help="file to write (default: standard output)")
    sc.set_defaults(func=_schema)
    st = sub.add_parser("station", help="station rules, history, state, drafts from data")
    ss = st.add_subparsers(dest="action", required=True)
    for action, text in (
        ("check", "every station rule"),
        ("history", "each log moment and what it changed"),
        ("show", "the state at a date"),
    ):
        x = ss.add_parser(action, help=text)
        x.add_argument("config", type=Path, help="a station file, or a processing config")
        x.add_argument("--at", type=datetime.fromisoformat, help="show: the date (default: latest)")
        x.add_argument("--no-data", action="store_true", help="check: don't open the data files")
        x.set_defaults(func=_station)
    new = ss.add_parser("new", help="a draft station from data files")
    new.add_argument("files", type=Path, nargs="+", help="data files to draft from")
    new.add_argument("-o", "--output", type=Path, required=True, help="the station file to write")
    new.add_argument("--name", default="site", help="the site name")
    new.set_defaults(func=_station_new)
    gh = ss.add_parser("from-ghg", help="equipment and log entries from GHG metadata")
    gh.add_argument("files", type=Path, nargs="+", help=".ghg archives")
    gh.add_argument("-o", "--output", type=Path, help="file to write (default: standard output)")
    gh.add_argument("--into", type=Path, help="add the equipment and entries to this station")
    gh.set_defaults(func=_station_from_ghg)
    ins = sub.add_parser("inspect", help="a data file: format, columns, time span, step, facts")
    ins.add_argument("file", type=Path, help="a data file of any supported format")
    ins.set_defaults(func=_inspect)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
