# SPDX-License-Identifier: AGPL-3.0-or-later
"""FLUXNET / AmeriFlux FP-Standard export of the native tables (plan 12, OUT-7).

Names come from a mapping table (`fluxnet_map.toml`) and are checked against the
vendored FP-Standard base names (`fp_variables.toml`): a name outside the list is an
error. Several systems take the positional qualifier `_<H>_1_1` (H: the system's
order), listed in a sidecar. Missing values are −9999; timestamps YYYYMMDDHHMM.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import polars as pl

_HERE = Path(__file__).parent


def fp_variables() -> dict[str, dict[str, str]]:
    return tomllib.loads((_HERE / "fp_variables.toml").read_text())["variables"]


def mapping() -> list[dict]:
    return tomllib.loads((_HERE / "fluxnet_map.toml").read_text())["column"]


def export(out: Path, site_id: str, resolution: str, target: Path) -> list[Path]:
    """Write the FP-Standard file(s) of a run's native tables in `out` to `target`."""
    known = fp_variables()
    fluxes = pl.read_parquet(out / "fluxes.parquet")
    tables = {"fluxes": fluxes}
    for t in ("statistics", "biomet"):
        if (out / f"{t}.parquet").exists():
            tables[t] = pl.read_parquet(out / f"{t}.parquet")
    run = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    species = run.get("species", {})  # gas variable id → species
    roles = run.get("roles", {})  # role → variable id (wind, sonic temperature)
    by_species = {sp: v for v, sp in species.items()}
    systems = sorted(fluxes["system"].unique().to_list())
    target.mkdir(parents=True, exist_ok=True)
    qualifiers = {s: (f"_{i + 1}_1_1" if len(systems) > 1 else "") for i, s in enumerate(systems)}
    written = []
    frames = []
    for system in systems:
        base = fluxes.filter(pl.col("system") == system).select("period_start", "period_end")
        cols: list[pl.Series] = []
        for m in mapping():
            if m["fp"] not in known:
                raise ValueError(f"{m['fp']!r} is not an FP-Standard base name")
            native = m["native"]
            if "{g}" in native:
                v = by_species.get(m.get("species", ""))
                if v is None:
                    continue
                native = native.replace("{g}", v)
            for role, v in roles.items():
                native = native.replace("{" + role + "}", v)
            t = tables.get(m["table"])
            if t is None or native not in t.columns:
                continue
            part = t.filter(pl.col("system") == system).select("period_start", native)
            joined = base.join(part, on="period_start", how="left")[native].cast(pl.Float64)
            joined = joined * m.get("scale", 1.0) + m.get("offset", 0.0)
            if m["fp"].endswith("_SSITC_TEST"):
                joined = joined.cast(pl.Int64)
            cols.append(joined.alias(m["fp"] + qualifiers[system]))
        start = base["period_start"].dt.strftime("%Y%m%d%H%M").cast(pl.Int64)
        end = base["period_end"].dt.strftime("%Y%m%d%H%M").cast(pl.Int64)
        frames.append(
            pl.DataFrame([start.alias("TIMESTAMP_START"), end.alias("TIMESTAMP_END"), *cols])
        )
    df = frames[0]
    for other in frames[1:]:
        df = df.join(other, on=["TIMESTAMP_START", "TIMESTAMP_END"], how="full", coalesce=True)
    df = df.sort("TIMESTAMP_START").fill_nan(None)
    first, last = df["TIMESTAMP_START"].min(), df["TIMESTAMP_END"].max()
    path = target / f"{site_id}_{resolution}_{first}_{last}.csv"
    df.write_csv(path, null_value="-9999")
    written.append(path)
    if len(systems) > 1:
        side = target / f"{site_id}_{resolution}_qualifiers.json"
        side.write_text(json.dumps({s: q for s, q in qualifiers.items()}, indent=2))
        written.append(side)
    return written
