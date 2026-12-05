# SPDX-License-Identifier: AGPL-3.0-or-later
"""Translate a reference scenario config into a vortice station file and processing
config with the same settings (plan 03, CFG-11). Debug-only: no user has reference
configs.

    .venv/bin/python -m oracle.translate CONFIG.toml OUTDIR      # from debug/

Variable ids keep the reference's role names (`u`, `co2`, `air_t`, …), so the
checkpoint quantities of both sides line up without a mapping (plan 13).
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path
from typing import Any

import tomli_w

INSTALLED = "2000-01-01T00:00:00"

ROLE = {
    "u": ("wind_u", None),
    "v": ("wind_v", None),
    "w": ("wind_w", None),
    "ts": ("sonic_temperature", None),
    "co2": ("gas", "co2"),
    "h2o": ("gas", "h2o"),
    "ch4": ("gas", "ch4"),
    "gas4": ("gas", "n2o"),
    "cell_t": ("cell_temperature", None),
    "int_t_1": ("cell_temperature_in", None),
    "int_t_2": ("cell_temperature_out", None),
    "int_p": ("cell_pressure", None),
    "air_t": ("air_temperature", None),
    "air_p": ("air_pressure", None),
}
DIAGNOSTIC_MODELS = {"diag_75": "li7500", "diag_77": "li7700", "diag_72": "li7200"}


def _duration(text: str) -> str:
    t = text.strip().lower().replace(" ", "")
    for suffix, unit in (("min", "min"), ("h", "h"), ("s", "s")):
        if t.endswith(suffix):
            return f"{t[: -len(suffix)]} {unit}"
    return text


def _seconds(value: object) -> float:
    if isinstance(value, int | float):
        return float(value)
    number, unit = _duration(str(value)).split(" ")
    return float(number) * {"s": 1.0, "min": 60.0, "h": 3600.0}[unit]


def _biomet_sampling(paths: list[str], pattern: str, fmt: str) -> str:
    """The biomet files' most frequent record interval (the reference detects it)."""
    import polars as pl

    files = sorted(f for p in paths for f in Path(p).glob(pattern))
    if fmt != "parquet" or not files:
        return "1 min"
    ts = pl.concat([pl.read_parquet(f, columns=["TIMESTAMP"]) for f in files])["TIMESTAMP"]
    steps = (ts.diff().dt.total_microseconds() / 1e6).round(0).drop_nulls()
    step = int(steps.mode().sort()[0]) if len(steps) else 60
    return f"{step} s"


def _position_of(model_prefix: str, instruments: list[dict[str, Any]]) -> str | None:
    for i in instruments:
        if str(i.get("model", "")).startswith(model_prefix):
            return str(i["id"])
    return None


def translate(cfg: dict[str, Any], base: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """(station, processing) dictionaries for one reference config."""
    site = cfg["site"]
    inp = cfg["input"]
    ts = inp.get("timestamp", {})
    instruments: list[dict[str, Any]] = cfg.get("instruments", [])

    equipment = []
    positions: dict[str, dict[str, Any]] = {}
    sonic_proc: dict[str, str] = {}
    for i in instruments:
        kind = "sonic" if i["kind"] == "sonic" else "gas_analyzer"
        unit: dict[str, Any] = {"id": f"{i['id']}-unit", "kind": kind, "model": i["model"]}
        if kind == "sonic":
            settings: dict[str, Any] = {}
            if i.get("w_boost") or i.get("w_bug"):
                settings["w_boost_bug"] = True
            if i.get("output_rate_hz"):
                settings["output_rate_hz"] = i["output_rate_hz"]
            if settings:
                unit["sonic"] = settings
            cw = i.get("cross_wind_correction")
            if cw is not None:
                sonic_proc["cross_wind"] = "on" if cw else "off"
            if i.get("aoa_correction", "none") != "none":
                sonic_proc["angle_of_attack"] = i["aoa_correction"]
        equipment.append(unit)
        pos: dict[str, Any] = {"unit": f"{i['id']}-unit", "system": "ec", "height_m": i["height_m"]}
        if kind == "sonic":
            pos["north_offset_deg"] = i.get("north_offset_deg", 0.0)
            pos["north_reference"] = "true"
        sep = i.get("separation_m")
        if sep:
            pos["separation_m"] = sep
        if i.get("tube"):
            pos["tube"] = i["tube"]
        positions[i["id"]] = pos

    paths = [str((base / p).resolve()) for p in inp.get("paths", [])]
    stream = {
        "id": "hf",
        "format": inp["format"],
        "paths": paths,
        "pattern": inp["pattern"],
        "sampling": f"{inp['frequency_hz']} Hz",
        **{k: inp[k] for k in ("delimiter", "header_rows", "has_header") if k in inp},
        "timestamp": {
            "column": ts.get("column", "TIMESTAMP"),
            "reference": ts.get("reference", "end"),
            "timezone": ts.get("timezone", "UTC"),
            **({"format": ts["format"]} if ts.get("format") else {}),
        },
    }

    variables: dict[str, dict[str, Any]] = {}
    for vid, spec in inp.get("variables", {}).items():
        if vid in DIAGNOSTIC_MODELS or vid in ("diag_anem", "anemometer_diagnostic"):
            position = (
                _position_of("csat", instruments) or instruments[0]["id"]
                if vid in ("diag_anem", "anemometer_diagnostic")
                else _position_of(DIAGNOSTIC_MODELS[vid], instruments)
            )
            variables[vid] = {"stream": "hf", "column": spec["column"], "role": "diagnostic"}
            if position:
                variables[vid]["position"] = position
            continue
        role, species = ROLE[vid]
        v: dict[str, Any] = {"stream": "hf", "column": spec["column"], "role": role}
        if spec.get("instrument"):
            v["position"] = spec["instrument"]
        if species:
            v["species"] = species
        for key in ("units", "quantity", "scale"):
            if spec.get(key):
                v[key] = spec[key]
        variables[vid] = v
    for u in inp.get("user_variables", []):
        v = {"stream": "hf", "column": u["column"], "role": "user"}
        if u.get("instrument"):
            v["position"] = u["instrument"]
        if u.get("units"):
            v["units"] = u["units"]
        variables[u["name"]] = v

    log_extra: list[dict[str, Any]] = []
    calibration: dict[str, Any] = {}
    drift = cfg.get("processing", {}).get("drift")
    if drift:
        irga = next(i for i in instruments if "co2" in i.get("gases", []))
        unit_id = f"{irga['id']}-unit"
        cal = {
            k2: drift[k1]
            for k1, k2 in (
                ("direct_calibration_co2", "co2_direct"),
                ("direct_calibration_h2o", "h2o_direct"),
                ("inverse_calibration_co2", "co2_inverse"),
                ("inverse_calibration_h2o", "h2o_inverse"),
                ("temperature_sensitivity_b", "temperature_sensitivity_b"),
                ("temperature_sensitivity_c", "temperature_sensitivity_c"),
            )
            if k1 in drift
        }
        calibration[unit_id] = cal
        if drift.get("events_file"):
            import csv

            with (base / drift["events_file"]).open() as fh:
                for row in csv.DictReader(fh):
                    chk: dict[str, Any] = {"cleaning": row.get("cleaning", "").strip() == "1"}
                    if row.get("calibration_temperature"):
                        chk["temperature_k"] = float(row["calibration_temperature"])
                    for gas, unit in (("co2", "umol_mol"), ("h2o", "mmol_mol")):
                        if row.get(f"{gas}_offset") and row.get(f"{gas}_ref"):
                            chk[f"{gas}_offset_{unit}"] = float(row[f"{gas}_offset"])
                            chk[f"{gas}_reference_{unit}"] = float(row[f"{gas}_ref"])
                    log_extra.append(
                        {"at": f"{row['date']}T{row['time']}:00", "checks": {unit_id: chk}}
                    )

    streams = [stream]
    bio = cfg.get("biomet", {})
    if bio.get("source") == "files":
        bpaths = [str((base / p).resolve()) for p in bio.get("paths", [])]
        fmt = {"parquet": "parquet", "toa5": "toa5", "table": "csv"}[bio.get("format", "table")]
        streams.append(
            {
                "id": "biomet",
                "format": fmt,
                "paths": bpaths,
                "pattern": bio.get("pattern", "*.dat"),
                "sampling": _biomet_sampling(bpaths, bio.get("pattern", "*.dat"), fmt),
                "timestamp": {
                    "column": "TIMESTAMP",
                    "reference": bio.get("reference", "end"),
                    "timezone": ts.get("timezone", "UTC"),
                },
            }
        )
        roles = {
            "ta": "air_temperature",
            "pa": "air_pressure",
            "rh": "relative_humidity",
            "sw_in": "global_radiation",
            "lw_in": "longwave_in",
            "ppfd": "ppfd",
        }
        for key, spec in bio.get("variables", {}).items():
            var: dict[str, Any] = {"stream": "biomet", "column": spec["column"], "role": roles[key]}
            if spec.get("units"):
                var["units"] = spec["units"]
            if spec.get("aggregate"):
                var["aggregate"] = spec["aggregate"]
            variables[f"bio_{key}"] = var
        for spec in bio.get("passthrough", []):
            var = {"stream": "biomet", "column": spec["column"], "role": "user"}
            if spec.get("aggregate"):
                var["aggregate"] = spec["aggregate"]
            variables[spec["name"]] = var

    station: dict[str, Any] = {
        "schema_version": 1,
        "kind": "station",
        "site": {
            "name": site["name"],
            "latitude_deg": site["latitude_deg"],
            "longitude_deg": site["longitude_deg"],
            "altitude_m": site["altitude_m"],
            "timezone": ts.get("timezone", "UTC"),
            "magnetic_declination_deg": site.get("magnetic_declination_deg", 0.0),
        },
        "equipment": equipment,
        "streams": streams,
        "series": [{"id": "canopy", "quantity": "canopy_height", "file": "canopy.csv"}],
        "log": [
            {
                "at": INSTALLED,
                "event": "installation",
                "note": "translated from a reference scenario config",
                "positions": positions,
                "variables": variables,
                **({"calibration": calibration} if calibration else {}),
            },
            *log_extra,
        ],
    }

    proc_in = cfg.get("processing", {})
    processing: dict[str, Any] = {
        "averaging": _duration(proc_in.get("averaging_period", "30min")),
        "numerics": "sequential",
        # The reference counts a variable's missing share among the records present.
        "missing_samples": "records",
    }
    if sonic_proc:
        processing["sonic"] = sonic_proc
    if drift:
        processing["drift"] = {"method": drift["method"]}
    if "wpl" in proc_in:
        processing["wpl"] = proc_in["wpl"]
    if "timelag" in proc_in:
        tl = proc_in["timelag"]
        processing["timelag"] = {"method": tl["method"]}
        if "fallback" in tl:
            processing["timelag"]["fallback"] = tl["fallback"]
        if tl.get("covmax_stochastic_detrend"):
            processing["timelag"]["stochastic_detrend"] = True
        if "optimization" in tl:
            processing["timelag"]["optimization"] = dict(tl["optimization"])
        if tl.get("covmax_variable", "w") != "w":
            processing["timelag"]["reference_variable"] = tl["covmax_variable"]
    if "random_uncertainty" in proc_in:
        ru = proc_in["random_uncertainty"]
        processing["random_uncertainty"] = {"method": ru["method"]}
        if "its_method" in ru:
            processing["random_uncertainty"]["integral_time_scale"] = ru["its_method"]
        if "max_lag" in ru:
            processing["random_uncertainty"]["max_lag_s"] = float(ru["max_lag"])
    if "footprint" in proc_in:
        processing["footprint"] = dict(proc_in["footprint"])
    if "rotation" in proc_in:
        rot = proc_in["rotation"]
        method = rot.get("method", "double_tilt")
        processing["rotation"] = {
            "method": {"double_tilt": "double", "triple_rotation": "triple"}.get(method, method)
        }
        if "planar_fit" in rot:
            processing["rotation"]["planar_fit"] = dict(rot["planar_fit"])
    if "detrending" in proc_in:
        det = proc_in["detrending"]
        processing["detrending"] = {"method": det["method"]}
        if "time_constant" in det:
            processing["detrending"]["time_constant_s"] = _seconds(det["time_constant"])
    processing["series"] = {"canopy": {"method": "step"}}
    out = {
        "schema_version": 1,
        "kind": "processing",
        "station": "station.toml",
        "processing": processing,
        "qc": {
            "tests": cfg.get("qc", {}).get("tests", {}),
            **({"scheme": cfg["qc"]["scheme"]} if "scheme" in cfg.get("qc", {}) else {}),
        },
        "output": {"path": "out"},
    }
    filters: dict[str, Any] = {}
    fin = cfg.get("filters", {})
    if fin.get("records"):
        by_column = {v["column"]: k for k, v in variables.items()}
        recs = []
        for r in fin["records"]:
            vid = by_column.get(r["column"])
            if vid is None:
                vid = f"filter_{r['column']}"
                variables[vid] = {"stream": "hf", "column": r["column"], "role": "signal_strength"}
            recs.append(
                {"variable": vid, "threshold": r["threshold"], "above": r.get("above", True)}
            )
        filters["records"] = recs
    if fin.get("wind_direction"):
        filters["wind_direction"] = {
            "exclude": [
                {"from_deg": s.get("start_deg", 0.0), "to_deg": s["end_deg"]}
                for s in fin["wind_direction"].get("exclude", [])
            ]
        }
    if filters:
        out["filters"] = filters
    spectral = {
        k: v
        for k, v in cfg.get("spectral", {}).items()
        if k
        in (
            "high_frequency",
            "low_frequency",
            "in_situ",
            "correct_ghg_block_average",
            "correct_ghg_zero_order_hold",
        )
    }
    if spectral:
        out["spectral"] = spectral
    return station, out


def canopy_csv(cfg: dict[str, Any]) -> str:
    return f"at,value,note\n{INSTALLED},{cfg['site']['canopy_height_m']},constant\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("outdir", type=Path)
    a = ap.parse_args(argv)
    cfg = tomllib.loads(a.config.read_text())
    station, processing = translate(cfg, Path.cwd())
    a.outdir.mkdir(parents=True, exist_ok=True)
    (a.outdir / "station.toml").write_text(tomli_w.dumps(station))
    (a.outdir / "processing.toml").write_text(tomli_w.dumps(processing))
    (a.outdir / "canopy.csv").write_text(canopy_csv(cfg))


if __name__ == "__main__":
    main()
