# SPDX-License-Identifier: AGPL-3.0-or-later
"""Option coverage (plan 13, VAL-9): every enum value and boolean of the processing and
station schemas, and what exercises it: an oracle scenario, a test, or nothing because
the option only describes the site (`DESCRIPTIVE`).

    ../.venv/bin/python -m oracle.coverage          # from debug/: writes coverage.toml

The scenarios are read from their translations (``scenarios/generated/v/``), loaded
by vortice so that defaults count; ``coverage.toml`` is versioned, so the check in
``tests/test_option_coverage.py`` needs neither the warehouse nor the reference. A
boolean counts as exercised when a scenario sets it away from its default.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
COVERAGE = HERE / "coverage.toml"

# Options that describe the site and change no number (they reach the metadata tables
# as written), by schema path: the reason they need no scenario.
DESCRIPTIVE = {
    "equipment[].kind": "equipment inventory; the processing reads the model",
    "instrument_models[].kind": "equipment inventory; the processing reads the model",
    "equipment[].properties.*": "free-form equipment properties, written as given",
    "log[].equipment.*.properties.*": "free-form equipment properties, written as given",
    "log[].event": "the event's name; its effect comes from the entry's fields",
    "series[].quantity=other": "a user series, written as given",
    "series[].quantity=lai": "reported per period with its origin; no stage reads it",
    "log[].variables.*.role=flow_rate": "an analyzer-side variable; `from_data` reads any",
    "log[].variables.*.role=soil_water_content": "biomet, passed through",
    "log[].variables.*.role=soil_temperature": "biomet, passed through",
    "log[].variables.*.role=precipitation": "biomet, passed through",
    "log[].variables.*.role=wind_speed": "biomet, passed through",
    "log[].variables.*.role=wind_direction": "biomet, passed through",
}

# Options a test exercises under another name (a kernel called directly): the test.
TESTED = {
    "processing:qc.tests.spikes.method=mauder_13": "tests/test_despike_mauder.py",
}

# A per-entry override in the log is the same field as the equipment's own.
ALIASES = (("station:log[].equipment.*.", "station:equipment[]."),)


def _resolve(s: dict, defs: dict) -> dict:
    return defs[s["$ref"].split("/")[-1]] if "$ref" in s else s


def _branches(s: dict, defs: dict) -> list[dict]:
    s = _resolve(s, defs)
    out = [s]
    for k in ("anyOf", "oneOf", "allOf"):
        for x in s.get(k, []):
            out += _branches(x, defs)
    return out


def options(model: Any) -> dict[str, Any]:
    """Every option of `model`'s schema: `path=value` for an enum value, `path` for a
    boolean (with its default, or None)."""
    sch = model.model_json_schema()
    defs = sch.get("$defs", {})
    out: dict[str, Any] = {}

    def walk(s: dict, path: str, default: Any = None) -> None:
        for b in _branches(s, defs):
            default = b.get("default", default)
            for v in b.get("enum", []):
                if isinstance(v, str):
                    out[f"{path}={v}"] = None
            if isinstance(b.get("const"), str):
                out[f"{path}={b['const']}"] = None
            if b.get("type") == "boolean":
                out[path] = default
            for k, x in b.get("properties", {}).items():
                walk(x, f"{path}.{k}" if path else k, x.get("default"))
            if "items" in b:
                walk(b["items"], path + "[]")
            if isinstance(b.get("additionalProperties"), dict):
                walk(b["additionalProperties"], path + ".*")

    walk(sch, "")
    return out


def values(model: Any, value: Any) -> set[str]:
    """The options a loaded config sets: `path=value` for enum values, `path=true`
    or `path=false` for booleans, with the schema's paths."""
    sch = model.model_json_schema()
    defs = sch.get("$defs", {})
    out: set[str] = set()

    def walk(s: dict, v: Any, path: str) -> None:
        bs = _branches(s, defs)
        if isinstance(v, bool):
            out.add(f"{path}={str(v).lower()}")
        elif isinstance(v, str):
            out.add(f"{path}={v}")
        elif isinstance(v, list):
            for b in bs:
                if "items" in b:
                    for x in v:
                        walk(b["items"], x, path + "[]")
                    return
        elif isinstance(v, dict):
            props: dict[str, dict] = {}
            extra = None
            for b in bs:
                props |= b.get("properties", {})
                if isinstance(b.get("additionalProperties"), dict):
                    extra = b["additionalProperties"]
            for k, x in v.items():
                if k in props:
                    walk(props[k], x, f"{path}.{k}" if path else k)
                elif extra is not None:
                    walk(extra, x, path + ".*")

    walk(sch, value, "")
    return out


def _models():
    from vortice.config.processing import Processing
    from vortice.config.station import Station

    return {"processing": Processing, "station": Station}


def scenario_coverage() -> dict[str, list[str]]:
    """Option -> the translated scenarios that exercise it."""
    from vortice.config.loader import load

    seen: dict[str, set[str]] = defaultdict(set)
    models = _models()
    known = {f"{k}:{o}" for k, m in models.items() for o in options(m)}
    for proc in sorted((HERE / "scenarios/generated/v").glob("*/processing.toml")):
        cfg = load(proc)
        name = proc.parent.name
        for kind, obj in (("processing", cfg.processing), ("station", cfg.station)):
            for v in values(models[kind], obj.model_dump(mode="json")):
                key = f"{kind}:{v}"
                if key in known or key.rsplit("=", 1)[0] in known:  # an option, not data
                    seen[key].add(name)
    return {k: sorted(v) for k, v in sorted(seen.items())}


def _test_text() -> str:
    return "\n".join(p.read_text() for p in sorted((ROOT / "tests").glob("*.py")))


def uncovered(scenarios: dict[str, list[str]], text: str | None = None) -> list[str]:
    """The options no scenario, test or `DESCRIPTIVE` entry covers. A test covers an
    enum value it quotes or names as an enum member, and a boolean it names."""
    text = _test_text() if text is None else text
    missing = []
    for kind, model in _models().items():
        for opt, default in options(model).items():
            path, _, val = opt.partition("=")
            if path in DESCRIPTIVE or opt in DESCRIPTIVE or f"{kind}:{opt}" in TESTED:
                continue
            base = f"{kind}:{opt}"
            names = {base} | {b + base[len(a) :] for a, b in ALIASES if base.startswith(a)}
            if val:
                if names & scenarios.keys():
                    continue
                if re.search(rf"""["']{re.escape(val)}["']|\.{val.upper()}\b""", text):
                    continue
            else:
                flip = "false" if default else "true"
                if any(f"{n}={flip}" in scenarios for n in names):
                    continue
                key = path.rsplit(".", 1)[-1].rstrip("[]")
                if re.search(rf"\b{re.escape(key)}\b", text):
                    continue
            missing.append(f"{kind}:{opt}")
    return missing


def main() -> None:
    import tomli_w

    cov = scenario_coverage()
    COVERAGE.write_text(
        "# Options exercised by oracle scenarios (plan 13, VAL-9), up to three each.\n"
        "# Written by `python -m oracle.coverage`; do not edit.\n\n"
        + tomli_w.dumps({"options": {k: v[:3] for k, v in cov.items()}})
    )
    left = uncovered(cov)
    print(f"{len(cov)} options exercised by scenarios; {len(left)} uncovered")
    for m in left:
        print("  ", m)


if __name__ == "__main__":
    main()
