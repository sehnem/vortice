# Contributing

The full rules (numerics, code style, tests, comments) are in
[AGENTS.md](https://github.com/sehnem/vortice/blob/main/AGENTS.md). This page is the
practical part.

## Setup

You need Python 3.12+, a Rust toolchain (`rustup`, stable) and
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sehnem/vortice && cd vortice
uv venv --python 3.12
uv pip install maturin
uv pip install -e . --group dev --group docs
make dev                     # rebuild the Rust extension (release) after Rust changes
pre-commit install           # fast checks on every commit
```

## Checks

```bash
make check     # everything CI runs: formatting, lint, types, clippy, Rust and Python tests
make fmt       # apply ruff and cargo formatting
make docs      # regenerate CONFIGURATION.md and STATION.md from the schemas
zensical serve # preview the documentation site
```

A change is done when `make check` passes. CI runs it on Linux with Python 3.12 and
3.13, builds the documentation with `--strict`, and builds wheels for Linux, macOS
and Windows.

## Where things are

| Path | What |
|---|---|
| `python/vortice/config/` | the station and processing schemas (pydantic) |
| `python/vortice/station/` | log replay: the site's state at any date |
| `python/vortice/io/` | readers (TOA5, CSV, Parquet, GHG, TOB) and the sample grid |
| `python/vortice/stages/` | the processing stages, one function each |
| `python/vortice/physics/` | pure physics functions, each citing its paper |
| `python/vortice/engine/` | the period runner, fits, parallel blocks |
| `python/vortice/outputs/`, `exports/` | the tables, the column registry, FLUXNET and BADM |
| `crates/vortice-core/` | Rust kernels (statistics, despiking, lags, detrending) |
| `tests/` | unit, physics and end-to-end tests; `tests/data/` holds small fixtures |
| `debug/` | the validation oracle |

## Validation

Every stage is compared, period by period, with a reference implementation. The
comparison tooling lives in `debug/` (see its README). The reference itself is not
distributed; `tests/data/ci_cs120` holds its results for four periods, which
`tests/test_reference_fixture.py` checks on every run. Changes that can move a
number are also checked on the full scenario set by maintainers.

Two rules matter most:

- **Never loosen a tolerance** to make a comparison pass. A difference is a bug to fix
  or a documented decision.
- **`sequential` numerics are bit-exact and deterministic.** Results never depend on
  the worker count, block size or file order.

## Pull requests

- One topic per pull request, with its tests.
- A bug fix starts with a test that fails without it.
- Every source file starts with an `SPDX-License-Identifier: AGPL-3.0-or-later`
  comment (checked by pre-commit and CI).
- Contributions are licensed under AGPL-3.0-or-later.
