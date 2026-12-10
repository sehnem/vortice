# Getting started

vortice turns raw high-frequency eddy-covariance records into half-hourly fluxes. You
describe a site once in a **station file** (instruments, positions, columns, and every
change over time) and your processing choices in a **processing config**. A run
writes Parquet tables with one row per averaging period.

This guide installs vortice, runs the bundled example, and shows how to set up your
own site. The full references are [CONFIGURATION.md](CONFIGURATION.md) (processing)
and [STATION.md](STATION.md) (station).

## Install

You need Python 3.12 or later and a Rust toolchain (`rustup`). The extension is built
during the install:

```bash
git clone https://github.com/sehnem/vortice
cd vortice
pip install .            # or: uv pip install .
vortice --version
```

To read Campbell Scientific TOB1/TOB2/TOB3 binaries, also install the `tob` package
(tob-conversor). TOA5, delimited text, LI-COR `.ghg` and Parquet need nothing more.

## Run the example

The repository has two hours of a real open-path site (CSAT3 sonic, LI-7500 and
LI-7700 analyzers, 10 Hz) in `tests/data/ci_cs120`. Copy it and work inside the copy:

```bash
cp -r tests/data/ci_cs120 example
cd example
```

It holds `station.toml`, `processing.toml`, a canopy-height series (`canopy.csv`)
and the raw data in `hf/`. Look at a data file, check the station, then dry-run the
config:

```bash
vortice inspect hf/cs120_2025-01-15.parquet   # format, columns, time span, step
vortice station check station.toml            # every station rule
vortice check processing.toml                 # files, systems, periods, fits
```

Process it:

```bash
vortice run processing.toml -o out
```

```text
5 periods (5 ok, 0 skipped, 0 errors) -> out in 0.4 s
```

`out/` now holds:

| File | What |
|---|---|
| `fluxes.parquet` | one row per period: fluxes (`h`, `le`, `co2_flux`, `tau`, …), their quality flags (`qc_*`, 0 best to 2 worst), random errors, storage, stability, wind, ambient state |
| `periods.parquet` | each period's status (`ok`, `skipped`, `error`), the reason, and what was used (deployment, removed variables, origins of series values) |
| `columns.json` | every column's unit and description |
| `resolved.toml` | the config as run, with every default written out |
| `run.json` | the run's record: versions, inputs, timings |
| `station_*.parquet` | the station's equipment, installations, events, flags and series |

Read the results with any Parquet reader, for example Polars:

```python
import polars as pl

fluxes = pl.read_parquet("out/fluxes.parquet")
print(fluxes.select("period_start", "h", "le", "co2_flux", "qc_co2_flux", "ustar"))
```

To see one period in detail (settings, stages, intermediate results):

```bash
vortice explain processing.toml --period 2025-01-15T12:30
```

## Your own site

### 1. Draft the station file from data

```bash
vortice station new hf/cs120_2025-01-15.parquet -o draft.toml --name MYSITE
```

The draft names every column it recognizes (`u`, `v`, `w`, the sonic temperature,
gases) and marks with `TODO` what the files cannot tell: coordinates, time zones,
when the installation started, gas quantities and units, positions. `vortice station
check draft.toml` lists what is still missing.

### 2. Complete it

A station file has the site, the equipment register, the data streams, and a log.
Each log entry says what happened at a moment; the first is the installation:

```toml
schema_version = 1
kind = "station"

[site]
name = "MYSITE"
latitude_deg = -30.43
longitude_deg = -53.18
altitude_m = 83.0
timezone = "UTC-03:00"

[[equipment]]
id = "csat3-0420"          # one physical unit; the model comes from the model tables
kind = "sonic"
model = "csat3"

[[equipment]]
id = "li7500-0815"
kind = "gas_analyzer"
model = "li7500"

[[streams]]
id = "hf"
format = "parquet"         # or toa5, csv, ghg, tob
paths = ["hf"]
pattern = "*.parquet"
sampling = "10 Hz"
timestamp = { column = "TIMESTAMP", reference = "end", timezone = "UTC-03:00" }

[[log]]
at = 2024-06-01T10:00:00
event = "installation"

[log.positions.sonic]
unit = "csat3-0420"
system = "ec"
height_m = 3.0
north_offset_deg = 90.0
north_reference = "true"

[log.positions.irga]
unit = "li7500-0815"
system = "ec"
height_m = 3.0
separation_m = { north = -0.2, east = -0.3 }

[log.variables]
u = { stream = "hf", column = "u", role = "wind_u", position = "sonic", units = "m s-1" }
v = { stream = "hf", column = "v", role = "wind_v", position = "sonic", units = "m s-1" }
w = { stream = "hf", column = "w", role = "wind_w", position = "sonic", units = "m s-1" }
ts = { stream = "hf", column = "TS", role = "sonic_temperature", position = "sonic", units = "degC" }
co2 = { stream = "hf", column = "CO2", role = "gas", position = "irga", species = "co2", quantity = "molar_density", units = "mmol m-3" }
h2o = { stream = "hf", column = "H2O", role = "gas", position = "irga", species = "h2o", quantity = "molar_density", units = "mmol m-3" }
air_t = { stream = "hf", column = "Temp_LI7500", role = "air_temperature", position = "irga", units = "degC" }
air_p = { stream = "hf", column = "Pressao_LI7500", role = "air_pressure", position = "irga", units = "kPa" }
```

Later entries record what changed, and only that. vortice replays the log to know
the setup of every period:

```toml
[[log]]
at = 2024-09-12T14:00:00
event = "swap"
note = "sonic sent for repair; spare installed 10 cm higher"

[log.positions.sonic]
unit = "csat3-0777"
height_m = 3.1
```

(`csat3-0777` must be in the equipment register too.) Canopy height, calibrations,
analyzer checks, clock corrections, obstacles and known bad intervals go in the same
log; see [STATION.md](STATION.md). A canopy-height series is a CSV of `at,value`
points declared under `series`.

### 3. Write a processing config

Every key has a default, so a config holds only your choices:

```toml
schema_version = 1
kind = "processing"
station = "station.toml"

[processing]
averaging = "30 min"
wpl = "point_by_point"

[processing.rotation]
method = "double"            # or triple, planar_fit

[processing.timelag]
method = "covariance_max"

[processing.detrending]
method = "block_average"     # or linear, running_mean, exponential

[spectral]
high_frequency = "moncrieff_97"

[qc]
scheme = "mauder_foken_04"

[output]
path = "out"
tables = ["statistics", "qc_tests"]
```

Check and run it as for the example. `vortice fmt station.toml processing.toml`
rewrites both files in canonical layout; `vortice schema processing` prints the JSON
Schema for editors.

## From Python

The same steps as the command line, plus events and cancellation:

```python
from datetime import datetime

import vortice

cfg = vortice.load("processing.toml")
report = vortice.check(cfg)
print(report.ok, report.periods)

window = vortice.Periods(start=datetime(2025, 1, 15, 12, 0), end=datetime(2025, 1, 15, 13, 30))
result = vortice.run(cfg, periods=window)   # in memory; pass output= to write files
print(result.summary)
print(result.tables["fluxes"].select("period_start", "h", "le"))
```

`vortice.run(..., workers=8)` processes blocks of periods in parallel with identical
results; `on_event=` receives progress events; `vortice.explain(cfg, period)` returns
what `vortice explain` prints.
`vortice.inspect(path)` and `vortice.read_facts(path)` describe a data file, and
`vortice.read_file(path)` returns its records as vortice reads them.

For a verified, optimized copy, use
`vortice.convert_file(path, output_folder, timezone="America/Sao_Paulo")`.
It writes daily Zstandard Parquet and verifies every value and type by reading it
back. Original column names, units, source SHA-256, decoder versions and the
recorded clock's timezone are retained as metadata. No timestamp is shifted.
Repeated conversion verifies and reuses existing copies. A strict read refuses
malformed text records rather than producing a partial copy.
`vortice.file_tables(path)` includes an archive's optional `"biomet"` table;
`read_file`, `inspect`, `read_facts` and `convert_file` accept `table="biomet"`.
Configuration tools add reviewed streams with `StationFile.add_streams(streams)`;
this preserves site information, equipment, log entries and comments.
Use `StationFile.update_stream(stream)` to replace an existing base reader
definition while retaining its id and the station's other fields and comments.
`vortice.preview_stream(path, stream)` samples the first 20 records with those
settings and returns parsed values, raw text where available and per-record/column
findings. It never certifies unsampled records. `read_file` and `inspect` accept
`stream=stream` to use the same settings for complete reads.

For complete configuration forms, `StationFile.update(station)` accepts a validated
station definition and retains unchanged TOML and comments. It checks instrument
models, units and nonempty log replay before writing. An empty log is permitted
while configuring a new site; processing checks still require an installation.
`vortice.processing.load(path)` returns a `ProcessingFile`; its `update(processing)`
and `write(path)` methods preserve comments when changing processing choices.
Load the written variant with `vortice.load` to check references against the station.
`vortice.schema("station")["x-catalogs"]` supplies supported unit spellings by
dimension, gas-density/fraction units, species and role dimensions for selectors.
These catalogs describe choices; they never infer a source column's unit.

With the current tob-conversor checkout, TOB previews and conversion use bounded
Polars batches. TOB inspection computes the same range, count and sorted modal
step as an eager read, spilling timestamp runs to disk when their recorded order
is not monotone. Conversion can stop between batches/partitions using `cancel=`.
Older optional tob packages keep the eager inspection/conversion paths; bounded
TOB previews require tob-conversor's Polars batch API.

## Before and after a run

- **Fits.** Planar-fit rotation, time-lag optimization and the in-situ spectral
  methods need a pass over many periods first. `vortice run` does it when the config
  asks for it; `vortice fit planar processing.toml -o planar.toml` runs it alone, and
  `[processing.rotation.planar_fit] file = "planar.toml"` lets several runs share it
  (a fit is refused when the settings that shaped it differ from the run's).
- **Exports.** `vortice export wide out` writes one wide table; `vortice export
  fluxnet out --site-id XX-Abc` writes FLUXNET-style CSV; `vortice export badm
  station.toml --site-id XX-Abc` writes the site metadata (BADM).
- **Large runs.** `vortice run ... -j 8` uses eight processes; `--resume` continues an
  interrupted run into the same output; `--start`/`--end` select periods.

## Where to go next

Editors can obtain unit options from `vortice.schema("station")["x-catalogs"]`:
`role_dimensions` and `units` describe supported conversions, with gas choices
split by `gas_units` quantity. `role_units` describes expected scales for roles
that pass values through without conversion. An empty list leaves the source's
unit unrestricted (for example, instrument diagnostics or custom variables).
These catalogs never infer a source unit or change a recorded value.

- [CONFIGURATION.md](CONFIGURATION.md): every processing option and its default.
- [STATION.md](STATION.md): every station field.
- [DESPIKING.md](DESPIKING.md): choosing a despiking method.
- `vortice <command> --help` for each command.

### Updating a cumulative output

The Python API accepts an optional `reuse` folder in `vortice.run`. Keep this
folder across executions with the same scientific configuration. Vortice reuses
complete blocks only when their settings, period membership and source dependencies
match, then assembles the whole output and repeats cross-period finalization.
Input changes are identified by file size and modification time. The previous
period used to seed storage is included in each block's dependencies. Fitted
methods, signal-strength drift, profiles and non-EC inputs conservatively widen
invalidation. Changing settings invalidates every block. Period-error blocks are
retried. This is independent of `resume`, which continues one interrupted execution
with its original inputs and period set. A caller publishing a current station
output should retain its previous revision until the new output finishes without
cancellation or period errors.
