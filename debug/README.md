# debug/: proving vortice against the prototype

The prototype is the oracle. vortice is correct when, on the same data and the same
settings, every intermediate quantity of every period agrees with the prototype's within a stated
tolerance, or differs for a reason written down in `known_differences.toml`.

Comparing only the final table says *that* something is wrong. Comparing every stage
says *where*: the first stage that disagrees is where to look. So both sides write the
same **checkpoint store**, and `oracle.compare` diffs two stores stage by stage.

Everything here runs with **the prototype's interpreter** (`../../vortice-prototype/.venv/bin/python`), which
has polars, numpy and the prototype itself. Run from this directory.

```bash
make test                          # the tooling's own tests (no data needed)
make scenarios                     # list scenarios
make capture S=cs120_day J=8       # The prototype reference -> stores/ref/cs120_day
make determinism S=cs120_day       # The prototype with 1 and with 8 workers must agree exactly
make compare S=cs120_day           # stores/ref/S vs stores/cand/S -> reports/S.md
make show S=cs120_day P=2025-01-15T12:00 STAGE=flux_l3
```

## Layout

| Path | What |
|---|---|
| `oracle/checkpoint.py` | the store format; polars only, so vortice can write stores without the prototype |
| `oracle/names.py` | the shared vocabulary: stage names and order, variable names |
| `oracle/ref_capture.py` | runs the prototype and writes a store (wraps the prototype stage functions; never edits the prototype) |
| `oracle/compare.py` | diffs two stores: status, first divergent stage, per-stage summary, worst quantities, per-sample arrays |
| `oracle/show.py` | prints one period of a store, optionally beside another |
| `oracle/scenario.py` | named scenarios = base config + overrides + period window |
| `scenarios/index.toml` | the scenario list |
| `scenarios/configs/` | base the prototype configs (paths relative to this directory) |
| `tolerances.toml` | pass criteria per stage/quantity |
| `known_differences.toml` | accepted differences, each with a reason and the plan item that owns it |
| `stores/`, `reports/`, `scenarios/generated/` | outputs; gitignored |

## The checkpoint store

```
manifest.json      writer, commit (and whether the tree was dirty), config + hash, window
periods.parquet    period_start, status (ok|skipped|error), error, n_raw_records, used_records
scalars.parquet    period_start, stage, quantity, value          (long format, float64)
series/<YYYYMMDDHHMM>/<stage>.parquet   per-sample arrays (with --series)
outputs/full_output.parquet             the prototype's final table, plus period_start
fits/scalars.parquet                    pre-pass results (planar fit, lag windows, spectra)
```

**Quantities** are `<field>.<variable>` (`mean.co2`), `<field>.<a>.<b>` for pairs
(`cov.w.ts`), or a bare field (`ustar`). Variables are the config's variable ids;
the prototype's fixed slots are emitted under the role names in `names.REF_VARIABLES`, and a
scenario config translated for vortice keeps those ids, so no name mapping is needed.

**Stages**, in processing order (`names.STAGES`): `biomet`, `raw_stats`, `diagnostics`,
`screening`, `pre_rotation_stats`, `rotation`, `rotated_stats`, `timelag`,
`aligned_stats`, `fluctuation_stats`, `random_uncertainty`, `spectral_factors`,
`flux_l0`..`flux_l3`, `ambient`, `air_density`, `qc`, `footprint`, `storage`,
`user_variables`. **Series stages**: `converted`, `screened`, `rotated`, `aligned`,
`fluctuations`.

The prototype reports `ambient` and `air_density` only in their final state (after the flux
levels), so they sit late in the order even though parts are computed earlier.

**What vortice must do**: its engine exposes a probe hook after each stage
(the validation plan, VAL-2). The probe writes exactly this format,
with the same stage names. Quantities vortice has and the prototype doesn't are reported as
`only_cand` and never fail; a variable the prototype carries as NaN in an unused slot and
vortice doesn't emit is agreement.

## Diagnosing a divergence

1. `make compare S=...`. Read *period status differences* first: a period one side
   skipped and the other processed makes every later comparison for it meaningless.
2. Read *first divergent stage per period*. Take the most frequent stage.
3. `make show S=... P=<example_period> STAGE=<that stage>` to see the values side by side.
4. If the stage works on samples, capture that period's arrays on both sides
   (`--series`) and run `python -m oracle.compare REF CAND --series <period>`: it gives
   the first sample index that differs, per column and per series stage.
5. Decide which side is right **from the physics and the papers**, not from which
   side is older. If the prototype is right, fix vortice. If vortice is right (or the
   difference is a floating-point tie neither side gets "right"), add an entry to
   `known_differences.toml` with the reason, and to the deviation register in
   `plans/00-master-plan.md`.
6. Never loosen `tolerances.toml` to make a run pass. A tolerance changes only with a
   note naming the measured difference that justifies it.

## Ground rules

- The prototype is captured only under its default physics. `ref_capture` refuses a
  config that turns on its bug-reproduction settings.
- A store records the prototype commit and whether the tree was dirty. A reference made from
  a dirty tree is for exploring, not for accepting a stage.
- Results must not depend on the worker count: `make determinism` on both sides. The
  capture runs contiguous blocks per worker, each seeded with the period before it so
  the storage term of its first period is computed exactly as in a sequential run.
- The tooling has tests (`make test`). A comparison tool that cannot fail is worse than
  none: when you change `compare.py`, add the failing case first.
