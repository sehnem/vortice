# vortice: rules for contributors and agents

vortice turns raw high-frequency eddy-covariance data into fluxes. It must be
**fast, lightweight and precise**, and it is proven against a reference implementation period by period
and stage by stage.

Read before working:

1. [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md): setup, checks, pre-commit.
2. The design plans, when you have them: `plans/00-master-plan.md` (goals, milestones,
   deviation register, decisions) and the child plan of the part you change. They are
   kept outside the repository (`plans/` is ignored). Work items have IDs (`CFG-3`,
   `SCR-4`); cite them in commits.
3. [`debug/README.md`](debug/README.md) before touching anything numerical.

## Collaboration principles

- **Ask, don't assume.** If intent, architecture or requirements are unclear, ask
  before writing code. No silent assumptions.
- **Simplest thing that works.** No abstraction or flexibility that wasn't asked for.
  The stage graph, the variable registry and the probe hook are the framework. Don't
  add another.
- **Don't touch unrelated code**, even if it could be better. Propose it instead.
- **Flag uncertainty.** Say when you aren't sure. Confident and wrong does the most
  damage.
- **Suggest better approaches** when you see one with longer-lasting value.

## How a change is made

1. Pick a plan item. If the plan is wrong or missing something, fix the plan first.
2. Implement it with its tests (unit, and physics tests for algorithms).
3. Run the quality gate (below).
4. For any change that can move a number: run the oracle on the stage's gating
   scenarios (the validation plan, VAL-5) and include the verdict line
   in the commit or PR.
5. Update the docs that describe it, and the master plan's decisions if a choice was
   settled.

A stage is not done until its oracle stages pass. "The tests pass" is not enough.

## Hard rules

1. **Never loosen a tolerance to make a comparison pass.** A difference is either a
   bug (fix it) or a decision: add it to `debug/known_differences.toml` with its
   reason, and, if deliberate, to the master plan's deviation register.
2. **The reference is the oracle, not the specification.** The physics comes from the papers.
   Every algorithm cites the paper and equation it implements. When the reference and the paper
   disagree, the paper wins and the difference is recorded.
3. **Named, not positional.** Variables are addressed by id and position. Slot
   numbers exist only inside a kernel's argument list.
4. **Physics, not programs.** Code, names, comments and docs describe the physics and
   cite papers. They never imitate another program's behavior, names or file formats.
   The FLUXNET and BADM exports follow community data standards.
5. **Values as recorded.** Never shift a timestamp silently. Never invent a value.
   A removed sample, variable or period always has a reason code. Units are converted
   once, at the input, and the original column names and units are kept for
   provenance.
6. **Deterministic.** Results never depend on the worker count, block size or file
   order. `make determinism` must stay green.
7. **The library never prints and never configures logging.** It emits typed events
   (`vortice.events`). The CLI renders them.
8. **Facts and choices apart.** Anything with a date, and every piece of equipment,
   belongs in the station file. Processing configs hold choices and nothing
   time-dependent. One regular way to write each thing; convenience belongs in tools,
   not in alternative formats.
9. **The prototype stays in its corner.** Plans, docs, code and configs describe
   vortice. The reference implementation is named only where validation needs it
   (`debug/`, parity notes), and its details live in the plans' prototype appendix.
10. **Feature complete.** A plan item is scheduled to a milestone, never "later".
    If a feature is out of scope, the plan says why it doesn't belong in vortice.

## Quality gate

```bash
make check     # ruff format --check, ruff check, ty check, cargo fmt --check,
               # cargo clippy -D warnings, cargo test, pytest, make -C debug test
```

No change is done until it exits 0. CI runs the same checks on every push and pull
request; `pre-commit install` runs the fast ones on every commit. For numerical changes, also:

```bash
make -C debug compare S=<scenario>    # for each gating scenario of the touched stages
```

## Code rules (Python)

- Python ≥ 3.12. Modern types everywhere: `list[str]`, `X | None`, PEP 695 generics.
  No `typing.Optional`/`Union`/`List`/`Dict`.
- **Avoid `Any`.** Use a precise type, a `TypedDict`, a `Protocol`, a pydantic model,
  a `TypeVar`, or an explicit union. `Any` is allowed only at a real boundary with
  unvalidated external data (parsed TOML before validation), narrowed immediately.
- Config: pydantic v2, `frozen=True`, validators for units and ranges, a description
  on every field.
- Data: Polars and NumPy. No pandas. Readers return Polars frames. Never use dtype
  selectors in `LazyFrame.with_columns`: projection pushdown can drop unrelated
  columns. Resolve column names from `collect_schema()` first.
  Combine collects that scan the same frame (Q7).
- Missing values: `NaN` in arrays, `null` in Polars and in output tables. No sentinel
  numbers inside the library. `-9999` exists only in the FLUXNET export.
- Physics functions are pure: inputs in, outputs out, no global state, no I/O.
- Stage functions follow the stage contract: they read and write only the
  `PeriodState` fields they declare.
- Docstrings: one line for internal functions. Public API functions get a full
  docstring (it is the API documentation).
- Dependencies: numpy, polars, pydantic, tomli-w. Anything else needs a plan entry,
  and its license must be compatible with AGPL-3.0-or-later.
- Every source file (Python, Rust) starts with
  `SPDX-License-Identifier: AGPL-3.0-or-later` as a comment.

## Code rules (Rust)

- `vortice-core` is pure Rust: slices in, plain values out, no pyo3 or numpy types.
  `vortice-py` only converts arguments, releases the GIL (`py.allow_threads`) and
  maps errors.
- A panic never crosses the FFI boundary. Kernels return `Result` for bad input.
- `unsafe` only with a comment saying why it is sound, and a test.
- No fast-math style flags or intrinsics that reorder floating-point operations.
- `cargo clippy -D warnings` and `cargo fmt` clean.

## Numerics

- float64 everywhere, unless a measured reason says otherwise.
- **Two numerics modes**, a permanent user setting (plan 06). `sequential` reproduces
  the reference's arithmetic (left-to-right sums, single-pass covariance, per-window
  recomputation, direct lag sums), so the oracle runs tight and any difference is a
  bug. Keep it fast by running independent sums side by side, never by reordering a
  sum. `compensated` holds the accepted deviations (D1, D2, D6, D7, D9), each landed
  separately with its measured effect. The mode is a compile-time kernel parameter.
- **Compute only what is requested** (plan 16, P1). A statistic, covariance pair or
  correlation nobody reads is not computed.
- **No threads inside kernels.** Parallelism is across period blocks only.
- Statistics the oracle compares are computed by the kernels, never by ad hoc NumPy
  reductions (`np.mean`, `np.cov`, `np.std` use other algorithms).
- A threshold decision that flips on an exact floating-point tie is recorded as a
  known difference with its sample index. It is never hidden by a tolerance.

## Comments: what earns one

A comment justifies a choice the code can't express.

- **Keep: numerical-constraint provenance.** Anything that stops a future reader from
  "simplifying" a precision requirement into something faster and wrong: summation
  order, a covariance formula, an exact constant, an order of stages (mixing ratio
  *before* rotation), an N−1 denominator. State the constraint, why it binds, and the
  paper (Vickers & Mahrt 1997, Moncrieff et al. 1997, Kljun et al. 2004, …) or the
  deviation-register ID.
- **Delete: investigation history.** How a bug was found, what an earlier attempt got
  wrong. Commit messages and the plans hold that.
- **Delete: restatement** of what the next line does.

## Tests

- Unit tests for every function with logic. Physics tests (synthetic signals with
  known answers) for every algorithm, naming the paper and equation.
- Never fake data to make a test pass. Tests on real data skip when the data isn't
  present. Small fixtures are committed in `tests/data/`.
- A bug fix starts with a failing test.
- Changing the comparison tooling (`debug/oracle/`) starts with a test in
  `debug/tests/` that fails without the change.

## Docs

- `docs/CONFIGURATION.md` and `docs/STATION.md` are generated from the schemas
  (`make docs`); edit the schema, not the page. Output columns are described by the
  column registry, written with every run as `columns.json`.
- Every example in `docs/GETTING_STARTED.md` is executed by a test.
- The site (`zensical.toml`) is built in CI with `--strict`, which fails on missing pages and anchors.
- Settled choices go in the master plan's decisions with the reason, so they aren't
  re-litigated.

## Adding an instrument model

1. Add a row to the model table (`python/vortice/instruments/*.toml`): path lengths,
   response time, output rate, path type, self-correction flags, diagnostic bit layout,
   cross-wind coefficients. Cite the datasheet or paper for every value.
2. The table loader validates completeness. Add a value-lock test for the new model.
3. Behavior that depends on the model goes in the table if it is a value, and in code
   only if it chooses a different algorithm (for example, a sonic's axis convention
   branch).
4. Users can declare their own models in the station (`[[instrument_models]]`) with the
   same fields. Prefer that to a `generic` model.
