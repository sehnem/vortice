# vortice

Raw high-frequency eddy-covariance data to fluxes: **fast, lightweight, precise**.

A **station file** records everything that is and was at a site (equipment,
positions, columns, and every swap, move, calibration and harvest); a **processing
config** holds only the analyst's choices. A run writes Parquet tables with one row
per averaging period. Every stage is checked period by period against a reference
implementation.

```bash
pip install .                       # Python ≥ 3.12 and a Rust toolchain
cp -r tests/data/ci_cs120 example && cd example
vortice check processing.toml
vortice run processing.toml -o out  # out/fluxes.parquet, out/periods.parquet, …
```

```python
import vortice

cfg = vortice.load("processing.toml")
result = vortice.run(cfg)
print(result.tables["fluxes"].select("period_start", "h", "le", "co2_flux"))
```

## Documentation

- [Getting started](docs/GETTING_STARTED.md): install, the example, your own site, the
  Python API.
- [Configuration reference](docs/CONFIGURATION.md) and
  [station reference](docs/STATION.md), generated from the schemas.
- [Contributing](docs/CONTRIBUTING.md): development setup, checks, the validation oracle.

## License

GNU Affero General Public License v3.0 or later; see [LICENSE](LICENSE).
