# vortice

Raw high-frequency eddy-covariance data to fluxes: fast, lightweight, precise.

- **A station file** records everything that is and was at a site: the equipment,
  where it is installed, what each data column holds, and every swap, move,
  calibration, harvest, clock correction and known bad interval since.
- **A processing config** holds only the analyst's choices: rotation, time lag,
  detrending, spectral corrections, quality control, outputs.
- **A run** writes Parquet tables, one row per averaging period, with every column's
  unit and description and a record of what was used.

Every processing stage is checked period by period against a reference
implementation, and the sequential numerics are reproducible bit for bit.

Start with [Getting started](GETTING_STARTED.md).

vortice is free software under the GNU Affero General Public License v3.0 or later.
