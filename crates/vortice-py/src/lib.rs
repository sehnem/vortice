// SPDX-License-Identifier: AGPL-3.0-or-later
//! Python bindings for `vortice-core`: argument conversion, GIL release, error mapping.
//! No computation happens here.

use numpy::PyReadonlyArray1;
use numpy::{PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vortice_core::despike::{Windows, despike_all, despike_user_all};
use vortice_core::tests_vm97::{self as vm97, Geometry, Scaling};
use vortice_core::{aoa, detrend, random_error, rotation, stats, timelag, wind};

type F64Array<'py> = Bound<'py, PyArray1<f64>>;
type U64Array<'py> = Bound<'py, PyArray1<u64>>;

/// Rows of a C-contiguous `(n_vars, n_samples)` array as column slices.
fn columns<'a>(data: &'a PyReadonlyArray2<'_, f64>) -> PyResult<Vec<&'a [f64]>> {
    let shape = data.shape();
    let (m, n) = (shape[0], shape[1]);
    let flat = data
        .as_slice()
        .map_err(|_| PyValueError::new_err("data must be a C-contiguous float64 array"))?;
    Ok((0..m).map(|j| &flat[j * n..(j + 1) * n]).collect())
}

/// Means, variances, skewness and kurtosis of each row of `data` (variables × samples).
#[pyfunction]
#[pyo3(signature = (data, center=true, compensated=false))]
#[allow(clippy::type_complexity)]
fn moments<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    center: bool,
    compensated: bool,
) -> PyResult<(
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let cols = columns(&data)?;
    let m = py.detach(|| {
        if compensated {
            stats::moments_compensated(&cols, center)
        } else {
            stats::moments(&cols, center)
        }
    });
    let n: Vec<u64> = m.n.iter().map(|&x| x as u64).collect();
    Ok((
        n.to_pyarray(py),
        m.mean.to_pyarray(py),
        m.variance.to_pyarray(py),
        m.skewness.to_pyarray(py),
        m.kurtosis.to_pyarray(py),
    ))
}

/// Covariances of the given `(i, j)` row pairs; returns `(cov, n)` per pair.
/// `compensated`: two-pass with blocked sums (D1, D2).
#[pyfunction]
#[pyo3(signature = (data, pairs, compensated=false))]
fn covariances<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    pairs: Vec<(usize, usize)>,
    compensated: bool,
) -> PyResult<(F64Array<'py>, U64Array<'py>)> {
    let cols = columns(&data)?;
    if pairs
        .iter()
        .any(|&(i, j)| i >= cols.len() || j >= cols.len())
    {
        return Err(PyValueError::new_err("pair index out of range"));
    }
    if compensated {
        let out: Vec<(f64, usize)> = py.detach(|| {
            pairs
                .iter()
                .map(|&(i, j)| stats::covariance_compensated(cols[i], cols[j]))
                .collect()
        });
        let cov: Vec<f64> = out.iter().map(|o| o.0).collect();
        let n: Vec<u64> = out.iter().map(|o| o.1 as u64).collect();
        return Ok((cov.to_pyarray(py), n.to_pyarray(py)));
    }
    let sums = py.detach(|| stats::pair_sums_many(&cols, &pairs));
    let cov: Vec<f64> = sums.iter().map(|s| s.covariance()).collect();
    let n: Vec<u64> = sums.iter().map(|s| s.n as u64).collect();
    Ok((cov.to_pyarray(py), n.to_pyarray(py)))
}

/// Quantiles of each row; returns `(n_vars, len(qs))`.
#[pyfunction]
fn quantiles<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    qs: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cols = columns(&data)?;
    let rows: Vec<Vec<f64>> = py.detach(|| cols.iter().map(|c| stats::quantiles(c, &qs)).collect());
    PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Circular mean and standard deviation (Yamartino 1984) of directions in degrees.
/// `compensated`: the exact Yamartino coefficient (D3).
#[pyfunction]
#[pyo3(signature = (directions, compensated=false))]
fn direction_stats(
    py: Python<'_>,
    directions: PyReadonlyArray1<'_, f64>,
    compensated: bool,
) -> PyResult<(f64, f64)> {
    let d = directions
        .as_slice()
        .map_err(|_| PyValueError::new_err("directions must be contiguous"))?;
    Ok(py.detach(|| wind::direction_stats(d, wind::yamartino_b(compensated))))
}

fn rows_of(data: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<Vec<f64>>> {
    Ok(columns(data)?.into_iter().map(<[f64]>::to_vec).collect())
}

fn to_2d<'py>(py: Python<'py>, rows: &[Vec<f64>]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    PyArray2::from_vec2(py, rows).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Vickers & Mahrt (1997) despiking of each row; returns `(data, spikes, samples, passes)`.
/// `compensated`: window statistics from block aggregates (D6).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (data, limits, window, step, max_run, replace, max_passes, lim_step, compensated=false))]
fn despike<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    limits: Vec<f64>,
    window: usize,
    step: usize,
    max_run: usize,
    replace: bool,
    max_passes: u32,
    lim_step: f64,
    compensated: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, U64Array<'py>, U64Array<'py>, u32)> {
    let cols = rows_of(&data)?;
    if limits.len() != cols.len() {
        return Err(PyValueError::new_err("one limit per row"));
    }
    if window == 0 || step == 0 {
        return Err(PyValueError::new_err("window and step must be positive"));
    }
    let w = Windows { len: window, step };
    let d = py.detach(|| {
        despike_all(
            cols,
            &limits,
            w,
            max_run,
            replace,
            max_passes,
            lim_step,
            compensated,
        )
    });
    Ok((
        to_2d(py, &d.data)?,
        d.spikes.to_pyarray(py),
        d.samples.to_pyarray(py),
        d.passes,
    ))
}

/// User-variable despiking of each row (one shared limit, always replacing).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn despike_user<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    limit: f64,
    window: usize,
    step: usize,
    max_run: usize,
    max_passes: u32,
    lim_step: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cols = rows_of(&data)?;
    if window == 0 || step == 0 {
        return Err(PyValueError::new_err("window and step must be positive"));
    }
    let w = Windows { len: window, step };
    let out = py.detach(|| despike_user_all(cols, limit, w, max_run, max_passes, lim_step));
    to_2d(py, &out)
}

fn slice1<'a>(a: &'a PyReadonlyArray1<'_, f64>) -> PyResult<&'a [f64]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err("array must be contiguous"))
}

/// Amplitude-resolution and dropout totals `(empty_bins, extreme, central)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn amp_res_dropouts(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    len: usize,
    step: usize,
    count: usize,
    range_sd: f64,
    bins: usize,
    thresh_dw: f64,
    thresh_up: f64,
) -> PyResult<(i64, i64, i64)> {
    let x = slice1(&x)?;
    if len < 2 || bins == 0 || (count > 0 && step * (count - 1) + len > x.len()) {
        return Err(PyValueError::new_err("bad window geometry"));
    }
    let g = Geometry { len, step, count };
    Ok(py.detach(|| vm97::amp_res_dropouts(x, g, range_sd, bins, thresh_dw, thresh_up)))
}

/// Linear detrend of each row in chunks of `chunk` samples.
#[pyfunction]
fn linear_detrend<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    chunk: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cols = columns(&data)?;
    if chunk == 0 {
        return Err(PyValueError::new_err("chunk must be positive"));
    }
    let out: Vec<Vec<f64>> = py.detach(|| {
        cols.iter()
            .map(|c| vm97::linear_detrend(c, chunk))
            .collect()
    });
    to_2d(py, &out)
}

/// Angle-of-attack calibration of the (u, v, w) rows: "nakai_06" or "nakai_12";
/// `unboost` takes the WindMaster gain off w first (2012 only).
#[pyfunction]
fn angle_of_attack<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    method: &str,
    unboost: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cols = columns(&data)?;
    if cols.len() != 3 {
        return Err(PyValueError::new_err("data must be (3, n): u, v, w"));
    }
    let f: fn(f64, f64, f64) -> (f64, f64, f64) = match method {
        "nakai_06" => aoa::nakai_06,
        "nakai_12" => aoa::nakai_12,
        _ => return Err(PyValueError::new_err(format!("unknown method {method:?}"))),
    };
    let out = py.detach(|| {
        let n = cols[0].len();
        let mut out = vec![vec![f64::NAN; n]; 3];
        for i in 0..n {
            let w = if unboost {
                aoa::w_unboost(cols[2][i])
            } else {
                cols[2][i]
            };
            let (u, v, w) = f(cols[0][i], cols[1][i], w);
            out[0][i] = u;
            out[1][i] = v;
            out[2][i] = w;
        }
        out
    });
    to_2d(py, &out)
}

/// The WindMaster gain on w.
#[pyfunction]
fn w_boost<'py>(py: Python<'py>, w: PyReadonlyArray1<'py, f64>) -> PyResult<F64Array<'py>> {
    let w = slice1(&w)?;
    let out: Vec<f64> = w.iter().map(|&x| aoa::w_boost(x)).collect();
    Ok(out.to_pyarray(py))
}

/// Running-mean detrend of each row over `window` samples.
#[pyfunction]
fn running_mean_detrend<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    window: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cols = columns(&data)?;
    if window == 0 {
        return Err(PyValueError::new_err("window must be positive"));
    }
    let out: Vec<Vec<f64>> = py.detach(|| {
        cols.iter()
            .map(|c| detrend::running_mean(c, window))
            .collect()
    });
    to_2d(py, &out)
}

/// Exponentially weighted detrend of each row, `b = exp(−Δt/τ)`.
#[pyfunction]
fn exponential_detrend<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    window: usize,
    b: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cols = columns(&data)?;
    if window == 0 {
        return Err(PyValueError::new_err("window must be positive"));
    }
    let out: Vec<Vec<f64>> = py.detach(|| {
        cols.iter()
            .map(|c| detrend::exponential(c, window, b))
            .collect()
    });
    to_2d(py, &out)
}

/// Per row: N−1 standard deviation about the corrected mean, then skewness and
/// kurtosis of the row as fluctuations about zero.
#[pyfunction]
fn fluctuation_moments<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
) -> PyResult<(F64Array<'py>, F64Array<'py>, F64Array<'py>)> {
    let cols = columns(&data)?;
    let r: Vec<(f64, f64, f64)> = py.detach(|| {
        cols.iter()
            .map(|c| {
                let sd = vm97::stdev_about(c, vm97::mean_corrected(c));
                let (sk, ku) = vm97::skewness_kurtosis(c, sd);
                (sd, sk, ku)
            })
            .collect()
    });
    let sd: Vec<f64> = r.iter().map(|t| t.0).collect();
    let sk: Vec<f64> = r.iter().map(|t| t.1).collect();
    let ku: Vec<f64> = r.iter().map(|t| t.2).collect();
    Ok((sd.to_pyarray(py), sk.to_pyarray(py), ku.to_pyarray(py)))
}

/// Haar discontinuity flags `(hard, soft)`; `scaling` is "none", "water" or "trace".
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn discontinuities(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    len: usize,
    scaling: &str,
    molar_volume: f64,
    hard_mean: f64,
    soft_mean: f64,
    hard_var: f64,
    soft_var: f64,
) -> PyResult<(bool, bool)> {
    let x = slice1(&x)?;
    let conv = match scaling {
        "none" => Scaling::None,
        "water" => Scaling::Water(molar_volume),
        "trace" => Scaling::Trace(molar_volume),
        _ => {
            return Err(PyValueError::new_err(
                "scaling must be none, water or trace",
            ));
        }
    };
    if len < 2 || len > x.len() {
        return Err(PyValueError::new_err("bad window length"));
    }
    Ok(py.detach(|| vm97::discontinuities(x, len, conv, hard_mean, soft_mean, hard_var, soft_var)))
}

/// Rotate rows 0, 1, 2 (u, v, w) of `data` by the row-major 3×3 matrix `r`.
#[pyfunction]
fn rotate<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    r: [f64; 9],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut rows = rows_of(&data)?;
    if rows.len() != 3 {
        return Err(PyValueError::new_err(
            "rotate needs exactly the u, v, w rows",
        ));
    }
    py.detach(|| {
        let (u, rest) = rows.split_at_mut(1);
        let (v, w) = rest.split_at_mut(1);
        rotation::rotate(&mut u[0], &mut v[0], &mut w[0], &r);
    });
    to_2d(py, &rows)
}

/// Residual-corrected mean of each row.
#[pyfunction]
fn means<'py>(py: Python<'py>, data: PyReadonlyArray2<'py, f64>) -> PyResult<F64Array<'py>> {
    let cols = columns(&data)?;
    let m: Vec<f64> = py.detach(|| cols.iter().map(|c| vm97::mean_corrected(c)).collect());
    Ok(m.to_pyarray(py))
}

/// Lag (samples) in `[lo, hi]` of maximum absolute covariance of `y` against `x`.
#[pyfunction]
fn max_covariance_lag(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    lo: i64,
    hi: i64,
    stochastic: bool,
) -> PyResult<i64> {
    let (x, y) = (slice1(&x)?, slice1(&y)?);
    if x.len() != y.len() {
        return Err(PyValueError::new_err("x and y must have the same length"));
    }
    Ok(py.detach(|| timelag::max_covariance_lag(x, y, lo, hi, stochastic)))
}

/// Normalized cross-correlation of `w` and `x` at lags 0..=max_lag; with
/// `stop_below`, only until the first lag that is NaN or below it.
#[pyfunction]
#[pyo3(signature = (w, x, max_lag, stop_below=None))]
fn cross_correlation<'py>(
    py: Python<'py>,
    w: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    max_lag: usize,
    stop_below: Option<f64>,
) -> PyResult<F64Array<'py>> {
    let (w, x) = (slice1(&w)?, slice1(&x)?);
    let s = py.detach(|| random_error::cross_correlation(w, x, max_lag, stop_below));
    Ok(s.to_pyarray(py))
}

/// Finkelstein & Sims (2001) variance sum and skipped lags.
#[pyfunction]
fn finkelstein_sims(
    py: Python<'_>,
    w: PyReadonlyArray1<'_, f64>,
    x: PyReadonlyArray1<'_, f64>,
    m: usize,
) -> PyResult<(f64, usize)> {
    let (w, x) = (slice1(&w)?, slice1(&x)?);
    Ok(py.detach(|| random_error::finkelstein_sims(w, x, m)))
}

/// [`finkelstein_sims`] of each row of `xs` against `w`, with lags `ms` per row.
#[pyfunction]
fn finkelstein_sims_many(
    py: Python<'_>,
    w: PyReadonlyArray1<'_, f64>,
    xs: PyReadonlyArray2<'_, f64>,
    ms: Vec<usize>,
) -> PyResult<Vec<(f64, usize)>> {
    let w = slice1(&w)?;
    let xs = columns(&xs)?;
    if xs.len() != ms.len() || xs.iter().any(|x| x.len() != w.len()) {
        return Err(PyValueError::new_err("one m per row, rows as long as w"));
    }
    Ok(py.detach(|| random_error::finkelstein_sims_many(w, &xs, &ms)))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(moments, m)?)?;
    m.add_function(wrap_pyfunction!(covariances, m)?)?;
    m.add_function(wrap_pyfunction!(quantiles, m)?)?;
    m.add_function(wrap_pyfunction!(direction_stats, m)?)?;
    m.add_function(wrap_pyfunction!(despike, m)?)?;
    m.add_function(wrap_pyfunction!(despike_user, m)?)?;
    m.add_function(wrap_pyfunction!(amp_res_dropouts, m)?)?;
    m.add_function(wrap_pyfunction!(linear_detrend, m)?)?;
    m.add_function(wrap_pyfunction!(running_mean_detrend, m)?)?;
    m.add_function(wrap_pyfunction!(angle_of_attack, m)?)?;
    m.add_function(wrap_pyfunction!(w_boost, m)?)?;
    m.add_function(wrap_pyfunction!(exponential_detrend, m)?)?;
    m.add_function(wrap_pyfunction!(fluctuation_moments, m)?)?;
    m.add_function(wrap_pyfunction!(discontinuities, m)?)?;
    m.add_function(wrap_pyfunction!(rotate, m)?)?;
    m.add_function(wrap_pyfunction!(means, m)?)?;
    m.add_function(wrap_pyfunction!(max_covariance_lag, m)?)?;
    m.add_function(wrap_pyfunction!(cross_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(finkelstein_sims, m)?)?;
    m.add_function(wrap_pyfunction!(finkelstein_sims_many, m)?)?;
    Ok(())
}
