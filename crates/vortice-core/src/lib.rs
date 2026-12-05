// SPDX-License-Identifier: AGPL-3.0-or-later
//! vortice compute kernels. Pure Rust: slices in, plain values out. No Python types;
//! the `vortice-py` crate converts arguments and releases the GIL.

pub mod aoa;
pub mod despike;
pub mod detrend;
pub mod lanes;
pub mod random_error;
pub mod rotation;
pub mod stats;
pub mod tests_vm97;
pub mod timelag;
pub mod wind;
