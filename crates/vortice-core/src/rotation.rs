// SPDX-License-Identifier: AGPL-3.0-or-later
//! Coordinate rotation of the wind components (Wilczak et al. 2001).

/// `R · (u, v, w)` for every sample where all three are valid; others unchanged. Each
/// component is `r0·u + r1·v + r2·w`, summed left to right without fused multiply-add.
pub fn rotate(u: &mut [f64], v: &mut [f64], w: &mut [f64], r: &[f64; 9]) {
    for ((a, b), c) in u.iter_mut().zip(v.iter_mut()).zip(w.iter_mut()) {
        let (x, y, z) = (*a, *b, *c);
        if x.is_nan() || y.is_nan() || z.is_nan() {
            continue;
        }
        *a = r[0] * x + r[1] * y + r[2] * z;
        *b = r[3] * x + r[4] * y + r[5] * z;
        *c = r[6] * x + r[7] * y + r[8] * z;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_leaves_samples_and_skips_missing() {
        let (mut u, mut v, mut w) = (vec![1.0, f64::NAN], vec![2.0, 1.0], vec![3.0, 1.0]);
        rotate(
            &mut u,
            &mut v,
            &mut w,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        );
        assert_eq!((u[0], v[0], w[0]), (1.0, 2.0, 3.0));
        assert!(u[1].is_nan() && v[1] == 1.0);
    }
}
