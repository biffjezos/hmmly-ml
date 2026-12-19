//! The decode-step product: one row times a transposed weight.
//!
//! This is the one place the crate does NOT keep the single-accumulator,
//! ascending-`k` order of `matmul_f32`. A row against a weight stored
//! `[cols, inner]` has no contiguous lane across the columns, so the bit-exact
//! kernel is bound by one scalar chain per output. Here the lanes run across
//! `k` instead, in a fixed, documented order, which the vector units can use.
//! The result is deterministic (the same bits on every platform; no fused
//! multiply-add) but it is not the bits of `matmul_f32`.
//!
//! Debt D-04: this pair (`matvec_t_f32` here, `linear_fwd_decode` in
//! `hmmly-ml-llm-ops`) is a second kernel for one operation, the only
//! exception to "one public way per operation" and to the bit-for-bit rule.
//! It is confined to the pair: `matmul_f32`, its blocked kernel, `linear_fwd`
//! and `linear_bwd` stay bit-for-bit, and training and prefill call
//! `linear_fwd` only. Removal trigger: the SIMD request either deletes the pair
//! (one row becomes as fast through `matmul_f32` with its order kept) or
//! re-justifies it with a measurement in that request; no later request may
//! carry it without one of the two.

use crate::{OpError, zeroed_f32};

/// Number of partial sums per output.
const LANES: usize = 8;
/// Outputs computed together, so several vector chains are in flight.
const GROUP: usize = 4;

/// The shape of [`matvec_t_f32`]: `y[cols] = x[inner] * w[cols, inner]^T`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatvecShape {
    /// Length of `x` and of every row of `w`.
    pub inner: usize,
    /// Number of outputs, rows of `w`.
    pub cols: usize,
}

/// `y[c] = sum_k x[k] * w[c * inner + k]` for one row `x` and a weight stored
/// `[cols, inner]` (the layout `matmul_f32` calls `Transpose::Yes`).
///
/// The order of the sum is fixed. Output `c` has 8 partial sums;
/// lane `j` adds the products for `k = j, j + 8, j + 16, ...` in ascending
/// order (the tail of `inner` past the last multiple of 8 goes to lanes
/// `0, 1, ...` in turn), then the lanes are combined as
/// `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`. No fused multiply-add.
///
/// Against `matmul_f32` (one accumulator, ascending `k`) each element differs
/// by at most `2 * inner * f32::EPSILON * sum_k |x[k] * w[c * inner + k]|`
/// (for finite inputs; both orders are within `inner * f32::EPSILON` of the
/// exact sum, scaled by the same sum of absolute products). It is NOT equal
/// bit for bit: use it only where that is acceptable, such as the decode step,
/// and keep `matmul_f32` where results must match a full pass exactly.
///
/// # Errors
/// [`OpError::ShapeMismatch`] if a slice does not match `shape`;
/// [`OpError::Overflow`] if `inner * cols` overflows;
/// [`OpError::Allocation`] if the output cannot be allocated.
pub fn matvec_t_f32(x: &[f32], w: &[f32], shape: MatvecShape) -> Result<Vec<f32>, OpError> {
    let MatvecShape { inner, cols } = shape;
    let w_len = inner.checked_mul(cols).ok_or(OpError::Overflow)?;
    if x.len() != inner || w.len() != w_len {
        return Err(OpError::ShapeMismatch);
    }
    let mut out = zeroed_f32(cols)?;
    if inner == 0 {
        return Ok(out);
    }
    let mut groups = out.chunks_exact_mut(GROUP);
    let mut rows = w.chunks_exact(inner * GROUP);
    for (y, block) in (&mut groups).zip(&mut rows) {
        let columns: [&[f32]; GROUP] = std::array::from_fn(|c| &block[c * inner..(c + 1) * inner]);
        for (value, lanes) in y.iter_mut().zip(lane_sums(x, columns)) {
            *value = combine(lanes);
        }
    }
    for (value, row) in groups
        .into_remainder()
        .iter_mut()
        .zip(rows.remainder().chunks_exact(inner))
    {
        let [lanes] = lane_sums(x, [row]);
        *value = combine(lanes);
    }
    Ok(out)
}

/// The lane partial sums of `N` columns against `x`.
fn lane_sums<const N: usize>(x: &[f32], columns: [&[f32]; N]) -> [[f32; LANES]; N] {
    let mut acc = [[0.0f32; LANES]; N];
    let (x_chunks, x_tail) = x.as_chunks::<LANES>();
    let chunks: [&[[f32; LANES]]; N] = std::array::from_fn(|c| columns[c].as_chunks::<LANES>().0);
    for (i, x_lane) in x_chunks.iter().enumerate() {
        for (sums, column) in acc.iter_mut().zip(&chunks) {
            for ((sum, &x_value), &w_value) in sums.iter_mut().zip(x_lane).zip(&column[i]) {
                *sum += x_value * w_value;
            }
        }
    }
    let tail_at = x_chunks.len() * LANES;
    for (sums, column) in acc.iter_mut().zip(&columns) {
        for ((sum, &x_value), &w_value) in sums.iter_mut().zip(x_tail).zip(&column[tail_at..]) {
            *sum += x_value * w_value;
        }
    }
    acc
}

/// The fixed combination order of the lanes.
fn combine(l: [f32; LANES]) -> f32 {
    ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MatmulShape, Transpose, matmul_f32};

    /// The documented order, written out one element at a time.
    fn oracle(x: &[f32], w: &[f32], shape: MatvecShape) -> Vec<f32> {
        (0..shape.cols)
            .map(|c| {
                let mut lanes = [0.0f32; LANES];
                for (k, &x_value) in x.iter().enumerate() {
                    lanes[k % LANES] += x_value * w[c * shape.inner + k];
                }
                combine(lanes)
            })
            .collect()
    }

    fn mixed(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = f32::from(u16::try_from(state >> 16).unwrap()) / 65_536.0 - 0.5;
                let scale = f32::from(u8::try_from((state >> 8) & 3).unwrap()) * 8.0 + 0.25;
                unit * scale
            })
            .collect()
    }

    fn same_bits(want: &[f32], got: &[f32]) -> bool {
        want.len() == got.len()
            && want
                .iter()
                .zip(got)
                .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
    }

    #[test]
    fn equals_the_documented_order_bit_for_bit() {
        // `inner` around the lane count (tail 0..7), `cols` around the group.
        for inner in [1, 2, 7, 8, 9, 15, 16, 17, 31, 40] {
            for cols in [1, 2, 3, 4, 5, 7, 8, 9] {
                let shape = MatvecShape { inner, cols };
                let x = mixed(inner, 5 + u32::try_from(inner).unwrap());
                let w = mixed(inner * cols, 9 + u32::try_from(inner * cols).unwrap());
                let got = matvec_t_f32(&x, &w, shape).unwrap();
                assert!(same_bits(&oracle(&x, &w, shape), &got), "{inner}x{cols}");
            }
        }
    }

    #[test]
    fn stays_within_the_stated_bound_of_the_exact_product() {
        for (inner, cols) in [(768, 33), (257, 5), (1000, 2), (9, 9)] {
            let shape = MatvecShape { inner, cols };
            let x = mixed(inner, 21);
            let w = mixed(inner * cols, 22);
            let fast = matvec_t_f32(&x, &w, shape).unwrap();
            let plain = matmul_f32(
                &x,
                Transpose::No,
                &w,
                Transpose::Yes,
                MatmulShape {
                    rows: 1,
                    inner,
                    cols,
                },
            )
            .unwrap();
            for (c, (&got, &want)) in fast.iter().zip(&plain).enumerate() {
                let magnitude: f32 = (0..inner).map(|k| (x[k] * w[c * inner + k]).abs()).sum();
                let bound =
                    2.0 * f32::from(u16::try_from(inner).unwrap()) * f32::EPSILON * magnitude;
                assert!((got - want).abs() <= bound, "{inner}x{cols} column {c}");
            }
        }
    }

    #[test]
    fn cancelling_sums_stay_within_the_bound_too() {
        // Large terms that cancel: the bound is relative to sum |x w|.
        let inner = 64;
        let x: Vec<f32> = (0..inner)
            .map(|k| if k % 2 == 0 { 1.0e4 } else { -1.0e4 })
            .collect();
        let w = mixed(inner, 31);
        let shape = MatvecShape { inner, cols: 1 };
        let fast = matvec_t_f32(&x, &w, shape).unwrap()[0];
        let plain = matmul_f32(
            &x,
            Transpose::No,
            &w,
            Transpose::Yes,
            MatmulShape {
                rows: 1,
                inner,
                cols: 1,
            },
        )
        .unwrap()[0];
        let magnitude: f32 = x.iter().zip(&w).map(|(a, b)| (a * b).abs()).sum();
        let bound = 2.0 * 64.0 * f32::EPSILON * magnitude;
        assert!((fast - plain).abs() <= bound);
    }

    #[test]
    fn non_finite_values_stay_in_their_own_output() {
        let shape = MatvecShape { inner: 11, cols: 5 };
        let x = mixed(11, 1);
        let mut w = mixed(55, 2);
        w[3 * 11 + 4] = f32::NAN;
        let got = matvec_t_f32(&x, &w, shape).unwrap();
        assert!(got[3].is_nan());
        assert!(got.iter().enumerate().all(|(c, v)| c == 3 || v.is_finite()));
    }

    #[test]
    fn empty_inner_gives_zeros_and_bad_shapes_are_errors() {
        let none: [f32; 0] = [];
        assert_eq!(
            matvec_t_f32(&none, &none, MatvecShape { inner: 0, cols: 3 }).unwrap(),
            vec![0.0; 3]
        );
        let shape = MatvecShape { inner: 3, cols: 2 };
        assert_eq!(
            matvec_t_f32(&[0.0; 2], &[0.0; 6], shape),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            matvec_t_f32(&[0.0; 3], &[0.0; 5], shape),
            Err(OpError::ShapeMismatch)
        );
        let huge = MatvecShape {
            inner: usize::MAX / 2,
            cols: 4,
        };
        assert_eq!(matvec_t_f32(&none, &none, huge), Err(OpError::Overflow));
        // `inner = 0` with an absurd `cols`: both inputs are empty, the
        // output is too large to allocate.
        let big = MatvecShape {
            inner: 0,
            cols: 1_usize << 62,
        };
        assert_eq!(matvec_t_f32(&none, &none, big), Err(OpError::Allocation));
    }
}
