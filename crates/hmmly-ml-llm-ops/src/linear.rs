//! The bias-free linear layer, forward and backward, on top of the one
//! matrix product in the workspace ([`hmmly_compute_cpu::matmul_f32`]), plus
//! the one-row decode step [`linear_fwd_decode`].
//!
//! Weights are stored `[out_dim, in_dim]`, so a layer computes `x @ w^T`.

use hmmly_compute_cpu::{MatmulShape, MatvecShape, OpError, Transpose, matmul_f32, matvec_t_f32};

/// `y[rows, out_dim] = x[rows, in_dim] @ w[out_dim, in_dim]^T`, no bias.
///
/// # Errors
/// Whatever [`matmul_f32`] refuses: a slice that does not match its shape, a
/// shape product that overflows, or an output that cannot be allocated.
pub fn linear_fwd(
    x: &[f32],
    w: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>, OpError> {
    let shape = MatmulShape {
        rows,
        inner: in_dim,
        cols: out_dim,
    };
    matmul_f32(x, Transpose::No, w, Transpose::Yes, shape)
}

/// [`linear_fwd`] for ONE row, the decode step: `y[out_dim] = x[in_dim] @
/// w[out_dim, in_dim]^T`, computed by [`matvec_t_f32`].
///
/// This is a separate, faster path with a different summation order: it is
/// deterministic but NOT bit-equal to [`linear_fwd`] with `rows = 1`; each
/// element is within `2 * in_dim * f32::EPSILON * sum |x[k] * w[c, k]|` of it
/// (see [`matvec_t_f32`]). `linear_fwd` stays the bit-exact path and the one
/// training and prefill use.
///
/// # Errors
/// As [`linear_fwd`] (a slice that does not match its shape, an overflowing
/// product, an output that cannot be allocated).
pub fn linear_fwd_decode(
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>, OpError> {
    matvec_t_f32(
        x,
        w,
        MatvecShape {
            inner: in_dim,
            cols: out_dim,
        },
    )
}

/// `(dx, dw)` of [`linear_fwd`] given the upstream gradient `dy[rows,
/// out_dim]`: `dx = dy @ w` (`[rows, in_dim]`) and `dw = dy^T @ x`
/// (`[out_dim, in_dim]`).
///
/// # Errors
/// As [`linear_fwd`].
pub fn linear_bwd(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), OpError> {
    let input_shape = MatmulShape {
        rows,
        inner: out_dim,
        cols: in_dim,
    };
    let d_in = matmul_f32(dy, Transpose::No, w, Transpose::No, input_shape)?;
    let weight_shape = MatmulShape {
        rows: out_dim,
        inner: rows,
        cols: in_dim,
    };
    let d_weight = matmul_f32(dy, Transpose::Yes, x, Transpose::No, weight_shape)?;
    Ok((d_in, d_weight))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{assert_close, numerical_grad, seeded_vec};

    #[test]
    fn linear_forward_known_result() {
        // x = [[1, 2, 3]], w = [[1, 0, 1], [0, 1, 0]]  ->  [[4, 2]]
        let y = linear_fwd(&[1.0, 2.0, 3.0], &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0], 1, 3, 2).unwrap();
        assert_eq!(y, vec![4.0, 2.0]);
    }

    #[test]
    fn decode_path_is_close_to_the_bit_exact_path() {
        let (in_dim, out_dim) = (37, 6);
        let x = seeded_vec(40, in_dim);
        let w = seeded_vec(41, out_dim * in_dim);
        let exact = linear_fwd(&x, &w, 1, in_dim, out_dim).unwrap();
        let fast = linear_fwd_decode(&x, &w, in_dim, out_dim).unwrap();
        assert_eq!(fast.len(), out_dim);
        assert_close(&fast, &exact, 1e-5, "decode vs exact");
    }

    #[test]
    fn decode_path_refuses_bad_shapes() {
        assert_eq!(
            linear_fwd_decode(&[0.0; 3], &[0.0; 5], 3, 2),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            linear_fwd_decode(&[], &[], usize::MAX, 2),
            Err(OpError::Overflow)
        );
    }

    #[test]
    fn linear_gradient_check() {
        let (rows, in_dim, out_dim) = (4, 3, 5);
        let x = seeded_vec(10, rows * in_dim);
        let w = seeded_vec(11, out_dim * in_dim);
        let upstream = seeded_vec(12, rows * out_dim);
        let (dx, dw) = linear_bwd(&upstream, &x, &w, rows, in_dim, out_dim).unwrap();
        assert_eq!(dx.len(), rows * in_dim);
        assert_eq!(dw.len(), out_dim * in_dim);

        let loss_of = |xx: &[f32], ww: &[f32]| {
            linear_fwd(xx, ww, rows, in_dim, out_dim)
                .unwrap()
                .iter()
                .zip(&upstream)
                .map(|(a, b)| a * b)
                .sum::<f32>()
        };
        let numeric_x = numerical_grad(&x, |xx| loss_of(xx, &w), 1e-3);
        assert_close(&dx, &numeric_x, 1e-3, "linear dx");
        let numeric_w = numerical_grad(&w, |ww| loss_of(&x, ww), 1e-3);
        assert_close(&dw, &numeric_w, 1e-3, "linear dw");
    }

    #[test]
    fn bad_shapes_are_errors_in_both_directions() {
        let x = [0.0; 6]; // 2 x 3
        let w = [0.0; 6]; // 2 x 3 (out_dim 2)
        let dy = [0.0; 4]; // 2 x 2
        assert_eq!(
            linear_fwd(&x[..5], &w, 2, 3, 2),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            linear_fwd(&x, &w[..5], 2, 3, 2),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            linear_bwd(&dy[..3], &x, &w, 2, 3, 2),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            linear_bwd(&dy, &x[..5], &w, 2, 3, 2),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            linear_bwd(&dy, &x, &w[..5], 2, 3, 2),
            Err(OpError::ShapeMismatch)
        );
    }

    #[test]
    fn huge_shapes_fail_instead_of_aborting() {
        assert_eq!(
            linear_fwd(&[], &[], usize::MAX, 2, 1),
            Err(OpError::Overflow)
        );
        let huge = 1_usize << 31;
        assert_eq!(
            linear_fwd(&[], &[], huge, 0, huge),
            Err(OpError::Allocation)
        );
        assert_eq!(
            linear_bwd(&[], &[], &[], huge, huge, 0),
            Err(OpError::Allocation)
        );
    }
}
