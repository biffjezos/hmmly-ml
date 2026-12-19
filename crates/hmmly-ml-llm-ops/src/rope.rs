//! Rotary position embeddings.

use std::fmt;

use hmmly_compute_cpu::OpError;

use crate::num::{reserve, usize_to_f32};

/// Why a rotation was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeError {
    /// A shape problem: the buffer does not match `rows x heads x head_dim`,
    /// `head_dim` is zero or odd, a product overflows, or an allocation failed.
    Shape(OpError),
    /// `theta` is not a finite number greater than zero.
    BadTheta,
}

impl From<OpError> for RopeError {
    fn from(e: OpError) -> Self {
        Self::Shape(e)
    }
}

impl fmt::Display for RopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(e) => write!(f, "rope: {e}"),
            Self::BadTheta => write!(f, "rope: theta must be finite and greater than zero"),
        }
    }
}

impl std::error::Error for RopeError {}

/// Applies rotary position embeddings in place to a `[rows, heads * head_dim]`
/// buffer, one rotation per (row, head, dim-pair). `inverse` negates the
/// rotation angle, which is exactly the backward pass (rotation matrices are
/// orthogonal, so the transpose is the inverse rotation).
///
/// `theta` is the frequency base (10000 in the original `RoPE` paper); a larger
/// base makes the low-frequency dimensions turn more slowly. `pos0` is the
/// absolute position of the first row: 0 for a whole sequence, the current
/// sequence length when decoding one token at a time against a key cache
/// (a cached key keeps the rotation of the position it was written at).
///
/// Everything is checked before `values` is touched: on an error it is unchanged.
///
/// # Errors
/// [`RopeError::Shape`] if `head_dim` is zero or odd, `values` is not
/// `rows * heads * head_dim` long, a product overflows (`pos0 + rows`
/// included) or the frequency table cannot be allocated;
/// [`RopeError::BadTheta`] if `theta` is not finite and greater than zero.
pub fn rope_apply_at(
    values: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    theta: f32,
    pos0: usize,
    inverse: bool,
) -> Result<(), RopeError> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(OpError::ShapeMismatch.into());
    }
    let row_len = heads.checked_mul(head_dim).ok_or(OpError::Overflow)?;
    let len = rows.checked_mul(row_len).ok_or(OpError::Overflow)?;
    pos0.checked_add(rows).ok_or(OpError::Overflow)?;
    if values.len() != len {
        return Err(OpError::ShapeMismatch.into());
    }
    if !(theta.is_finite() && theta > 0.0) {
        return Err(RopeError::BadTheta);
    }
    if values.is_empty() {
        return Ok(());
    }
    let half = head_dim / 2;
    let direction = if inverse { -1.0 } else { 1.0 };
    // The angle depends only on (position, dim-pair), not on the head, so the
    // frequency table and the `sin_cos` are computed once per (row, pair).
    let mut inv_freq = reserve(half)?;
    let width = usize_to_f32(head_dim);
    for pair in 0..half {
        inv_freq.push(1.0 / theta.powf(2.0 * usize_to_f32(pair) / width));
    }
    for (offset, row) in values.chunks_exact_mut(row_len).enumerate() {
        let pos = usize_to_f32(pos0 + offset);
        for (pair, freq) in inv_freq.iter().enumerate() {
            let (sin, cos) = (direction * pos * freq).sin_cos();
            for head in row.chunks_exact_mut(head_dim) {
                let even = head[2 * pair];
                let odd = head[2 * pair + 1];
                head[2 * pair] = even * cos - odd * sin;
                head[2 * pair + 1] = even * sin + odd * cos;
            }
        }
    }
    Ok(())
}

/// [`rope_apply_at`] starting from position 0: the whole-sequence case.
///
/// # Errors
/// As [`rope_apply_at`].
pub fn rope_apply(
    values: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    theta: f32,
    inverse: bool,
) -> Result<(), RopeError> {
    rope_apply_at(values, rows, heads, head_dim, theta, 0, inverse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{assert_close, seeded_vec};

    const THETA: f32 = 10_000.0;

    fn norms(x: &[f32], head_dim: usize) -> Vec<f32> {
        x.chunks_exact(head_dim)
            .map(|h| h.iter().map(|v| v * v).sum::<f32>().sqrt())
            .collect()
    }

    #[test]
    fn rope_is_orthogonal_round_trip() {
        let (rows, heads, head_dim) = (4, 2, 4);
        let mut x = seeded_vec(20, rows * heads * head_dim);
        let orig = x.clone();
        rope_apply(&mut x, rows, heads, head_dim, THETA, false).unwrap();
        assert!(x.iter().zip(&orig).any(|(a, b)| (a - b).abs() > 1e-3));
        rope_apply(&mut x, rows, heads, head_dim, THETA, true).unwrap();
        assert_close(&x, &orig, 1e-4, "rope round trip");
    }

    #[test]
    fn rope_preserves_vector_norm_per_head() {
        let (rows, heads, head_dim) = (3, 2, 4);
        let mut x = seeded_vec(21, rows * heads * head_dim);
        let before = norms(&x, head_dim);
        rope_apply(&mut x, rows, heads, head_dim, THETA, false).unwrap();
        assert_close(&before, &norms(&x, head_dim), 1e-4, "rope norm");
    }

    #[test]
    fn position_zero_is_the_identity() {
        let mut x = seeded_vec(22, 8);
        let orig = x.clone();
        rope_apply(&mut x, 1, 2, 4, THETA, false).unwrap();
        assert_close(&x, &orig, 1e-6, "position 0");
    }

    #[test]
    fn pos0_shifts_the_positions() {
        let (rows, heads, head_dim) = (3, 2, 4);
        let row_len = heads * head_dim;
        let x = seeded_vec(23, rows * row_len);
        let mut whole = x.clone();
        rope_apply(&mut whole, rows, heads, head_dim, THETA, false).unwrap();
        // The last row alone, at absolute position rows - 1, equals the last
        // row of the whole-sequence result.
        let mut last = x[(rows - 1) * row_len..].to_vec();
        rope_apply_at(&mut last, 1, heads, head_dim, THETA, rows - 1, false).unwrap();
        assert_close(&last, &whole[(rows - 1) * row_len..], 1e-5, "pos0");
    }

    #[test]
    fn known_rotation() {
        // One pair at position 1 with head_dim 2: angle = 1 * 1/theta^0 = 1.
        let mut x = vec![0.0, 0.0, 1.0, 0.0];
        rope_apply(&mut x, 2, 1, 2, THETA, false).unwrap();
        assert_close(
            &x,
            &[0.0, 0.0, 1.0_f32.cos(), 1.0_f32.sin()],
            1e-6,
            "angle 1",
        );
    }

    #[test]
    fn bad_input_is_an_error_and_leaves_x_alone() {
        let mut x = vec![1.0; 8];
        let orig = x.clone();
        let bad_shape = Err(RopeError::Shape(OpError::ShapeMismatch));
        assert_eq!(rope_apply(&mut x, 2, 1, 3, THETA, false), bad_shape); // odd
        assert_eq!(rope_apply(&mut x, 2, 1, 0, THETA, false), bad_shape); // zero
        assert_eq!(rope_apply(&mut x, 3, 1, 4, THETA, false), bad_shape); // length
        for theta in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                rope_apply(&mut x, 2, 1, 4, theta, false),
                Err(RopeError::BadTheta)
            );
        }
        assert_eq!(
            rope_apply(&mut [], usize::MAX, 2, 4, THETA, false),
            Err(RopeError::Shape(OpError::Overflow))
        );
        assert_eq!(
            rope_apply_at(&mut x, 2, 1, 4, THETA, usize::MAX, false),
            Err(RopeError::Shape(OpError::Overflow))
        );
        assert_eq!(x, orig);
    }

    #[test]
    fn a_huge_head_dim_with_no_rows_does_not_allocate() {
        // Zero rows: nothing to rotate, so the (huge) frequency table is never built.
        assert_eq!(rope_apply(&mut [], 0, 1, 1 << 40, THETA, false), Ok(()));
    }
}
