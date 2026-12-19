//! The training loss and the greedy-decoding tie-breaker. Both read the same
//! `[t_len, vocab]` logits layout.

use std::fmt;

use hmmly_compute_cpu::OpError;

use crate::num::{reserve, usize_to_f32, zeroed};

/// Why a loss call was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossError {
    /// A shape problem: a slice does not match `t_len x vocab` (or `t_len`
    /// targets), `t_len` or `vocab` is zero, a product overflows, or an
    /// allocation failed.
    Shape(OpError),
    /// A target is not smaller than `vocab`.
    TargetOutOfRange {
        /// The row whose target is out of range.
        row: usize,
    },
    /// `alpha` is not a number in `0.0..=1.0`.
    BadAlpha,
    /// `temp` is not a finite number greater than zero.
    BadTemperature,
}

impl From<OpError> for LossError {
    fn from(e: OpError) -> Self {
        Self::Shape(e)
    }
}

impl fmt::Display for LossError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(e) => write!(f, "loss: {e}"),
            Self::TargetOutOfRange { row } => {
                write!(f, "loss: target of row {row} is not below vocab")
            }
            Self::BadAlpha => write!(f, "loss: alpha must be a number in 0..=1"),
            Self::BadTemperature => {
                write!(f, "loss: temperature must be finite and greater than zero")
            }
        }
    }
}

impl std::error::Error for LossError {}

/// Index of the largest value; ties go to the first occurrence and NaN never
/// wins. `None` for an empty row. A row with no value above negative infinity
/// (all NaN or all `-inf`) gives index 0.
#[must_use]
pub fn argmax(row: &[f32]) -> Option<usize> {
    if row.is_empty() {
        return None;
    }
    let mut best = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    Some(best)
}

/// Checks the `[t_len, vocab]` layout and returns `t_len * vocab`.
fn check_logits(logits: &[f32], t_len: usize, vocab: usize) -> Result<usize, OpError> {
    let len = t_len.checked_mul(vocab).ok_or(OpError::Overflow)?;
    if t_len == 0 || vocab == 0 || logits.len() != len {
        return Err(OpError::ShapeMismatch);
    }
    Ok(len)
}

/// Checks that there is one target per row and each is below `vocab`.
fn check_targets(targets: &[u32], t_len: usize, vocab: usize) -> Result<(), LossError> {
    if targets.len() != t_len {
        return Err(OpError::ShapeMismatch.into());
    }
    for (row, &t) in targets.iter().enumerate() {
        match usize::try_from(t) {
            Ok(t) if t < vocab => {}
            _ => return Err(LossError::TargetOutOfRange { row }),
        }
    }
    Ok(())
}

fn row_max(row: &[f32]) -> f32 {
    row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// Mean cross-entropy over `t_len` rows plus its gradient with respect to the
/// logits (already divided by `t_len`, ready to use as `d_logits`).
///
/// # Errors
/// [`LossError::Shape`] if `t_len` or `vocab` is zero, `logits` is not
/// `t_len * vocab` long, `targets` is not `t_len` long, a product overflows or
/// the gradient cannot be allocated; [`LossError::TargetOutOfRange`] for a
/// target that is not below `vocab`. Nothing is allocated before the checks.
pub fn cross_entropy(
    logits: &[f32],
    targets: &[u32],
    t_len: usize,
    vocab: usize,
) -> Result<(f32, Vec<f32>), LossError> {
    let len = check_logits(logits, t_len, vocab)?;
    check_targets(targets, t_len, vocab)?;
    let rows = usize_to_f32(t_len);
    let mut d_logits = zeroed(len)?;
    let mut total_loss = 0.0f32;
    for (t, ((row, d_row), &target)) in logits
        .chunks_exact(vocab)
        .zip(d_logits.chunks_exact_mut(vocab))
        .zip(targets)
        .enumerate()
    {
        let target = usize::try_from(target).map_err(|_| LossError::TargetOutOfRange { row: t })?;
        let max = row_max(row);
        let mut sum = 0.0f32;
        // `d_row` holds the exponentials until the sum is known.
        for (d, &v) in d_row.iter_mut().zip(row) {
            *d = (v - max).exp();
            sum += *d;
        }
        total_loss += sum.ln() + max - row[target];
        for (i, d) in d_row.iter_mut().enumerate() {
            let p = *d / sum;
            *d = (p - if i == target { 1.0 } else { 0.0 }) / rows;
        }
    }
    Ok((total_loss / rows, d_logits))
}

/// Knowledge-distillation loss: a blend of cross-entropy against the real next
/// token and the KL divergence from a frozen teacher's softened distribution
/// to the student's (Hinton et al. 2015).
///
/// `loss = (1 - alpha) * CE(student, targets)
///       + alpha * temp^2 * KL(softmax(teacher / temp) || softmax(student / temp))`,
/// each mean-reduced over `t_len` rows. The `temp^2` factor keeps the soft
/// term's gradient the size of the hard term's whatever the temperature.
/// Returns the loss and its gradient with respect to the student's logits. The
/// teacher is a constant: nothing flows back into it.
///
/// # Errors
/// As [`cross_entropy`] (for `student`, `teacher` and `targets`), plus
/// [`LossError::BadAlpha`] unless `alpha` is in `0.0..=1.0` and
/// [`LossError::BadTemperature`] unless `temp` is finite and above zero.
pub fn distill_loss(
    student: &[f32],
    teacher: &[f32],
    targets: &[u32],
    t_len: usize,
    vocab: usize,
    alpha: f32,
    temp: f32,
) -> Result<(f32, Vec<f32>), LossError> {
    if !(0.0..=1.0).contains(&alpha) {
        return Err(LossError::BadAlpha);
    }
    if !(temp.is_finite() && temp > 0.0) {
        return Err(LossError::BadTemperature);
    }
    let len = check_logits(student, t_len, vocab)?;
    check_logits(teacher, t_len, vocab)?;
    let (hard_loss, hard_grad) = cross_entropy(student, targets, t_len, vocab)?;
    let rows = usize_to_f32(t_len);
    let mut soft_loss = 0.0f32;
    let mut d_logits = reserve(len)?;
    let mut p_student = zeroed(vocab)?;
    let mut p_teacher = zeroed(vocab)?;
    for ((s_row, t_row), h_row) in student
        .chunks_exact(vocab)
        .zip(teacher.chunks_exact(vocab))
        .zip(hard_grad.chunks_exact(vocab))
    {
        softmax_scaled(s_row, temp, &mut p_student);
        softmax_scaled(t_row, temp, &mut p_teacher);
        for ((&ps, &pt), &hard) in p_student.iter().zip(&p_teacher).zip(h_row) {
            // 0 * ln(0 / q) is 0: a token the teacher rules out costs nothing.
            if pt > 0.0 {
                soft_loss += pt * (pt.ln() - ps.max(f32::MIN_POSITIVE).ln());
            }
            // d/d(student logit) of temp^2 * KL = temp * (p_student - p_teacher).
            d_logits.push(alpha * temp * (ps - pt) / rows + (1.0 - alpha) * hard);
        }
    }
    let loss = (1.0 - alpha) * hard_loss + alpha * temp * temp * soft_loss / rows;
    Ok((loss, d_logits))
}

/// `softmax(row / temp)` into `out`.
fn softmax_scaled(row: &[f32], temp: f32, out: &mut [f32]) {
    let max = row_max(row);
    let mut sum = 0.0f32;
    for (o, &v) in out.iter_mut().zip(row) {
        *o = ((v - max) / temp).exp();
        sum += *o;
    }
    for o in out.iter_mut() {
        *o /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{assert_close, numerical_grad, seeded_vec};

    #[test]
    fn argmax_ties_nan_and_empty() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), Some(1));
        assert_eq!(argmax(&[f32::NAN, 2.0, f32::NAN]), Some(1));
        assert_eq!(argmax(&[f32::NAN, f32::NAN]), Some(0));
        assert_eq!(argmax(&[f32::NEG_INFINITY]), Some(0));
        assert_eq!(argmax(&[]), None);
    }

    #[test]
    fn cross_entropy_gradient_check() {
        let (t_len, vocab) = (3, 6);
        let logits = seeded_vec(70, t_len * vocab);
        let targets = [1u32, 4, 0];
        let (loss, d_logits) = cross_entropy(&logits, &targets, t_len, vocab).unwrap();
        assert!(loss > 0.0);
        let num = numerical_grad(
            &logits,
            |l| cross_entropy(l, &targets, t_len, vocab).unwrap().0,
            1e-3,
        );
        assert_close(&d_logits, &num, 1e-3, "cross entropy d_logits");
    }

    #[test]
    fn cross_entropy_of_uniform_logits_is_ln_vocab() {
        let vocab = 10;
        let (loss, _) = cross_entropy(&vec![0.0; vocab], &[3], 1, vocab).unwrap();
        assert!((loss - usize_to_f32(vocab).ln()).abs() < 1e-4);
    }

    #[test]
    fn distill_loss_gradient_check() {
        let (t_len, vocab) = (3, 6);
        let student = seeded_vec(71, t_len * vocab);
        let teacher = seeded_vec(72, t_len * vocab);
        let targets = [2u32, 0, 5];
        for &(alpha, temp) in &[(0.5f32, 2.0f32), (1.0, 1.0), (0.3, 3.0)] {
            let (_, grad) =
                distill_loss(&student, &teacher, &targets, t_len, vocab, alpha, temp).unwrap();
            let num = numerical_grad(
                &student,
                |s| {
                    distill_loss(s, &teacher, &targets, t_len, vocab, alpha, temp)
                        .unwrap()
                        .0
                },
                1e-3,
            );
            assert_close(&grad, &num, 2e-3, "distill d_logits");
        }
    }

    #[test]
    fn distill_with_zero_weight_is_cross_entropy() {
        let (t_len, vocab) = (2, 5);
        let student = seeded_vec(73, t_len * vocab);
        let teacher = seeded_vec(74, t_len * vocab);
        let targets = [1u32, 3];
        let (loss, grad) =
            distill_loss(&student, &teacher, &targets, t_len, vocab, 0.0, 2.0).unwrap();
        let (ce, ce_grad) = cross_entropy(&student, &targets, t_len, vocab).unwrap();
        assert!((loss - ce).abs() < 1e-5);
        assert_close(&grad, &ce_grad, 1e-5, "alpha 0 gradient");
    }

    #[test]
    fn distilling_from_itself_has_no_soft_term() {
        let (t_len, vocab) = (2, 5);
        let logits = seeded_vec(75, t_len * vocab);
        let targets = [4u32, 0];
        let (loss, grad) =
            distill_loss(&logits, &logits, &targets, t_len, vocab, 0.7, 2.0).unwrap();
        let (ce, ce_grad) = cross_entropy(&logits, &targets, t_len, vocab).unwrap();
        assert!((loss - 0.3 * ce).abs() < 1e-4);
        let expected: Vec<f32> = ce_grad.iter().map(|g| 0.3 * g).collect();
        assert_close(&grad, &expected, 1e-4, "self-distillation gradient");
    }

    #[test]
    fn bad_input_is_an_error() {
        let logits = [0.0f32; 6];
        let shape = Err(LossError::Shape(OpError::ShapeMismatch));
        assert_eq!(cross_entropy(&logits, &[0, 1], 0, 3), shape); // t_len 0
        assert_eq!(cross_entropy(&logits, &[0, 1], 2, 0), shape); // vocab 0
        assert_eq!(cross_entropy(&logits[..5], &[0, 1], 2, 3), shape);
        assert_eq!(cross_entropy(&logits, &[0], 2, 3), shape); // targets short
        assert_eq!(
            cross_entropy(&logits, &[0, 3], 2, 3),
            Err(LossError::TargetOutOfRange { row: 1 })
        );
        assert_eq!(
            cross_entropy(&[], &[], usize::MAX, 2),
            Err(LossError::Shape(OpError::Overflow))
        );
        let huge = 1_usize << 31;
        assert_eq!(
            cross_entropy(&[], &[], huge, 0),
            shape,
            "vocab 0 is refused before any allocation"
        );
        for alpha in [-0.1, 1.1, f32::NAN] {
            assert_eq!(
                distill_loss(&logits, &logits, &[0, 1], 2, 3, alpha, 1.0),
                Err(LossError::BadAlpha)
            );
        }
        for temp in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                distill_loss(&logits, &logits, &[0, 1], 2, 3, 0.5, temp),
                Err(LossError::BadTemperature)
            );
        }
        assert_eq!(
            distill_loss(&logits, &logits[..5], &[0, 1], 2, 3, 0.5, 1.0),
            shape
        );
    }
}
