//! The one softmax of the crate, shared by the loss and attention.

/// Softmax of `row / temp` in place, numerically stable (the maximum is
/// subtracted before the exponential). Returns `(max, sum)`: the largest
/// value of `row` before the call and the sum of the unnormalized
/// exponentials, which `cross_entropy` needs for its log-sum-exp.
///
/// `row` must not be empty and `temp` must be finite and above zero; every
/// caller checks that. Values must be finite: a `+inf` or NaN value gives NaN
/// (garbage in, NaN out; this is the reference path, not a validator).
pub(crate) fn softmax_in_place(row: &mut [f32], temp: f32) -> (f32, f32) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        *v = ((*v - max) / temp).exp();
        sum += *v;
    }
    for v in row.iter_mut() {
        *v /= sum;
    }
    (max, sum)
}

#[cfg(test)]
mod tests {
    use super::softmax_in_place;

    #[test]
    fn rows_sum_to_one_and_keep_the_order() {
        let mut row = [1.0, 3.0, 2.0];
        let (max, sum) = softmax_in_place(&mut row, 1.0);
        assert!((max - 3.0).abs() < f32::EPSILON);
        assert!(sum > 1.0);
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(row[1] > row[2] && row[2] > row[0]);
    }

    #[test]
    fn a_large_logit_does_not_overflow() {
        let mut row = [1000.0, 1000.0];
        softmax_in_place(&mut row, 1.0);
        assert!((row[0] - 0.5).abs() < 1e-6 && (row[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_higher_temperature_flattens_the_row() {
        let mut cold = [0.0, 2.0];
        let mut hot = [0.0, 2.0];
        softmax_in_place(&mut cold, 1.0);
        softmax_in_place(&mut hot, 4.0);
        assert!(hot[1] < cold[1]);
    }

    #[test]
    fn positive_infinity_gives_nan_not_a_panic() {
        let mut row = [f32::INFINITY, 1.0];
        softmax_in_place(&mut row, 1.0);
        assert!(row[0].is_nan());
    }
}
