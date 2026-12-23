//! Gradient clipping and `AdamW` (Loshchilov and Hutter 2019,
//! arXiv:1711.05101), with the update of `torch.optim.AdamW`.

use hmmly_compute_cpu::{OpError, zeroed_f32};

const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1e-8;
const WEIGHT_DECAY: f32 = 0.01;

/// Scales `gradient` so that its norm is at most `max_norm`, and returns the
/// norm it had.
pub fn clip_grad_norm(gradient: &mut [f32], max_norm: f32) -> f32 {
    let squares: f64 = gradient.iter().map(|&g| f64::from(g) * f64::from(g)).sum();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a norm in the gradient's type"
    )]
    let norm = squares.sqrt() as f32;
    let scale = max_norm / (norm + 1e-6);
    if scale < 1.0 {
        for g in gradient {
            *g *= scale;
        }
    }
    norm
}

/// The state of `AdamW` with `torch`'s default betas, epsilon and weight
/// decay: the step count and the two moments.
#[derive(Debug, Clone, PartialEq)]
pub struct AdamW {
    /// Steps taken.
    pub step: u64,
    /// The first moment, one per parameter.
    pub first: Vec<f32>,
    /// The second moment, one per parameter.
    pub second: Vec<f32>,
}

impl AdamW {
    /// A fresh state for `parameters` parameters.
    ///
    /// # Errors
    /// [`OpError::Allocation`] if the moments cannot be allocated.
    pub fn new(parameters: usize) -> Result<Self, OpError> {
        Ok(Self {
            step: 0,
            first: zeroed_f32(parameters)?,
            second: zeroed_f32(parameters)?,
        })
    }

    /// Takes one step on `weights`.
    ///
    /// # Errors
    /// [`OpError::ShapeMismatch`] if the lengths differ.
    pub fn update(
        &mut self,
        weights: &mut [f32],
        gradient: &[f32],
        learning_rate: f32,
    ) -> Result<(), OpError> {
        let n = self.first.len();
        if weights.len() != n || gradient.len() != n || self.second.len() != n {
            return Err(OpError::ShapeMismatch);
        }
        self.step = self.step.saturating_add(1);
        let power = i32::try_from(self.step).unwrap_or(i32::MAX);
        let correct1 = 1.0 - f64::from(BETA1).powi(power);
        let correct2 = 1.0 - f64::from(BETA2).powi(power);
        #[expect(clippy::cast_possible_truncation, reason = "corrections near one")]
        let (correct1, correct2) = (correct1 as f32, correct2 as f32);
        let decay = 1.0 - learning_rate * WEIGHT_DECAY;
        for (((w, &g), m), v) in weights
            .iter_mut()
            .zip(gradient)
            .zip(&mut self.first)
            .zip(&mut self.second)
        {
            *m = BETA1 * *m + (1.0 - BETA1) * g;
            *v = BETA2 * *v + (1.0 - BETA2) * g * g;
            let denominator = (*v / correct2).sqrt() + EPS;
            *w = *w * decay - learning_rate * (*m / correct1) / denominator;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_long_gradient_is_clipped() {
        let mut long = [3.0, 4.0];
        assert!((clip_grad_norm(&mut long, 1.0) - 5.0).abs() < 1e-6);
        assert!((long[0] - 0.6).abs() < 1e-6 && (long[1] - 0.8).abs() < 1e-6);
        let mut short = [0.3, 0.4];
        clip_grad_norm(&mut short, 1.0);
        assert!((short[0] - 0.3).abs() < 1e-7 && (short[1] - 0.4).abs() < 1e-7);
    }

    #[test]
    fn the_first_step_moves_by_the_learning_rate_and_decays() {
        let mut state = AdamW::new(2).unwrap();
        let mut weights = [1.0, -1.0];
        state.update(&mut weights, &[5.0, -0.001], 0.1).unwrap();
        // Bias correction makes the first step the sign of the gradient.
        assert!((weights[0] - (0.999 - 0.1)).abs() < 1e-5);
        assert!((weights[1] - (-0.999 + 0.1)).abs() < 1e-5);
        assert_eq!(state.step, 1);
        assert!(state.update(&mut weights, &[1.0], 0.1).is_err());
    }
}
