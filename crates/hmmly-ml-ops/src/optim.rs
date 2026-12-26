//! Gradient clipping and `AdamW` (Loshchilov and Hutter 2019,
//! arXiv:1711.05101), with the update of `torch.optim.AdamW`.

use std::borrow::Cow;

use hmmly_compute_cpu::{OpError, zeroed_f32};

use crate::number::{DType, round_stochastic, unit};

/// The decay of the first moment.
pub const ADAM_BETA1: f32 = 0.9;
/// The decay of the second moment.
pub const ADAM_BETA2: f32 = 0.999;
/// Added to the root of the second moment.
pub const ADAM_EPS: f32 = 1e-8;
/// The decay of the weights per unit of learning rate.
pub const ADAM_WEIGHT_DECAY: f32 = 0.01;

/// What a gradient of norm `norm` is multiplied by so that its norm is at most
/// `max_norm`: 1 for one short enough.
#[must_use]
pub fn clip_factor(norm: f32, max_norm: f32) -> f32 {
    (max_norm / (norm + 1e-6)).min(1.0)
}

/// The norm of a gradient, summed in f64.
#[must_use]
pub fn grad_norm(gradient: &[f32]) -> f32 {
    grad_norm_of([gradient])
}

/// The norm of a gradient held in several tensors, as one vector.
#[must_use]
pub fn grad_norm_of<'a>(tensors: impl IntoIterator<Item = &'a [f32]>) -> f32 {
    let squares: f64 = tensors
        .into_iter()
        .flatten()
        .map(|&g| f64::from(g) * f64::from(g))
        .sum();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a norm in the gradient's type"
    )]
    let norm = squares.sqrt() as f32;
    norm
}

/// The norm of a gradient from the partial sums of its squares, as the device
/// trainers read them back.
#[must_use]
pub fn norm_of_squares(sums: &[f32]) -> f32 {
    let squares: f64 = sums.iter().map(|&v| f64::from(v)).sum();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a norm in the gradient's type"
    )]
    let norm = squares.sqrt() as f32;
    norm
}

/// Scales `gradient` so that its norm is at most `max_norm`, and returns the
/// norm it had.
pub fn clip_grad_norm(gradient: &mut [f32], max_norm: f32) -> f32 {
    let norm = grad_norm(gradient);
    let factor = clip_factor(norm, max_norm);
    if factor < 1.0 {
        for g in gradient {
            *g *= factor;
        }
    }
    norm
}

/// The second moment as half storage holds it: its square root, whose range
/// half formats hold.
#[must_use]
pub fn stored_second(dtype: DType, second: &[f32]) -> Cow<'_, [f32]> {
    if dtype == DType::F32 {
        Cow::Borrowed(second)
    } else {
        Cow::Owned(second.iter().map(|v| v.sqrt()).collect())
    }
}

/// What a model chooses of `AdamW`; the first moment's decay and epsilon are
/// `torch`'s. The default is `torch`'s too.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWSettings {
    /// The decay of the second moment.
    pub beta2: f32,
    /// The decay of the weights per unit of learning rate.
    pub weight_decay: f32,
}

impl Default for AdamWSettings {
    fn default() -> Self {
        Self {
            beta2: ADAM_BETA2,
            weight_decay: ADAM_WEIGHT_DECAY,
        }
    }
}

/// One tensor of a model in an `AdamW` step.
#[derive(Debug)]
pub struct AdamWPart<'a> {
    /// The tensor.
    pub weights: &'a mut [f32],
    /// Its gradient.
    pub gradient: &'a [f32],
    /// Whether weight decay applies to it.
    pub decay: bool,
}

/// The state of `AdamW`: the step count and the two moments.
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

    /// Takes one step on `weights`, with the default [`AdamWSettings`].
    ///
    /// # Errors
    /// [`OpError::ShapeMismatch`] if the lengths differ.
    pub fn update(
        &mut self,
        weights: &mut [f32],
        gradient: &[f32],
        learning_rate: f32,
    ) -> Result<(), OpError> {
        let part = AdamWPart {
            weights,
            gradient,
            decay: true,
        };
        self.update_parts(&mut [part], learning_rate, AdamWSettings::default())
    }

    /// Takes one step on a model held in several tensors. The moments are one
    /// vector, the tensors' values in the order given.
    ///
    /// # Errors
    /// [`OpError::ShapeMismatch`] if a gradient's length is not its tensor's,
    /// or the tensors together are not as long as the moments. Nothing has
    /// changed then.
    pub fn update_parts(
        &mut self,
        parts: &mut [AdamWPart<'_>],
        learning_rate: f32,
        settings: AdamWSettings,
    ) -> Result<(), OpError> {
        let n = self.first.len();
        let mut total = 0_usize;
        for part in parts.iter() {
            if part.weights.len() != part.gradient.len() {
                return Err(OpError::ShapeMismatch);
            }
            total = total.saturating_add(part.weights.len());
        }
        if total != n || self.second.len() != n {
            return Err(OpError::ShapeMismatch);
        }
        self.step = self.step.saturating_add(1);
        let beta2 = settings.beta2;
        let [correct1, correct2] = corrections(self.step, [ADAM_BETA1, beta2]);
        let mut first = self.first.as_mut_slice();
        let mut second = self.second.as_mut_slice();
        for part in parts {
            let decay = if part.decay {
                1.0 - learning_rate * settings.weight_decay
            } else {
                1.0
            };
            let (first_part, first_rest) = first.split_at_mut(part.weights.len());
            let (second_part, second_rest) = second.split_at_mut(part.weights.len());
            (first, second) = (first_rest, second_rest);
            for (((w, &g), m), v) in part
                .weights
                .iter_mut()
                .zip(part.gradient)
                .zip(first_part)
                .zip(second_part)
            {
                *m = ADAM_BETA1 * *m + (1.0 - ADAM_BETA1) * g;
                *v = beta2 * *v + (1.0 - beta2) * g * g;
                let denominator = (*v / correct2).sqrt() + ADAM_EPS;
                *w = *w * decay - learning_rate * (*m / correct1) / denominator;
            }
        }
        Ok(())
    }

    /// Rounds `weights` and the moments to the format they are stored in, after
    /// [`AdamW::update`]. The second moment is stored as its square root, whose
    /// range half formats hold.
    pub fn round_to(&mut self, dtype: DType, weights: &mut [f32]) {
        if dtype == DType::F32 {
            return;
        }
        let step = self.step;
        for (array, values) in [(0, weights), (1, &mut self.first[..])] {
            for (i, value) in values.iter_mut().enumerate() {
                *value = round_stochastic(dtype, *value, unit(step, array, i));
            }
        }
        for (i, value) in self.second.iter_mut().enumerate() {
            let root = round_stochastic(dtype, value.sqrt(), unit(step, 2, i));
            *value = root * root;
        }
    }
}

/// What the two moments are divided by at step `step`, counted from 1.
#[must_use]
pub fn bias_corrections(step: u64) -> [f32; 2] {
    corrections(step, [ADAM_BETA1, ADAM_BETA2])
}

/// [`bias_corrections`] for a second beta of the caller's, as
/// [`AdamW::update_parts`] divides.
#[must_use]
pub fn bias_corrections_for(step: u64, beta2: f32) -> [f32; 2] {
    corrections(step, [ADAM_BETA1, beta2])
}

fn corrections(step: u64, betas: [f32; 2]) -> [f32; 2] {
    let power = i32::try_from(step).unwrap_or(i32::MAX);
    betas.map(|beta| {
        #[expect(clippy::cast_possible_truncation, reason = "corrections near one")]
        let correction = (1.0 - f64::from(beta).powi(power)) as f32;
        correction
    })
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
    fn parts_step_as_one_vector_and_keep_their_decay() {
        let (mut whole, mut parted) = (AdamW::new(3).unwrap(), AdamW::new(3).unwrap());
        let mut weights = [1.0, -1.0, 2.0];
        let gradient = [0.5, -0.25, 0.0];
        let (mut head, mut tail) = ([1.0, -1.0], [2.0]);
        let settings = AdamWSettings::default();
        for _ in 0..3 {
            whole.update(&mut weights, &gradient, 0.1).unwrap();
            let mut parts = [
                AdamWPart {
                    weights: &mut head,
                    gradient: &gradient[..2],
                    decay: true,
                },
                AdamWPart {
                    weights: &mut tail,
                    gradient: &gradient[2..],
                    decay: false,
                },
            ];
            parted.update_parts(&mut parts, 0.1, settings).unwrap();
        }
        assert_eq!(whole, parted);
        assert_eq!(
            head.map(f32::to_bits),
            [weights[0], weights[1]].map(f32::to_bits)
        );
        // No gradient and no decay: unmoved. With decay it shrinks.
        assert!((tail[0] - 2.0).abs() < f32::EPSILON && weights[2] < 2.0);

        let mut short = [AdamWPart {
            weights: &mut tail,
            gradient: &gradient[2..],
            decay: true,
        }];
        assert!(parted.update_parts(&mut short, 0.1, settings).is_err());
        assert_eq!(parted.step, 3);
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
