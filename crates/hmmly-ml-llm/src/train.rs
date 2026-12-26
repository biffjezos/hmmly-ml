//! Training on the CPU: the reference every GPU trainer of the model is
//! checked against.
//!
//! The caller draws the batches; a step sums the gradients of its windows,
//! clips them as one vector and takes one `AdamW` step.

mod schedule;
#[cfg(test)]
mod tests;

use hmmly_ml_ops::{
    AdamW, AdamWPart, PseudoRandom, clip_factor, cross_entropy, distill_loss, grad_norm_of,
};

pub use schedule::{ScheduleKind, TrainConfig, WSD_DECAY_FRACTION};

use crate::config::{LayerLayout, ModelConfig, validate_distillation};
use crate::model::{Gradients, ModelError, ModelWeights, backward_into, forward};

/// What one training step did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport {
    /// Mean loss over the batch.
    pub loss: f32,
    /// The learning rate used.
    pub lr: f32,
    /// Gradient norm before clipping. Pinned at the threshold step after step
    /// means the learning rate is too high.
    pub grad_norm: f32,
    /// Tokens the step read.
    pub tokens: usize,
}

/// A frozen model the student learns from beside the real next token (see
/// [`distill_loss`]).
pub struct Teacher {
    /// Its weights.
    pub weights: ModelWeights,
    /// Its shape: the student's vocabulary, at least its context; depth, width
    /// and layer sharing are its own.
    pub config: ModelConfig,
    /// The teacher's share of the loss, 0 to 1.
    pub alpha: f32,
    /// Softens both distributions; above 0.
    pub temperature: f32,
}

impl Teacher {
    /// Refuses a teacher that cannot teach `student`.
    ///
    /// # Errors
    /// [`ModelError::Teacher`] if it cannot read the student's windows,
    /// [`ModelError::Shape`] for weights that are not its shape, or bad
    /// distillation settings.
    pub fn check(&self, student: &ModelConfig) -> Result<(), ModelError> {
        if self.config.vocab_size != student.vocab_size
            || self.config.context_len < student.context_len
        {
            return Err(ModelError::Teacher);
        }
        validate_distillation(self.alpha, self.temperature)?;
        self.weights.check(&self.config)
    }
}

/// Refuses a batch that is not `inputs` and as many `targets`, in whole
/// windows of `context_len` tokens.
///
/// # Errors
/// [`ModelError::Batch`].
pub fn check_batch(
    inputs: &[u32],
    targets: &[u32],
    config: &ModelConfig,
) -> Result<(), ModelError> {
    if inputs.is_empty()
        || inputs.len() != targets.len()
        || !inputs.len().is_multiple_of(config.context_len)
    {
        return Err(ModelError::Batch);
    }
    Ok(())
}

/// What draws the depth of a recurrent core, the same for every trainer of a
/// run with `seed`.
#[must_use]
pub fn depth_rng(seed: u64) -> PseudoRandom {
    PseudoRandom::seed_from_u64(seed ^ 0xA5A5_A5A5_A5A5_A5A5)
}

/// A model in training on the CPU.
pub struct Trainer {
    config: ModelConfig,
    weights: ModelWeights,
    optimizer: AdamW,
    /// Reused across steps.
    gradients: Gradients,
    /// Draws the depth of a recurrent core.
    rng: PseudoRandom,
    teacher: Option<Teacher>,
    step: u64,
}

impl Trainer {
    /// Fresh weights, the same for the same seed.
    ///
    /// # Errors
    /// An invalid configuration, or a model that cannot be allocated.
    pub fn new(config: ModelConfig, seed: u64) -> Result<Self, ModelError> {
        let weights = ModelWeights::init(&config, seed)?;
        Self::resume(config, weights, None, 0, seed)
    }

    /// Goes on from saved weights. `step` continues the learning-rate
    /// schedule; `optimizer` keeps the moments, and without it they start
    /// from zero.
    ///
    /// # Errors
    /// As [`Trainer::new`]; [`ModelError::Shape`] for weights or moments of
    /// another shape.
    pub fn resume(
        config: ModelConfig,
        weights: ModelWeights,
        optimizer: Option<AdamW>,
        step: u64,
        seed: u64,
    ) -> Result<Self, ModelError> {
        weights.check(&config)?;
        let count = weights.param_count();
        let optimizer = match optimizer {
            Some(state) if state.first.len() == count && state.second.len() == count => state,
            Some(_) => return Err(ModelError::Shape),
            None => AdamW::new(count)?,
        };
        Ok(Self {
            gradients: Gradients::zeros(&config)?,
            config,
            weights,
            optimizer,
            rng: depth_rng(seed),
            teacher: None,
            step,
        })
    }

    /// Learns from `teacher` as well as from the targets, from the next step
    /// on.
    ///
    /// # Errors
    /// [`ModelError::Teacher`] if it cannot read the student's windows,
    /// [`ModelError::Shape`] for weights that are not its shape, or bad
    /// distillation settings.
    pub fn set_teacher(&mut self, teacher: Teacher) -> Result<(), ModelError> {
        teacher.check(&self.config)?;
        self.teacher = Some(teacher);
        Ok(())
    }

    /// Learns from the targets alone again.
    pub fn clear_teacher(&mut self) {
        self.teacher = None;
    }

    /// The model's shape.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The weights as of the last step.
    #[must_use]
    pub fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    /// The optimizer's moments, in the order of [`ModelWeights::tensors`].
    #[must_use]
    pub fn optimizer(&self) -> &AdamW {
        &self.optimizer
    }

    /// Steps the model has taken in its lifetime.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.step
    }

    /// One step on a batch: `inputs` and `targets` are windows of
    /// `context_len` tokens, row after row, each target its input's next
    /// token. With a recurrent core the step draws one depth for the batch.
    ///
    /// # Errors
    /// [`ModelError::Batch`] for another length, [`ModelError::Diverged`] for
    /// a loss or gradient that is not finite, and what [`forward`] refuses.
    /// The weights are unchanged after an error.
    pub fn train_step(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
        train: &TrainConfig,
    ) -> Result<StepReport, ModelError> {
        check_batch(inputs, targets, &self.config)?;
        let window = self.config.context_len;
        let lr = train.lr_at(self.step);
        let settings = train.optimizer_settings(lr)?;
        let depth = self.config.sample_core_loops(&mut self.rng);
        let layout = self.config.layer_layout(depth);
        self.gradients.tensors_mut().for_each(|t| t.fill(0.0));
        let mut loss = 0.0;
        for (input, target) in inputs.chunks(window).zip(targets.chunks(window)) {
            loss += self.window_backward(input, target, &layout)?;
        }
        #[expect(clippy::cast_precision_loss, reason = "windows in a batch")]
        let mean = 1.0 / (inputs.len() / window) as f32;
        loss *= mean;
        self.gradients
            .tensors_mut()
            .flatten()
            .for_each(|g| *g *= mean);
        let norm = grad_norm_of(self.gradients.tensors().map(Vec::as_slice));
        if !loss.is_finite() || !norm.is_finite() {
            return Err(ModelError::Diverged);
        }
        let factor = clip_factor(norm, train.grad_clip);
        if factor < 1.0 {
            self.gradients
                .tensors_mut()
                .flatten()
                .for_each(|g| *g *= factor);
        }

        let decays: Vec<bool> = self.weights.decays().collect();
        let mut parts: Vec<AdamWPart<'_>> = self
            .weights
            .tensors_mut()
            .zip(self.gradients.tensors())
            .zip(decays)
            .map(|((weights, gradient), decay)| AdamWPart {
                weights,
                gradient,
                decay,
            })
            .collect();
        self.optimizer.update_parts(&mut parts, lr, settings)?;
        self.step = self.step.saturating_add(1);
        Ok(StepReport {
            loss,
            lr,
            grad_norm: norm,
            tokens: inputs.len(),
        })
    }

    /// One window's loss; its gradients are added to the sum.
    fn window_backward(
        &mut self,
        input: &[u32],
        target: &[u32],
        layout: &LayerLayout,
    ) -> Result<f32, ModelError> {
        let (rows, vocab) = (input.len(), self.config.vocab_size);
        let (logits, cache) = forward(&self.weights, &self.config, input, layout)?;
        let (loss, d_logits) = match &self.teacher {
            None => cross_entropy(&logits, target, rows, vocab)?,
            Some(teacher) => {
                // At its own full depth; nothing flows back into it.
                let depth = teacher.config.layer_layout(None);
                let (soft, _) = forward(&teacher.weights, &teacher.config, input, &depth)?;
                distill_loss(
                    &logits,
                    &soft,
                    target,
                    rows,
                    vocab,
                    teacher.alpha,
                    teacher.temperature,
                )?
            }
        };
        backward_into(
            &self.weights,
            &self.config,
            &cache,
            &d_logits,
            &mut self.gradients,
        )?;
        Ok(loss)
    }
}
