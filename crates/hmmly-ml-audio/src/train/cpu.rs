//! Training on the CPU: the reference later kernels are checked against.

use hmmly_ml_llm_ops::{AdamW, grad_norm};

use crate::artifact::{ArtifactError, MusicTransformer};
use crate::config::GeneratorConfig;

use super::backward::{Outcome, Sequence, run};
use super::{Chunk, LossScale, TrainEngine, TrainError, batch_weights, update_factor};

/// A model being trained on the CPU.
#[derive(Debug)]
pub struct CpuTrainer {
    model: MusicTransformer,
    optimizer: AdamW,
    gradient: Vec<f32>,
}

impl CpuTrainer {
    /// Trains `model`; `optimizer` is the saved state of a run to resume.
    ///
    /// # Errors
    /// [`TrainError`] if the state has another size or memory is short.
    pub fn new(model: MusicTransformer, optimizer: Option<AdamW>) -> Result<Self, TrainError> {
        let count = model.weights().len();
        let optimizer = match optimizer {
            Some(state) if state.first.len() != count || state.second.len() != count => {
                return Err(ArtifactError::Manifest("optimizer size").into());
            }
            Some(state) => state,
            None => AdamW::new(count)?,
        };
        Ok(Self {
            gradient: hmmly_compute_cpu::zeroed_f32(count)?,
            model,
            optimizer,
        })
    }

    /// The trained model.
    #[must_use]
    pub fn into_model(self) -> MusicTransformer {
        self.model
    }
}

fn sequence<'a>(chunk: &'a Chunk<'_>, weight: f32) -> Sequence<'a> {
    Sequence {
        frames: &chunk.frames,
        history: chunk.history,
        labels: &chunk.example.labels,
        mask: &chunk.example.mask,
        state: chunk.state.as_deref(),
        weight,
    }
}

impl TrainEngine for CpuTrainer {
    fn batch(&self) -> usize {
        1
    }

    async fn step_batch(
        &mut self,
        chunks: &[Chunk<'_>],
        learning_rate: f32,
    ) -> Result<Vec<(f32, Vec<f32>)>, TrainError> {
        let weights = batch_weights(chunks)?;
        // Computed in fp32, so there is nothing to scale or run again.
        LossScale::new(false).step(|scale| {
            self.gradient.fill(0.0);
            let mut outcomes = Vec::with_capacity(chunks.len());
            for (chunk, &weight) in chunks.iter().zip(&weights) {
                let sequence = sequence(chunk, weight);
                let Outcome { loss, state } =
                    run(&self.model, &sequence, Some(&mut self.gradient))?;
                outcomes.push((loss, state));
            }
            let losses = outcomes.iter().map(|&(loss, _)| loss);
            let Some(factor) = update_factor(losses, grad_norm(&self.gradient), scale)? else {
                return Ok(None);
            };
            for g in &mut self.gradient {
                *g *= factor;
            }
            self.optimizer
                .update(self.model.weights_mut(), &self.gradient, learning_rate)?;
            let dtype = self.model.config().precision.dtype();
            self.optimizer.round_to(dtype, self.model.weights_mut());
            Ok(Some(outcomes))
        })
    }

    async fn evaluate(&mut self, chunk: &Chunk<'_>) -> Result<(f32, Vec<f32>), TrainError> {
        let Outcome { loss, state } = run(&self.model, &sequence(chunk, 1.0), None)?;
        if !loss.is_finite() {
            return Err(TrainError::Diverged);
        }
        Ok((loss, state))
    }

    async fn snapshot(&mut self) -> Result<(&MusicTransformer, &AdamW), TrainError> {
        Ok((&self.model, &self.optimizer))
    }

    fn steps(&self) -> u64 {
        self.optimizer.step
    }

    fn config(&self) -> GeneratorConfig {
        self.model.config().clone()
    }
}
