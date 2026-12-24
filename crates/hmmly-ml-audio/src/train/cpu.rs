//! Training on the CPU: the reference later kernels are checked against.

use hmmly_ml_llm_ops::{AdamW, clip_grad_norm};

use crate::artifact::{ArtifactError, MusicTransformer};
use crate::config::GeneratorConfig;

use super::backward::{Outcome, Sequence, run};
use super::{Chunk, MAX_GRADIENT_NORM, TrainEngine, TrainError};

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

fn sequence<'a>(chunk: &'a Chunk<'_>) -> Sequence<'a> {
    Sequence {
        frames: &chunk.frames,
        history: chunk.history,
        labels: &chunk.example.labels,
        mask: &chunk.example.mask,
        state: chunk.state.as_deref(),
    }
}

impl TrainEngine for CpuTrainer {
    fn step(
        &mut self,
        chunk: &Chunk<'_>,
        learning_rate: f32,
    ) -> Result<(f32, Vec<f32>), TrainError> {
        self.gradient.fill(0.0);
        let Outcome { loss, state } = run(&self.model, &sequence(chunk), Some(&mut self.gradient))?;
        let norm = clip_grad_norm(&mut self.gradient, MAX_GRADIENT_NORM);
        if !loss.is_finite() || !norm.is_finite() {
            return Err(TrainError::Diverged);
        }
        self.optimizer
            .update(self.model.weights_mut(), &self.gradient, learning_rate)?;
        let dtype = self.model.config().precision.dtype();
        self.optimizer.round_to(dtype, self.model.weights_mut());
        Ok((loss, state))
    }

    fn evaluate(&mut self, chunk: &Chunk<'_>) -> Result<(f32, Vec<f32>), TrainError> {
        let Outcome { loss, state } = run(&self.model, &sequence(chunk), None)?;
        if !loss.is_finite() {
            return Err(TrainError::Diverged);
        }
        Ok((loss, state))
    }

    fn snapshot(&mut self) -> Result<(&MusicTransformer, &AdamW), TrainError> {
        Ok((&self.model, &self.optimizer))
    }

    fn steps(&self) -> u64 {
        self.optimizer.step
    }

    fn config(&self) -> GeneratorConfig {
        self.model.config().clone()
    }
}
