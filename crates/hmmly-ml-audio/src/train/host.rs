//! What a device trainer works out on the host: what a chunk must hold to be
//! put on a device, what its loss is weighted with and where the gradient at
//! its frames goes.

use hmmly_ml_llm_ops::AdamW;

use crate::artifact::ArtifactError;
use crate::config::{CODEBOOK_SIZE, CODEBOOKS, GeneratorConfig};
use crate::generate::chunk_positions;
use crate::model::Frame;

use super::{Chunk, Example, TrainError, check_example};

/// The optimizer of a run over `count` weights: the saved one of a run to
/// resume, or a new one.
///
/// # Errors
/// [`TrainError`] if the saved one has another size or memory is short.
pub fn resumed(optimizer: Option<AdamW>, count: usize) -> Result<AdamW, TrainError> {
    match optimizer {
        Some(state) if state.first.len() != count || state.second.len() != count => {
            Err(ArtifactError::Manifest("optimizer size").into())
        }
        Some(state) => Ok(state),
        None => Ok(AdamW::new(count)?),
    }
}

/// Refuses a chunk the model or a device's buffers cannot take; kernels index
/// rows of scores by the labels.
///
/// # Errors
/// [`TrainError::Data`] naming what is wrong.
pub fn check_chunk(chunk: &Chunk<'_>, config: &GeneratorConfig) -> Result<(), TrainError> {
    check_example(chunk.example, config)?;
    if chunk.history.checked_add(chunk.example.input.len()) != Some(chunk.frames.len())
        || chunk.frames.len() > chunk_positions(config) - config.memory_tokens
    {
        return Err(TrainError::Data("chunk length"));
    }
    if chunk
        .state
        .as_ref()
        .is_some_and(|s| s.len() != config.memory_tokens * config.hidden_size)
    {
        return Err(TrainError::Data("state length"));
    }
    Ok(())
}

/// What each row's cross entropy is multiplied by, so that the sum over rows
/// and codebooks is `factor` times the mean over the counted ones.
#[must_use]
pub fn row_weights(example: &Example, factor: f32) -> Vec<f32> {
    let counted = example.mask.iter().filter(|&&m| m).count();
    #[expect(clippy::cast_precision_loss, reason = "a chunk's few thousand frames")]
    let share = factor / (counted.max(1) * CODEBOOKS) as f32;
    let weight = |&m| if m { share } else { 0.0 };
    example.mask.iter().map(weight).collect()
}

/// Each row's label in codebook `book`. A row that does not count may hold
/// any label, so it gets the first.
#[must_use]
pub fn targets(example: &Example, book: usize) -> Vec<f32> {
    example
        .labels
        .iter()
        .zip(&example.mask)
        .map(|(label, &m)| if m { f32::from(label[book]) } else { 0.0 })
        .collect()
}

/// The gradient of the embedding tables, from the gradient at the rows of
/// `frames`, `hidden` wide each.
#[must_use]
pub fn embedding_gradient(frames: &[Frame], rows: &[f32], hidden: usize) -> Vec<f32> {
    let mut tables = vec![0.0; CODEBOOKS * CODEBOOK_SIZE * hidden];
    for (frame, row) in frames.iter().zip(rows.chunks_exact(hidden)) {
        for (book, &id) in frame.iter().enumerate() {
            let id = usize::from(id);
            if id < CODEBOOK_SIZE {
                let to = &mut tables[(book * CODEBOOK_SIZE + id) * hidden..][..hidden];
                for (to, &from) in to.iter_mut().zip(row) {
                    *to += from;
                }
            }
        }
    }
    tables
}
