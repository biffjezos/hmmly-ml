//! A model in the artifact envelope of `hmmly-ml-artifact`: its shape, its
//! tokenizer and its weights in one file, so that weights are never run with
//! another vocabulary. The optimizer's state is a second artifact, tied to the
//! model it belongs to.
//!
//! The envelope hashes the payload, so everything read back is in the payload:
//!
//! ```text
//! model      u32 LE n | n bytes of JSON | tokenizer (.tok) | weights
//! optimizer  u32 LE n | n bytes of JSON | first moment | second moment
//! ```
//!
//! Every field is required and nothing unknown is accepted.

mod error;
#[cfg(test)]
mod tests;
mod wire;

use std::collections::BTreeMap;

use hmmly_compute_cpu::reserve_f32;
use hmmly_ml_artifact::{ModelArtifact, content_hash};
use hmmly_ml_ops::AdamW;
use hmmly_ml_ops::number::{DType, decode, encode, size};
use hmmly_tokenizer::Tokenizer;

pub use error::CheckpointError;

use crate::config::ModelConfig;
use crate::model::ModelWeights;

/// The artifact kind of a model.
pub const MODEL_KIND: &str = "hmmly-llm";
/// The artifact kind of an optimizer state.
pub const OPTIMIZER_KIND: &str = "hmmly-llm-optimizer";

/// Room left before a payload for the envelope, so that
/// [`ModelArtifact::into_bytes`] does not copy it.
const ENVELOPE_ROOM: usize = 1024;

/// Where a model is in its training, so that a resumed run goes on with the
/// same schedule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainingState {
    /// Steps taken in the model's lifetime.
    pub step: u64,
    /// Tokens trained on in the model's lifetime; a step is a batch of any
    /// size, so the step count does not say this.
    pub tokens_seen: u64,
    /// The schedule's planned total steps, 0 when none is set.
    pub planned_steps: u64,
    /// The plateau cut of the learning rate, 1 for none.
    pub plateau_scale: f32,
}

impl Default for TrainingState {
    fn default() -> Self {
        Self {
            step: 0,
            tokens_seen: 0,
            planned_steps: 0,
            plateau_scale: 1.0,
        }
    }
}

/// A model read back.
pub struct Checkpoint {
    /// Its shape.
    pub config: ModelConfig,
    /// Its weights.
    pub weights: ModelWeights,
    /// The tokenizer the weights were trained with.
    pub tokenizer: Tokenizer,
    /// Where its training is.
    pub state: TrainingState,
    /// The format the weights were stored in.
    pub dtype: DType,
}

/// Packs a model. `dtype` is [`DType::F32`] to resume training from, or a
/// half format to ship. [`ModelArtifact::into_bytes`] gives the file.
///
/// # Errors
/// [`CheckpointError`] for weights that are not the shape of `config`, a
/// tokenizer of another vocabulary, a plateau scale that is not above 0, or a
/// payload that cannot be allocated.
pub fn pack_model(
    id: &str,
    version: u32,
    config: &ModelConfig,
    weights: &ModelWeights,
    tokenizer: &Tokenizer,
    state: &TrainingState,
    dtype: DType,
) -> Result<ModelArtifact, CheckpointError> {
    weights.check(config)?;
    check_vocabulary(config, tokenizer)?;
    check_state(state)?;
    let tokens = tokenizer.to_bytes();
    let header = wire::model_header(config, state, dtype, tokens.len())?;
    let values = weights.tensors().flatten().copied();
    let mut payload = payload(&header, &tokens, weights.param_count(), dtype)?;
    values.for_each(|v| encode(dtype, v, &mut payload));
    Ok(artifact(id, version, MODEL_KIND, payload))
}

/// Reads a model that [`ModelArtifact::decode`] has verified.
///
/// # Errors
/// [`CheckpointError`] for another kind of artifact, a payload that is not the
/// format, a configuration that is not valid, a tokenizer of another
/// vocabulary, or weights of another size or not finite.
pub fn unpack_model(artifact: &ModelArtifact) -> Result<Checkpoint, CheckpointError> {
    let (header, rest) = split(artifact, MODEL_KIND)?;
    let header = wire::read_model_header(header)?;
    let (tokens, stored) = rest
        .split_at_checked(header.tokenizer_bytes)
        .ok_or(CheckpointError::Truncated)?;
    check_state(&header.state)?;
    // The size is checked before anything of that size is allocated.
    let count = ModelWeights::count(&header.config)?;
    if count.checked_mul(size(header.dtype)) != Some(stored.len()) {
        return Err(CheckpointError::Length);
    }
    let tokenizer = Tokenizer::from_bytes(tokens)?;
    check_vocabulary(&header.config, &tokenizer)?;
    let mut weights = ModelWeights::zeros(&header.config)?;
    let values = stored.chunks_exact(size(header.dtype));
    for (value, bytes) in weights.tensors_mut().flatten().zip(values) {
        *value = finite(decode(header.dtype, bytes))?;
    }
    Ok(Checkpoint {
        config: header.config,
        weights,
        tokenizer,
        state: header.state,
        dtype: header.dtype,
    })
}

/// Packs the optimizer's state of `model`, in f32. It is twice the weights, so
/// it is not part of the model's file.
///
/// # Errors
/// [`CheckpointError`] if the moments differ in length or the payload cannot
/// be allocated.
pub fn pack_optimizer(
    id: &str,
    version: u32,
    model: &ModelArtifact,
    optimizer: &AdamW,
) -> Result<ModelArtifact, CheckpointError> {
    let count = optimizer.first.len();
    if optimizer.second.len() != count {
        return Err(CheckpointError::Length);
    }
    let header = wire::optimizer_header(optimizer.step, count, &model.header().content_hash)?;
    let values = count.checked_mul(2).ok_or(CheckpointError::Length)?;
    let mut payload = payload(&header, &[], values, DType::F32)?;
    for &value in optimizer.first.iter().chain(&optimizer.second) {
        encode(DType::F32, value, &mut payload);
    }
    Ok(artifact(id, version, OPTIMIZER_KIND, payload))
}

/// Reads the optimizer's state saved for `model`.
///
/// # Errors
/// [`CheckpointError`] for another kind of artifact, a state of another model,
/// or moments of another size or not finite.
pub fn unpack_optimizer(
    artifact: &ModelArtifact,
    model: &ModelArtifact,
) -> Result<AdamW, CheckpointError> {
    let (header, stored) = split(artifact, OPTIMIZER_KIND)?;
    let header = wire::read_optimizer_header(header)?;
    if header.model != content_hash(model.payload()) {
        return Err(CheckpointError::OtherModel);
    }
    if header.parameters.checked_mul(8) != Some(stored.len()) {
        return Err(CheckpointError::Length);
    }
    let (first, second) = stored.split_at(stored.len() / 2);
    let moment = |bytes: &[u8]| -> Result<Vec<f32>, CheckpointError> {
        let mut values = reserve_f32(header.parameters)?;
        for value in bytes.chunks_exact(4) {
            values.push(finite(decode(DType::F32, value))?);
        }
        Ok(values)
    };
    Ok(AdamW {
        step: header.step,
        first: moment(first)?,
        second: moment(second)?,
    })
}

/// The header and `between`, with room for `values` values after them.
fn payload(
    header: &[u8],
    between: &[u8],
    values: usize,
    dtype: DType,
) -> Result<Vec<u8>, CheckpointError> {
    let length = u32::try_from(header.len()).map_err(|_| CheckpointError::Length)?;
    let total = values
        .checked_mul(size(dtype))
        .and_then(|n| n.checked_add(4 + header.len() + between.len() + ENVELOPE_ROOM))
        .ok_or(CheckpointError::Length)?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| CheckpointError::Allocation)?;
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(header);
    out.extend_from_slice(between);
    Ok(out)
}

fn artifact(id: &str, version: u32, kind: &str, payload: Vec<u8>) -> ModelArtifact {
    ModelArtifact::new(id, version, kind, BTreeMap::new(), payload)
}

/// The JSON header of a payload of the given kind, and what follows it.
fn split<'a>(
    artifact: &'a ModelArtifact,
    kind: &str,
) -> Result<(&'a [u8], &'a [u8]), CheckpointError> {
    if artifact.header().kind != kind {
        return Err(CheckpointError::Kind);
    }
    let (length, rest) = artifact
        .payload()
        .split_first_chunk::<4>()
        .ok_or(CheckpointError::Truncated)?;
    usize::try_from(u32::from_le_bytes(*length))
        .ok()
        .and_then(|n| rest.split_at_checked(n))
        .ok_or(CheckpointError::Truncated)
}

fn check_vocabulary(config: &ModelConfig, tokenizer: &Tokenizer) -> Result<(), CheckpointError> {
    if tokenizer.vocab_size() == config.vocab_size {
        Ok(())
    } else {
        Err(CheckpointError::Vocabulary {
            config: config.vocab_size,
            tokenizer: tokenizer.vocab_size(),
        })
    }
}

fn check_state(state: &TrainingState) -> Result<(), CheckpointError> {
    if state.plateau_scale.is_finite() && state.plateau_scale > 0.0 {
        Ok(())
    } else {
        Err(CheckpointError::State)
    }
}

fn finite(value: f32) -> Result<f32, CheckpointError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CheckpointError::NotFinite)
    }
}
