//! The JSON headers. They name each option by its id.

use hmmly_ml_ops::Activation;
use hmmly_ml_ops::number::DType;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::{CheckpointError, TrainingState};
use crate::config::{LayerSharing, ModelConfig};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    config: Config,
    step: u64,
    tokens_seen: u64,
    planned_steps: u64,
    plateau_scale: f32,
    dtype: String,
    tokenizer_bytes: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    num_layers: usize,
    hidden_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    context_len: usize,
    vocab_size: usize,
    rope_theta: f32,
    use_ple: bool,
    local_window: usize,
    layer_sharing: Sharing,
    activation: String,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Sharing {
    // With braces so that a field beside the tag is refused.
    Off {},
    UniformGroups {
        unique_layers: usize,
    },
    RecurrentCore {
        prelude_layers: usize,
        coda_layers: usize,
        core_loop_min: usize,
        core_loop_max: usize,
    },
}

/// What the optimizer's header holds.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Optimizer {
    pub step: u64,
    pub parameters: usize,
    /// The content hash of the model the state belongs to.
    pub model: String,
}

/// What the model's header holds.
pub(super) struct ModelHeader {
    pub config: ModelConfig,
    pub state: TrainingState,
    pub dtype: DType,
    pub tokenizer_bytes: usize,
}

const DTYPES: [(DType, &str); 3] = [
    (DType::F32, "f32"),
    (DType::F16, "f16"),
    (DType::Bf16, "bf16"),
];

pub(super) fn model_header(
    config: &ModelConfig,
    state: &TrainingState,
    dtype: DType,
    tokenizer_bytes: usize,
) -> Result<Vec<u8>, CheckpointError> {
    let layer_sharing = match config.layer_sharing {
        LayerSharing::Off => Sharing::Off {},
        LayerSharing::UniformGroups { unique_layers } => Sharing::UniformGroups { unique_layers },
        LayerSharing::RecurrentCore {
            prelude_layers,
            coda_layers,
            core_loop_min,
            core_loop_max,
        } => Sharing::RecurrentCore {
            prelude_layers,
            coda_layers,
            core_loop_min,
            core_loop_max,
        },
    };
    let name = DTYPES
        .iter()
        .find(|(d, _)| *d == dtype)
        .ok_or(CheckpointError::Header)?;
    write(&Model {
        config: Config {
            num_layers: config.num_layers,
            hidden_dim: config.hidden_dim,
            num_heads: config.num_heads,
            num_kv_heads: config.num_kv_heads,
            context_len: config.context_len,
            vocab_size: config.vocab_size,
            rope_theta: config.rope_theta,
            use_ple: config.use_ple,
            local_window: config.local_window,
            layer_sharing,
            activation: config.activation.id().to_owned(),
        },
        step: state.step,
        tokens_seen: state.tokens_seen,
        planned_steps: state.planned_steps,
        plateau_scale: state.plateau_scale,
        dtype: name.1.to_owned(),
        tokenizer_bytes,
    })
}

pub(super) fn read_model_header(bytes: &[u8]) -> Result<ModelHeader, CheckpointError> {
    let header: Model = read(bytes)?;
    let c = header.config;
    let layer_sharing = match c.layer_sharing {
        Sharing::Off {} => LayerSharing::Off,
        Sharing::UniformGroups { unique_layers } => LayerSharing::UniformGroups { unique_layers },
        Sharing::RecurrentCore {
            prelude_layers,
            coda_layers,
            core_loop_min,
            core_loop_max,
        } => LayerSharing::RecurrentCore {
            prelude_layers,
            coda_layers,
            core_loop_min,
            core_loop_max,
        },
    };
    let config = ModelConfig {
        num_layers: c.num_layers,
        hidden_dim: c.hidden_dim,
        num_heads: c.num_heads,
        num_kv_heads: c.num_kv_heads,
        context_len: c.context_len,
        vocab_size: c.vocab_size,
        rope_theta: c.rope_theta,
        use_ple: c.use_ple,
        local_window: c.local_window,
        layer_sharing,
        activation: Activation::from_id(&c.activation).ok_or(CheckpointError::Header)?,
    };
    let dtype = DTYPES
        .iter()
        .find(|(_, name)| *name == header.dtype)
        .ok_or(CheckpointError::Header)?;
    Ok(ModelHeader {
        config,
        state: TrainingState {
            step: header.step,
            tokens_seen: header.tokens_seen,
            planned_steps: header.planned_steps,
            plateau_scale: header.plateau_scale,
        },
        dtype: dtype.0,
        tokenizer_bytes: header.tokenizer_bytes,
    })
}

pub(super) fn optimizer_header(
    step: u64,
    parameters: usize,
    model: &str,
) -> Result<Vec<u8>, CheckpointError> {
    write(&Optimizer {
        step,
        parameters,
        model: model.to_owned(),
    })
}

pub(super) fn read_optimizer_header(bytes: &[u8]) -> Result<Optimizer, CheckpointError> {
    read(bytes)
}

fn write(header: &impl Serialize) -> Result<Vec<u8>, CheckpointError> {
    serde_json::to_vec(header).map_err(|_| CheckpointError::Header)
}

fn read<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, CheckpointError> {
    serde_json::from_slice(bytes).map_err(|_| CheckpointError::Header)
}
