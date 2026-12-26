//! Why a checkpoint is refused.

use std::fmt;

use hmmly_ml_artifact::stream::StreamError;
use hmmly_ml_ops::OpError;
use hmmly_tokenizer::TokenizerError;

use crate::model::ModelError;

/// Why a checkpoint is refused.
#[derive(Debug)]
pub enum CheckpointError {
    /// The artifact holds something else.
    Kind,
    /// The payload ends early.
    Truncated,
    /// The header is not the format: not JSON, a field missing or unknown, or
    /// an unknown id.
    Header,
    /// The values are not as many as the model's shape needs.
    Length,
    /// The tokenizer and the configuration disagree on the vocabulary.
    Vocabulary {
        /// The configured size.
        config: usize,
        /// The tokenizer's.
        tokenizer: usize,
    },
    /// A value of the training state is out of range.
    State,
    /// A stored value is not finite.
    NotFinite,
    /// The optimizer's state belongs to another model.
    OtherModel,
    /// Out of memory.
    Allocation,
    /// The optimizer's state cannot be read or written, or is damaged.
    Optimizer(StreamError),
    /// The model refuses the configuration or the weights.
    Model(ModelError),
    /// The tokenizer is not readable.
    Tokenizer(TokenizerError),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Kind => write!(f, "the artifact is not this kind of checkpoint"),
            Self::Truncated => write!(f, "the checkpoint ends early"),
            Self::Header => write!(f, "the checkpoint's header is not the format"),
            Self::Length => write!(f, "the checkpoint does not have the model's size"),
            Self::Vocabulary { config, tokenizer } => write!(
                f,
                "the model has a vocabulary of {config}, its tokenizer of {tokenizer}"
            ),
            Self::State => write!(f, "the training state is out of range"),
            Self::NotFinite => write!(f, "a stored value is not finite"),
            Self::OtherModel => write!(f, "the optimizer's state belongs to another model"),
            Self::Allocation => write!(f, "out of memory"),
            Self::Optimizer(error) => write!(f, "the optimizer's state: {error}"),
            Self::Model(error) => write!(f, "{error}"),
            Self::Tokenizer(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<ModelError> for CheckpointError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

impl From<TokenizerError> for CheckpointError {
    fn from(error: TokenizerError) -> Self {
        Self::Tokenizer(error)
    }
}

impl From<OpError> for CheckpointError {
    fn from(_: OpError) -> Self {
        Self::Allocation
    }
}

impl From<StreamError> for CheckpointError {
    fn from(error: StreamError) -> Self {
        match error {
            StreamError::OtherWeights => Self::OtherModel,
            StreamError::NotFinite => Self::NotFinite,
            StreamError::Memory => Self::Allocation,
            error => Self::Optimizer(error),
        }
    }
}
