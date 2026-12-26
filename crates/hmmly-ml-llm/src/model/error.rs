//! Why the model refuses a call.

use std::fmt;

use hmmly_ml_ops::{ActivationError, LossError, OpError, RopeError};

use crate::config::ConfigError;

/// Why the model refuses a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    /// The configuration is not valid.
    Config(ConfigError),
    /// The weights, gradients, cache or layout do not have the shape of the
    /// configuration.
    Shape,
    /// No token, or more than the context holds.
    Length {
        /// The tokens given, or the position asked for.
        tokens: usize,
        /// The configured context length.
        context_len: usize,
    },
    /// A token id outside the vocabulary.
    Token {
        /// The id.
        id: u32,
        /// The configured vocabulary.
        vocab_size: usize,
    },
    /// An operation refused its input or could not allocate.
    Op(OpError),
    /// The rotary position embedding refused its input.
    Rope(RopeError),
    /// The activation refused its input.
    Activation(ActivationError),
    /// The loss refused its input.
    Loss(LossError),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => write!(f, "{error}"),
            Self::Shape => write!(f, "the data does not have the model's shape"),
            Self::Length {
                tokens,
                context_len,
            } => write!(f, "{tokens} tokens; the context holds 1 to {context_len}"),
            Self::Token { id, vocab_size } => {
                write!(f, "token {id} is outside the vocabulary of {vocab_size}")
            }
            Self::Op(error) => write!(f, "{error}"),
            Self::Rope(error) => write!(f, "{error}"),
            Self::Activation(error) => write!(f, "{error}"),
            Self::Loss(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for ModelError {}

macro_rules! from {
    ($($source:ty => $variant:ident),+) => {$(
        impl From<$source> for ModelError {
            fn from(error: $source) -> Self {
                Self::$variant(error)
            }
        }
    )+};
}

from!(
    ConfigError => Config,
    OpError => Op,
    RopeError => Rope,
    ActivationError => Activation,
    LossError => Loss
);
