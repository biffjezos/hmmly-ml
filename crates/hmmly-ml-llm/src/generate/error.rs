//! Why a generation is refused.

use std::fmt;

use hmmly_ml_ops::SampleError;

use crate::model::ModelError;

/// Why a generation is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerateError {
    /// The tokenizer is not of the model's vocabulary.
    Vocabulary,
    /// The repetition penalty is not a finite number above 0.
    Penalty,
    /// The sampler refuses its settings or the logits.
    Sample(SampleError),
    /// The model refuses.
    Model(ModelError),
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vocabulary => write!(f, "the tokenizer is not of the model's vocabulary"),
            Self::Penalty => write!(f, "the repetition penalty must be above 0"),
            Self::Sample(error) => write!(f, "{error}"),
            Self::Model(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for GenerateError {}

impl From<SampleError> for GenerateError {
    fn from(error: SampleError) -> Self {
        Self::Sample(error)
    }
}

impl From<ModelError> for GenerateError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}
