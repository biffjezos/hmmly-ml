//! What both model files are read and written with: a bounded header, checked
//! values in little-endian order, and why a file is refused.

use std::io::Read;

use hmmly_ml_artifact::stream::StreamError;
use serde::Deserialize;

use crate::config::ConfigError;

pub(crate) use hmmly_ml_artifact::stream::{
    digest, hex, read_header_bytes, read_payload, read_values, read_weights, write_header,
    write_values,
};

/// Why a file is refused.
#[derive(Debug, thiserror::Error)]
pub enum ArtifactError {
    /// The file could not be read, or ends early.
    #[error("cannot read the artifact: {0}")]
    Io(#[from] std::io::Error),
    /// The header is too long, not JSON, or not of the expected shape.
    #[error("invalid header: {0}")]
    Header(String),
    /// The manifest states something unsupported or inconsistent.
    #[error("unsupported or inconsistent manifest field: {0}")]
    Manifest(&'static str),
    /// The configuration is refused.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The weights do not match the recorded hash.
    #[error("weight hash mismatch")]
    Hash,
    /// A weight is infinite or not a number.
    #[error("a weight is not finite")]
    NotFinite,
    /// Data follows the weights.
    #[error("data after the weights")]
    Trailing,
    /// The weights could not be allocated.
    #[error("not enough memory for the weights")]
    Memory,
}

impl From<StreamError> for ArtifactError {
    fn from(error: StreamError) -> Self {
        match error {
            StreamError::Io(error) => Self::Io(error),
            StreamError::Header(why) => Self::Header(why),
            StreamError::Hash => Self::Hash,
            StreamError::NotFinite => Self::NotFinite,
            StreamError::Trailing => Self::Trailing,
            StreamError::Memory => Self::Memory,
            StreamError::OtherWeights => Self::Manifest("weights_sha256"),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Tensor {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<u64>,
    pub(crate) data_offsets: [u64; 2],
}

/// 1 to 96 ASCII letters, digits, `-` or `_`.
pub(crate) fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 96
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

pub(crate) fn end(source: &mut impl Read) -> Result<(), ArtifactError> {
    Ok(hmmly_ml_artifact::stream::end(source)?)
}
