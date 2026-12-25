//! What both model files are read and written with: a bounded header, checked
//! values in little-endian order, and why a file is refused.

use std::io::{Read, Write};

use hmmly_ml_llm_ops::number::{DType, decode, encode, size};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::config::ConfigError;

/// Largest accepted file header.
pub const MAX_HEADER_BYTES: u64 = 64 * 1024;
const CHUNK_BYTES: usize = 64 * 1024;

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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Tensor {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<u64>,
    pub(crate) data_offsets: [u64; 2],
}

/// A safetensors header: its length, then the JSON.
pub(crate) fn write_header(
    sink: &mut impl Write,
    header: &serde_json::Value,
) -> Result<(), ArtifactError> {
    let header = header.to_string();
    if header.len() as u64 > MAX_HEADER_BYTES {
        return Err(ArtifactError::Header("too long".to_owned()));
    }
    sink.write_all(&(header.len() as u64).to_le_bytes())?;
    sink.write_all(header.as_bytes())?;
    Ok(())
}

/// Writes `values` in little-endian order.
pub(crate) fn write_values(
    sink: &mut impl Write,
    dtype: DType,
    values: &[f32],
) -> Result<(), ArtifactError> {
    let mut buffer = Vec::with_capacity(CHUNK_BYTES);
    for chunk in values.chunks(CHUNK_BYTES / size(dtype)) {
        buffer.clear();
        for &value in chunk {
            encode(dtype, value, &mut buffer);
        }
        sink.write_all(&buffer)?;
    }
    Ok(())
}

/// The SHA-256 of `values` as [`write_values`] writes them.
pub(crate) fn digest(dtype: DType, values: &[f32]) -> String {
    let mut hash = Sha256::new();
    let mut buffer = Vec::with_capacity(size(dtype));
    for &value in values {
        buffer.clear();
        encode(dtype, value, &mut buffer);
        hash.update(&buffer);
    }
    hex(&hash.finalize())
}

/// The JSON header of a safetensors stream, at most [`MAX_HEADER_BYTES`].
pub(crate) fn read_header_bytes(source: &mut impl Read) -> Result<Vec<u8>, ArtifactError> {
    let mut length = [0; 8];
    source.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    let too_long = || ArtifactError::Header("too long".to_owned());
    if length > MAX_HEADER_BYTES {
        return Err(too_long());
    }
    let mut bytes = vec![0; usize::try_from(length).map_err(|_| too_long())?];
    source.read_exact(&mut bytes)?;
    Ok(bytes)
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
    if source.read(&mut [0; 1])? != 0 {
        return Err(ArtifactError::Trailing);
    }
    Ok(())
}

/// Reads `count` weights, checking that each is finite and that they have
/// the hash `sha256`, and hands them to `each` in pieces, as bytes and as
/// values.
pub(crate) fn read_payload(
    source: &mut impl Read,
    dtype: DType,
    count: usize,
    sha256: &str,
    mut each: impl FnMut(&[u8], &[f32]) -> Result<(), ArtifactError>,
) -> Result<(), ArtifactError> {
    let mut hash = Sha256::new();
    let mut buffer = vec![0; CHUNK_BYTES];
    let mut values = Vec::with_capacity(CHUNK_BYTES / size(dtype));
    let mut left = count;
    while left > 0 {
        let take = left.min(CHUNK_BYTES / size(dtype));
        let chunk = &mut buffer[..take * size(dtype)];
        source.read_exact(chunk)?;
        hash.update(&*chunk);
        values.clear();
        values.extend(chunk.chunks_exact(size(dtype)).map(|v| decode(dtype, v)));
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ArtifactError::NotFinite);
        }
        each(chunk, &values)?;
        left -= take;
    }
    if hex(&hash.finalize()) != sha256 {
        return Err(ArtifactError::Hash);
    }
    Ok(())
}

/// Reads `count` finite values.
pub(crate) fn read_values(
    source: &mut impl Read,
    dtype: DType,
    count: usize,
) -> Result<Vec<f32>, ArtifactError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| ArtifactError::Memory)?;
    let mut buffer = vec![0; CHUNK_BYTES];
    while values.len() < count {
        let take = (count - values.len()).min(CHUNK_BYTES / size(dtype));
        let chunk = &mut buffer[..take * size(dtype)];
        source.read_exact(chunk)?;
        values.extend(chunk.chunks_exact(size(dtype)).map(|v| decode(dtype, v)));
        if values[values.len() - take..].iter().any(|v| !v.is_finite()) {
            return Err(ArtifactError::NotFinite);
        }
    }
    Ok(values)
}

/// [`read_values`] for weights that must have the hash `sha256`.
pub(crate) fn read_weights(
    source: &mut impl Read,
    dtype: DType,
    count: usize,
    sha256: &str,
) -> Result<Vec<f32>, ArtifactError> {
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(count)
        .map_err(|_| ArtifactError::Memory)?;
    read_payload(source, dtype, count, sha256, |_, values| {
        weights.extend_from_slice(values);
        Ok(())
    })?;
    Ok(weights)
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|b| [HEX[usize::from(b >> 4)], HEX[usize::from(b & 0x0f)]])
        .map(char::from)
        .collect()
}
