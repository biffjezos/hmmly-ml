//! Bounded `safetensors` streams: a header of at most [`MAX_HEADER_BYTES`], and
//! checked values in little-endian order, so that a file is never read whole.

use std::io::{Read, Write};

use hmmly_ml_ops::number::{DType, decode, encode, size};
use sha2::{Digest, Sha256};

/// Largest accepted file header.
pub const MAX_HEADER_BYTES: u64 = 64 * 1024;
const CHUNK_BYTES: usize = 64 * 1024;

/// Why a stream is refused.
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
    /// The file could not be read or written, or ends early.
    #[error("cannot read or write the file: {0}")]
    Io(#[from] std::io::Error),
    /// The header is too long, not JSON, or not of the expected shape.
    #[error("invalid header: {0}")]
    Header(String),
    /// The values do not have the recorded hash.
    #[error("hash mismatch")]
    Hash,
    /// A value is infinite or not a number.
    #[error("a value is not finite")]
    NotFinite,
    /// Data follows the values.
    #[error("data after the values")]
    Trailing,
    /// The values could not be allocated.
    #[error("not enough memory for the values")]
    Memory,
    /// An optimizer's state of other weights.
    #[error("the optimizer's state belongs to other weights")]
    OtherWeights,
}

/// A safetensors header: its length, then the JSON.
///
/// # Errors
/// [`StreamError`] if the header is too long or writing fails.
pub fn write_header(sink: &mut impl Write, header: &serde_json::Value) -> Result<(), StreamError> {
    let header = header.to_string();
    if header.len() as u64 > MAX_HEADER_BYTES {
        return Err(StreamError::Header("too long".to_owned()));
    }
    sink.write_all(&(header.len() as u64).to_le_bytes())?;
    sink.write_all(header.as_bytes())?;
    Ok(())
}

/// Writes `values` in little-endian order.
///
/// # Errors
/// [`StreamError::Io`] if writing fails.
pub fn write_values(
    sink: &mut impl Write,
    dtype: DType,
    values: &[f32],
) -> Result<(), StreamError> {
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
#[must_use]
pub fn digest(dtype: DType, values: &[f32]) -> String {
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
///
/// # Errors
/// [`StreamError`] if it is longer, or cannot be read.
pub fn read_header_bytes(source: &mut impl Read) -> Result<Vec<u8>, StreamError> {
    let mut length = [0; 8];
    source.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    let too_long = || StreamError::Header("too long".to_owned());
    if length > MAX_HEADER_BYTES {
        return Err(too_long());
    }
    let mut bytes = vec![0; usize::try_from(length).map_err(|_| too_long())?];
    source.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// Reads `count` weights, checking that each is finite and that they have
/// the hash `sha256`, and hands them to `each` in pieces, as bytes and as
/// values.
///
/// # Errors
/// [`StreamError`] if the values cannot be read, are not finite or have
/// another hash, or what `each` returns.
pub fn read_payload<E: From<StreamError>>(
    source: &mut impl Read,
    dtype: DType,
    count: usize,
    sha256: &str,
    mut each: impl FnMut(&[u8], &[f32]) -> Result<(), E>,
) -> Result<(), E> {
    let mut hash = Sha256::new();
    let mut buffer = vec![0; CHUNK_BYTES];
    let mut values = Vec::with_capacity(CHUNK_BYTES / size(dtype));
    let mut left = count;
    while left > 0 {
        let take = left.min(CHUNK_BYTES / size(dtype));
        let chunk = &mut buffer[..take * size(dtype)];
        source.read_exact(chunk).map_err(StreamError::from)?;
        hash.update(&*chunk);
        values.clear();
        values.extend(chunk.chunks_exact(size(dtype)).map(|v| decode(dtype, v)));
        if values.iter().any(|value| !value.is_finite()) {
            return Err(StreamError::NotFinite.into());
        }
        each(chunk, &values)?;
        left -= take;
    }
    if hex(&hash.finalize()) != sha256 {
        return Err(StreamError::Hash.into());
    }
    Ok(())
}

/// Reads `count` finite values.
///
/// # Errors
/// [`StreamError`] if they cannot be read or held, or are not finite.
pub fn read_values(
    source: &mut impl Read,
    dtype: DType,
    count: usize,
) -> Result<Vec<f32>, StreamError> {
    // `count` is a file's word: room is made for what arrives, not for it.
    let mut values = Vec::new();
    let mut buffer = vec![0; CHUNK_BYTES];
    while values.len() < count {
        let take = (count - values.len()).min(CHUNK_BYTES / size(dtype));
        let chunk = &mut buffer[..take * size(dtype)];
        source.read_exact(chunk)?;
        values.try_reserve(take).map_err(|_| StreamError::Memory)?;
        values.extend(chunk.chunks_exact(size(dtype)).map(|v| decode(dtype, v)));
        if values[values.len() - take..].iter().any(|v| !v.is_finite()) {
            return Err(StreamError::NotFinite);
        }
    }
    Ok(values)
}

/// [`read_values`] for weights that must have the hash `sha256`.
///
/// # Errors
/// As [`read_values`], and [`StreamError::Hash`].
pub fn read_weights(
    source: &mut impl Read,
    dtype: DType,
    count: usize,
    sha256: &str,
) -> Result<Vec<f32>, StreamError> {
    let mut weights = Vec::new();
    read_payload::<StreamError>(source, dtype, count, sha256, |_, values| {
        weights
            .try_reserve(values.len())
            .map_err(|_| StreamError::Memory)?;
        weights.extend_from_slice(values);
        Ok(())
    })?;
    Ok(weights)
}

/// Lowercase hex.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|b| [HEX[usize::from(b >> 4)], HEX[usize::from(b & 0x0f)]])
        .map(char::from)
        .collect()
}

/// Whether anything is left of `source`.
///
/// # Errors
/// [`StreamError::Trailing`] if something is.
pub fn end(source: &mut impl Read) -> Result<(), StreamError> {
    if source.read(&mut [0; 1])? != 0 {
        return Err(StreamError::Trailing);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_count_no_file_holds_is_an_error_not_an_allocation() {
        let mut source: &[u8] = &[0; 8];
        assert!(matches!(
            read_values(&mut source, DType::F32, usize::MAX),
            Err(StreamError::Io(_))
        ));
    }

    #[test]
    fn weights_must_be_complete_finite_and_match_their_hash() {
        let bytes: Vec<u8> = [1.0f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let sha256 = hex(&Sha256::digest(&bytes));
        assert_eq!(
            read_weights(&mut &bytes[..], DType::F32, 2, &sha256).unwrap(),
            [1.0, -2.0]
        );
        assert!(matches!(
            read_weights(&mut &bytes[..7], DType::F32, 2, &sha256),
            Err(StreamError::Io(_))
        ));
        assert!(matches!(
            read_weights(&mut &bytes[..], DType::F32, 2, "0"),
            Err(StreamError::Hash)
        ));
        let nan = f32::NAN.to_le_bytes();
        assert!(matches!(
            read_weights(&mut &nan[..], DType::F32, 1, ""),
            Err(StreamError::NotFinite)
        ));
    }
}
