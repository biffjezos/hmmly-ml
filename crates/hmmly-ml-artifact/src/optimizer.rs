//! The optimizer's state as a file, for every model: a `safetensors` stream of
//! the two moments, tied to the weights they belong to. In a half format the
//! second moment is its square root, whose range half formats hold.

use std::io::{Read, Write};

use hmmly_ml_ops::AdamW;
use hmmly_ml_ops::number::{DType, size};
use hmmly_ml_ops::stored_second;
use serde::Deserialize;

use crate::stream::{
    StreamError, digest, end, read_header_bytes, read_weights, write_header, write_values,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    #[serde(rename = "__metadata__")]
    metadata: Metadata,
    #[serde(rename = "first")]
    _first: serde_json::Value,
    #[serde(rename = "second")]
    _second: serde_json::Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    step: String,
    weights_sha256: String,
    first_sha256: String,
    second_sha256: String,
}

fn name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::Bf16 => "BF16",
    }
}

/// Writes `state` in `dtype`. `weights_sha256` names what it belongs to.
///
/// # Errors
/// [`StreamError::Io`] if writing fails.
pub fn save(
    state: &AdamW,
    dtype: DType,
    weights_sha256: &str,
    mut sink: impl Write,
) -> Result<(), StreamError> {
    let second = stored_second(dtype, &state.second);
    let name = name(dtype);
    let bytes = state.first.len() * size(dtype);
    let header = serde_json::json!({
        "__metadata__": {
            "step": state.step.to_string(),
            "weights_sha256": weights_sha256,
            "first_sha256": digest(dtype, &state.first),
            "second_sha256": digest(dtype, &second),
        },
        "first": {"dtype": name, "shape": [state.first.len()], "data_offsets": [0, bytes]},
        "second": {"dtype": name, "shape": [state.second.len()], "data_offsets": [bytes, 2 * bytes]},
    });
    write_header(&mut sink, &header)?;
    write_values(&mut sink, dtype, &state.first)?;
    write_values(&mut sink, dtype, &second)
}

/// Reads the state of the `parameters` weights named `weights_sha256`, saved
/// in `dtype`. The size comes from the caller's model, not from the file.
///
/// # Errors
/// [`StreamError`] if the file is damaged, has another size or format, or
/// belongs to other weights.
pub fn load(
    weights_sha256: &str,
    parameters: usize,
    dtype: DType,
    mut source: impl Read,
) -> Result<AdamW, StreamError> {
    let header: Header = serde_json::from_slice(&read_header_bytes(&mut source)?)
        .map_err(|error| StreamError::Header(error.to_string()))?;
    let metadata = header.metadata;
    if metadata.weights_sha256 != weights_sha256 {
        return Err(StreamError::OtherWeights);
    }
    let step = metadata
        .step
        .parse()
        .map_err(|_| StreamError::Header("step".to_owned()))?;
    let first = read_weights(&mut source, dtype, parameters, &metadata.first_sha256)?;
    let mut second = read_weights(&mut source, dtype, parameters, &metadata.second_sha256)?;
    if dtype != DType::F32 {
        for value in &mut second {
            *value *= *value;
            // A finite root can have a square that is not.
            if !value.is_finite() {
                return Err(StreamError::NotFinite);
            }
        }
    }
    end(&mut source)?;
    Ok(AdamW {
        step,
        first,
        second,
    })
}
