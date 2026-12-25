//! The optimizer's state as a file, tied to the weights it belongs to. Saved
//! next to the model, the two resume a run.

use std::io::{Read, Write};

use hmmly_ml_llm_ops::AdamW;
use hmmly_ml_llm_ops::number::{DType, size};
use serde::Deserialize;

use crate::artifact::MusicTransformer;
use crate::stream::{
    ArtifactError, digest, read_header_bytes, read_weights, write_header, write_values,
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

/// Writes `state`, which belongs to `model`'s weights, in the model's
/// precision; in a half format the second moment is its square root.
///
/// # Errors
/// [`ArtifactError::Io`] if writing fails.
pub fn save_optimizer(
    state: &AdamW,
    model: &MusicTransformer,
    mut sink: impl Write,
) -> Result<(), ArtifactError> {
    let precision = model.config().precision;
    let (dtype, name) = (precision.dtype(), precision.tensor_name());
    let bytes = state.first.len() * size(dtype);
    let second: Vec<f32> = match dtype {
        DType::F32 => state.second.clone(),
        DType::F16 | DType::Bf16 => state.second.iter().map(|v| v.sqrt()).collect(),
    };
    let header = serde_json::json!({
        "__metadata__": {
            "step": state.step.to_string(),
            "weights_sha256": model.weights_sha256(),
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

/// Reads the state saved for `model`.
///
/// # Errors
/// [`ArtifactError`] if the file is damaged, has another size or belongs to
/// other weights.
pub fn load_optimizer(
    model: &MusicTransformer,
    mut source: impl Read,
) -> Result<AdamW, ArtifactError> {
    let header: Header = serde_json::from_slice(&read_header_bytes(&mut source)?)
        .map_err(|e| ArtifactError::Header(e.to_string()))?;
    let metadata = header.metadata;
    if metadata.weights_sha256 != model.weights_sha256() {
        return Err(ArtifactError::Manifest("weights_sha256"));
    }
    let step = metadata
        .step
        .parse()
        .map_err(|_| ArtifactError::Manifest("step"))?;
    // The size comes from the model, not from the file.
    let count = model.weights().len();
    let dtype = model.config().precision.dtype();
    let first = read_weights(&mut source, dtype, count, &metadata.first_sha256)?;
    let mut second = read_weights(&mut source, dtype, count, &metadata.second_sha256)?;
    if dtype != DType::F32 {
        for value in &mut second {
            *value *= *value;
            // A finite root can have a square that is not.
            if !value.is_finite() {
                return Err(ArtifactError::NotFinite);
            }
        }
    }
    if source.read(&mut [0; 1])? != 0 {
        return Err(ArtifactError::Trailing);
    }
    Ok(AdamW {
        step,
        first,
        second,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Precision;
    use crate::test_support::tiny;

    #[test]
    fn the_state_comes_back_only_for_its_own_weights() {
        let model = tiny();
        let mut state = AdamW::new(model.weights().len()).unwrap();
        state.step = 7;
        state.first[3] = 0.5;
        state.second[4] = 0.25;
        let mut file = Vec::new();
        save_optimizer(&state, &model, &mut file).unwrap();
        assert_eq!(load_optimizer(&model, &file[..]).unwrap(), state);
        assert!(load_optimizer(&model, &file[..file.len() - 1]).is_err());
        let other = MusicTransformer::initialize("o", model.config().clone(), 1).unwrap();
        assert!(load_optimizer(&other, &file[..]).is_err());
        let last = file.len() - 1;
        file[last] ^= 1;
        assert!(load_optimizer(&model, &file[..]).is_err());
    }

    #[test]
    fn a_root_whose_square_is_infinite_is_refused() {
        let mut config = tiny().config().clone();
        config.precision = Precision::Bfloat16;
        let model = MusicTransformer::from_weights("b", config, tiny().weights().to_vec()).unwrap();
        let mut state = AdamW::new(model.weights().len()).unwrap();
        // The root of the largest f32 is finite, but bfloat16 rounds it up to
        // 2^64, whose square is not.
        state.second[0] = f32::MAX;
        let mut file = Vec::new();
        save_optimizer(&state, &model, &mut file).unwrap();
        assert!(matches!(
            load_optimizer(&model, &file[..]),
            Err(ArtifactError::NotFinite)
        ));
    }
}
