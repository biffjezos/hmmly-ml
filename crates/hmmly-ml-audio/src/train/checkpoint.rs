//! The optimizer's state as a file, tied to the weights it belongs to. Saved
//! next to the model, the two resume a run.

use std::io::{Read, Write};

use hmmly_ml_artifact::optimizer;
use hmmly_ml_artifact::stream::StreamError;
use hmmly_ml_ops::AdamW;

use crate::artifact::MusicTransformer;
use crate::stream::ArtifactError;

/// Writes `state`, which belongs to `model`'s weights, in the model's
/// precision, as [`hmmly_ml_artifact::optimizer`] has it.
///
/// # Errors
/// [`ArtifactError::Io`] if writing fails.
pub fn save_optimizer(
    state: &AdamW,
    model: &MusicTransformer,
    sink: impl Write,
) -> Result<(), ArtifactError> {
    let dtype = model.config().precision.dtype();
    Ok(optimizer::save(
        state,
        dtype,
        &model.weights_sha256(),
        sink,
    )?)
}

/// Reads the state saved for `model`.
///
/// # Errors
/// [`ArtifactError`] if the file is damaged, has another size or belongs to
/// other weights.
pub fn load_optimizer(model: &MusicTransformer, source: impl Read) -> Result<AdamW, ArtifactError> {
    let dtype = model.config().precision.dtype();
    optimizer::load(
        &model.weights_sha256(),
        model.weights().len(),
        dtype,
        source,
    )
    .map_err(|error| match error {
        StreamError::Header(why) if why == "step" => ArtifactError::Manifest("step"),
        error => error.into(),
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
