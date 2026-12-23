//! The starting weights of a new model: the scheme
//! `seeded-xorshift64star-uniform-v1` fahrstuhlmusik's files name.

use crate::artifact::{ArtifactError, FullSongModel};
use crate::config::{CODEBOOK_SIZE, CODEBOOKS, GeneratorConfig};

const SCHEME: &str = "seeded-xorshift64star-uniform-v1";

impl FullSongModel {
    /// A new model: every matrix uniform in `±sqrt(2 / hidden_size)` from
    /// `seed` (0 counts as 1), every normalisation gain one.
    ///
    /// # Errors
    /// [`ArtifactError`] if the identifier or the configuration is refused or
    /// the weights cannot be allocated.
    pub fn initialize(
        model_id: &str,
        config: GeneratorConfig,
        seed: u64,
    ) -> Result<Self, ArtifactError> {
        let count =
            usize::try_from(config.parameter_count()?).map_err(|_| ArtifactError::Memory)?;
        let (d, f) = (config.hidden_size, config.feed_forward_size);
        let matrices = 4 * d * d + 3 * d * f;
        let block = matrices + 2 * d;
        let layers = 2 * CODEBOOKS * CODEBOOK_SIZE * d;
        let bank = layers + config.layers * block;
        let update = bank + config.memory_tokens * d;
        let gain = |i: usize| {
            (layers..bank).contains(&i) && (i - layers) % block >= matrices
                || i >= update && i - update >= matrices
        };
        #[expect(clippy::cast_precision_loss, reason = "a width of at most 4096")]
        let scale = (2.0 / d as f32).sqrt();
        let mut state = seed.max(1);
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(count)
            .map_err(|_| ArtifactError::Memory)?;
        weights.extend((0..count).map(|i| {
            if gain(i) {
                return 1.0;
            }
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
            #[expect(clippy::cast_precision_loss, reason = "24 bits")]
            let unit = bits as f32 / 16_777_215.0;
            (unit * 2.0 - 1.0) * scale
        }));
        let mut model = Self::from_weights(model_id, config, weights)?;
        model.set_initialization(SCHEME, seed);
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::load;
    use crate::test_support::tiny;

    #[test]
    fn a_seed_gives_one_model_with_unit_gains_that_survives_saving() {
        let config = tiny().config().clone();
        let model = FullSongModel::initialize("new", config.clone(), 3).unwrap();
        let again = FullSongModel::initialize("new", config, 3).unwrap();
        assert_eq!(model.weights(), again.weights());
        let layout = model.layout();
        for block in layout.blocks.iter().chain([&layout.memory_block]) {
            assert!(
                block
                    .norm1
                    .iter()
                    .chain(block.norm2)
                    .all(|&g| (g - 1.0).abs() < f32::EPSILON)
            );
            assert!(block.q.iter().chain(block.down).all(|w| w.abs() <= 0.708));
        }
        assert!(layout.memory_bank.iter().all(|w| w.abs() <= 0.708));
        let mut file = Vec::new();
        model.save(&mut file).unwrap();
        let loaded = load(&file[..]).unwrap();
        assert_eq!(loaded.weights(), model.weights());
        assert!((loaded.decode_scale() - model.decode_scale()).abs() < f32::EPSILON);
    }
}
