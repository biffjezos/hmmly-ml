//! What the music Transformer's buffers take on a wgpu device: every storage
//! buffer the engine or the trainer makes, to the byte. Weights and moments
//! are held in the model's precision, everything else in `f32`. Not counted:
//! the driver's own memory, the few small buffers of each dispatch and read,
//! and an `EnCodec` decoder. The estimates for CUDA are
//! `hmmly_ml_audio::memory`'s.

use hmmly_ml_audio::config::{CODEBOOK_SIZE, ConfigError, GeneratorConfig};
use hmmly_ml_audio::generate::chunk_positions;
use hmmly_ml_audio::layout::Ranges;

use crate::gpu::words_of;
use crate::train::fields;

/// Elements one partial sum of squares covers.
pub(crate) const STRETCH: usize = 4096;

/// The sizes the estimates are made of.
struct Figures {
    hidden: usize,
    positions: usize,
    rows: usize,
    memory: usize,
    layers: usize,
    heads: usize,
    /// Where every matrix of the model lies.
    ranges: Ranges,
}

impl Figures {
    fn new(config: &GeneratorConfig) -> Result<Self, ConfigError> {
        // Checks the bounds that keep the products below small.
        config.parameter_count()?;
        let positions = chunk_positions(config);
        Ok(Self {
            hidden: config.hidden_size,
            positions,
            rows: positions.max(config.memory_tokens),
            memory: config.memory_tokens,
            layers: config.layers,
            heads: config.attention_heads,
            ranges: Ranges::new(config),
        })
    }

    /// The lengths of the output heads and of every block's matrices.
    fn transformer(&self) -> impl Iterator<Item = usize> {
        let blocks = self.ranges.blocks.iter().chain([&self.ranges.memory_block]);
        let heads = self.ranges.heads.iter().map(ExactSizeIterator::len);
        heads.chain(blocks.flat_map(|block| fields(block).map(ExactSizeIterator::len)))
    }

    /// The lengths of every matrix of the model.
    fn matrices(&self) -> impl Iterator<Item = usize> {
        [&self.ranges.embeddings, &self.ranges.memory_bank]
            .into_iter()
            .map(ExactSizeIterator::len)
            .chain(self.transformer())
    }

    /// The values of the rows a pass computes, turns included.
    fn pass(&self, ffn: usize) -> usize {
        let head_dim = self.hidden / self.heads;
        self.rows * head_dim + self.rows * (7 * self.hidden + 3 * ffn)
    }
}

/// The bytes of the storage buffers of a [`crate::WgpuEngine`].
///
/// # Errors
/// If the configuration is refused.
pub fn generation_bytes(config: &GeneratorConfig) -> Result<u64, ConfigError> {
    let f = Figures::new(config)?;
    let dtype = config.precision.dtype();
    let weights: usize = f.transformer().map(|len| words_of(len, dtype)).sum();
    let caches = 2 * f.hidden * (f.layers * f.positions + f.memory);
    let values = weights + f.pass(config.feed_forward_size) + caches + f.hidden + CODEBOOK_SIZE;
    Ok(values as u64 * 4)
}

/// The bytes of the storage buffers of a [`crate::WgpuTrainer`].
///
/// # Errors
/// If the configuration is refused.
pub fn training_bytes(config: &GeneratorConfig) -> Result<u64, ConfigError> {
    let f = Figures::new(config)?;
    let dtype = config.precision.dtype();
    let ffn = config.feed_forward_size;
    let frames = f.positions - f.memory;
    // Each matrix: weights and two moments as stored, its gradient in f32 and
    // the partial sums of its square.
    let model: usize = f
        .matrices()
        .map(|len| 3 * words_of(len, dtype) + len + len.div_ceil(STRETCH))
        .sum();
    let cache_and_inputs = f.rows * f.hidden * (2 + f.layers);
    let backward = f.rows * (9 * f.hidden + 3 * ffn + 3 * f.heads);
    let heads = frames * (3 * f.hidden + 2 * CODEBOOK_SIZE + 3);
    // The row tables and the previous state.
    let other = f.hidden + 1 + f.memory * f.hidden;
    let values = model + f.pass(ffn) + cache_and_inputs + backward + heads + other;
    Ok(values as u64 * 4)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use hmmly_ml_audio::check::{CASES, model};
    use hmmly_ml_audio::config::Precision;
    use pollster::block_on;

    use super::*;
    use crate::test_device::gpu;
    use crate::{WgpuEngine, WgpuTrainer};

    #[test]
    fn the_estimates_are_what_the_device_is_asked_for() {
        for case in &CASES {
            for precision in [Precision::Float32, Precision::Float16] {
                let model = model(case, precision).unwrap();
                let config = model.config().clone();
                let device = gpu();
                let made = device.made.clone();
                let engine = block_on(WgpuEngine::on(device, &model)).unwrap();
                assert_eq!(
                    made.load(Ordering::Relaxed),
                    generation_bytes(&config).unwrap(),
                    "{}",
                    case.name
                );
                drop(engine);
                let device = gpu();
                let made = device.made.clone();
                let trainer = block_on(WgpuTrainer::on(vec![device], model, None)).unwrap();
                assert_eq!(
                    made.load(Ordering::Relaxed),
                    training_bytes(&config).unwrap(),
                    "{}",
                    case.name
                );
                drop(trainer);
            }
        }
    }
}
