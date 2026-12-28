//! Estimates of the card memory a music Transformer needs, for a caller to
//! refuse a model that cannot fit before starting on it.

use crate::config::{ConfigError, GeneratorConfig};
use hmmly_ml_ops::number::size;

/// The estimated GPU memory in bytes for one training step: weights, gradient
/// and two optimizer moments, activations, attention and a fixed allowance
/// for the GPU runtime.
///
/// # Errors
/// If the configuration is refused.
pub fn training_bytes(config: &GeneratorConfig) -> Result<u64, ConfigError> {
    let (weights, tokens) = (weight_bytes(config)?, tokens(config));
    let (d, f) = (config.hidden_size as u64, config.feed_forward_size as u64);
    let widest = d.saturating_mul(6).saturating_add(f.saturating_mul(3));
    let activations = product(&[tokens, widest, 8]).saturating_add(product(&[
        config.layers as u64,
        tokens,
        d,
        4,
    ]));
    Ok(weights
        .saturating_mul(4)
        .saturating_add(activations)
        .saturating_add(attention_bytes(config).saturating_mul(2))
        .saturating_add(1_200_000_000))
}

/// The estimated GPU memory in bytes for generation, including the `EnCodec`
/// decoder.
///
/// # Errors
/// If the configuration is refused.
pub fn generation_bytes(config: &GeneratorConfig) -> Result<u64, ConfigError> {
    let cache = product(&[
        config.layers as u64,
        2,
        tokens(config),
        config.hidden_size as u64,
        size(config.precision.dtype()) as u64,
    ]);
    Ok(weight_bytes(config)?
        .saturating_add(cache)
        .saturating_add(attention_bytes(config))
        .saturating_add(800_000_000))
}

fn weight_bytes(config: &GeneratorConfig) -> Result<u64, ConfigError> {
    // `parameter_count` checks that the weights' bytes fit.
    Ok(config.parameter_count()? * size(config.precision.dtype()) as u64)
}

// Training and generation each process at most context_frames of audio
// positions plus the recurrent memory bank. chunk_frames changes how that
// context is split between history and new frames, not the maximum positions.
fn tokens(config: &GeneratorConfig) -> u64 {
    (config.context_frames as u64).saturating_add(config.memory_tokens as u64)
}

/// Attention workspace for the worst case of a full score matrix.
fn attention_bytes(config: &GeneratorConfig) -> u64 {
    let tokens = tokens(config);
    product(&[tokens, tokens, config.attention_heads as u64, 4])
}

/// The product, or the largest number if it is more: such a model fits no
/// card.
fn product(factors: &[u64]) -> u64 {
    factors.iter().fold(1, |all, &f| all.saturating_mul(f))
}

#[cfg(test)]
mod tests {
    use crate::config::{Precision, Shape};

    use super::*;

    #[test]
    fn chunk_size_repartitions_context_without_changing_peak_memory_estimates() {
        let make = |chunk_frames| {
            GeneratorConfig::new(
                Shape {
                    layers: 12,
                    hidden_size: 512,
                    attention_heads: 8,
                    feed_forward_size: 2048,
                    context_frames: 2048,
                    chunk_frames,
                    memory_tokens: 32,
                },
                Precision::Bfloat16,
            )
        };
        let short = make(512);
        let longer = make(1024);
        assert_eq!(tokens(&short), 2080);
        assert_eq!(tokens(&longer), 2080);
        assert_eq!(training_bytes(&short), training_bytes(&longer));
        assert_eq!(generation_bytes(&short), generation_bytes(&longer));
    }

    /// The figures fahrstuhlmusik showed for its example model.
    #[test]
    fn the_estimates_are_the_ones_the_app_made() {
        let shape = Shape {
            layers: 12,
            hidden_size: 768,
            attention_heads: 12,
            feed_forward_size: 3072,
            context_frames: 4500,
            chunk_frames: 300,
            memory_tokens: 256,
        };
        let config = GeneratorConfig::new(shape, Precision::Float32);
        assert_eq!(weight_bytes(&config), Ok(516_765_696));
        let attention = 4756 * 4756 * 12 * 4;
        assert_eq!(
            generation_bytes(&config),
            Ok(516_765_696 + 350_650_368 + attention + 800_000_000)
        );
        assert_eq!(
            training_bytes(&config),
            Ok(516_765_696 * 4
                + 4756 * (6 * 768 + 3 * 3072) * 8
                + 12 * 4756 * 768 * 4
                + attention * 2
                + 1_200_000_000)
        );
    }
}
