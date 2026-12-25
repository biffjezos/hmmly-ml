//! The shape of a music Transformer, with the bounds that make a shape read
//! from a file safe to size buffers from.

use hmmly_ml_llm_ops::number::DType;
use serde::{Deserialize, Serialize};

/// The one architecture this crate knows.
pub const ARCHITECTURE_ID: &str = "music-transformer-v1";
/// The audio codec whose tokens the model predicts.
pub const CODEC_ID: &str = "facebook/encodec_48khz";
/// Version of the codec's token format.
pub const CODEC_FORMAT_VERSION: u32 = 1;
/// Codebooks per frame.
pub const CODEBOOKS: usize = 4;
/// Entries per codebook; also the BOS id.
pub const CODEBOOK_SIZE: usize = 1024;
/// Frames per second of audio.
pub const FRAME_RATE: u32 = 150;
/// Sample rate of the decoded stereo audio.
pub const SAMPLE_RATE: u32 = 48_000;

/// Most transformer layers.
pub const MAX_LAYERS: usize = 48;
/// Widest model.
pub const MAX_HIDDEN_SIZE: usize = 4096;
/// Most frames of context: two minutes.
pub const MAX_CONTEXT_FRAMES: usize = 18_000;
/// Most memory tokens.
pub const MAX_MEMORY_TOKENS: usize = 4096;
/// Most parameters: 520 MB of `f32` weights.
pub const MAX_PARAMETERS: u64 = 130_000_000;

/// The numeric type the weights are stored in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// 32-bit floats.
    Float32,
    /// 16-bit floats, for Volta and Turing tensor cores.
    Float16,
    /// bfloat16, for Ampere and newer tensor cores.
    Bfloat16,
}

impl Precision {
    /// The format to create a model in on a device that computes with
    /// `dtypes`: bfloat16 where it has it, else fp16, else fp32.
    #[must_use]
    pub fn best(dtypes: &[DType]) -> Self {
        [(DType::Bf16, Self::Bfloat16), (DType::F16, Self::Float16)]
            .into_iter()
            .find(|(dtype, _)| dtypes.contains(dtype))
            .map_or(Self::Float32, |(_, precision)| precision)
    }

    /// The number format.
    #[must_use]
    pub fn dtype(self) -> DType {
        match self {
            Self::Float32 => DType::F32,
            Self::Float16 => DType::F16,
            Self::Bfloat16 => DType::Bf16,
        }
    }

    /// The format's name in a safetensors file.
    pub(crate) fn tensor_name(self) -> &'static str {
        match self {
            Self::Float32 => "F32",
            Self::Float16 => "F16",
            Self::Bfloat16 => "BF16",
        }
    }
}

/// The sizes of a model, which its creator states. None has a default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    /// Transformer layers.
    pub layers: usize,
    /// Residual width.
    pub hidden_size: usize,
    /// Attention heads.
    pub attention_heads: usize,
    /// Width of the feed-forward block.
    pub feed_forward_size: usize,
    /// Frames of context.
    pub context_frames: usize,
    /// Frames generated per chunk.
    pub chunk_frames: usize,
    /// Tokens of recurrent memory.
    pub memory_tokens: usize,
}

/// A model's configuration as the artifact states it. Call
/// [`GeneratorConfig::parameter_count`] before using any size from it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneratorConfig {
    /// Must be [`ARCHITECTURE_ID`].
    pub architecture_id: String,
    /// Must be [`CODEC_ID`].
    pub codec_id: String,
    /// Must be [`CODEC_FORMAT_VERSION`].
    pub codec_format_version: u32,
    /// Must be [`SAMPLE_RATE`].
    pub sample_rate: u32,
    /// Must be [`CODEBOOKS`].
    pub codebook_count: usize,
    /// Must be [`CODEBOOK_SIZE`].
    pub codebook_size: usize,
    /// Must be [`FRAME_RATE`].
    pub code_frame_rate: u32,
    /// Transformer layers.
    pub layers: usize,
    /// Residual width.
    pub hidden_size: usize,
    /// Attention heads; divides `hidden_size` into even-sized heads.
    pub attention_heads: usize,
    /// Width of the feed-forward block.
    pub feed_forward_size: usize,
    /// Frames of context.
    pub context_frames: usize,
    /// Frames generated per chunk.
    pub chunk_frames: usize,
    /// Tokens of recurrent memory.
    pub memory_tokens: usize,
    /// Storage type of the weights.
    pub precision: Precision,
}

/// Why a configuration is refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// The architecture or codec is not the supported one.
    #[error("unsupported architecture or codec: {0}")]
    Unsupported(&'static str),
    /// A size is outside its range.
    #[error("{0} is out of range")]
    OutOfRange(&'static str),
    /// The model has more than [`MAX_PARAMETERS`] parameters.
    #[error("the model has too many parameters")]
    TooLarge,
}

impl GeneratorConfig {
    /// A configuration of this shape for the one architecture and codec,
    /// with its weights stored as `precision`. Not yet checked: see
    /// [`GeneratorConfig::parameter_count`].
    #[must_use]
    pub fn new(shape: Shape, precision: Precision) -> Self {
        Self {
            architecture_id: ARCHITECTURE_ID.to_owned(),
            codec_id: CODEC_ID.to_owned(),
            codec_format_version: CODEC_FORMAT_VERSION,
            sample_rate: SAMPLE_RATE,
            codebook_count: CODEBOOKS,
            codebook_size: CODEBOOK_SIZE,
            code_frame_rate: FRAME_RATE,
            layers: shape.layers,
            hidden_size: shape.hidden_size,
            attention_heads: shape.attention_heads,
            feed_forward_size: shape.feed_forward_size,
            context_frames: shape.context_frames,
            chunk_frames: shape.chunk_frames,
            memory_tokens: shape.memory_tokens,
            precision,
        }
    }

    /// Checks every field and returns the number of parameters: embeddings
    /// and output heads, the blocks, the memory bank and the memory update
    /// block.
    ///
    /// # Errors
    /// The first rule the configuration breaks.
    pub fn parameter_count(&self) -> Result<u64, ConfigError> {
        self.check_fixed_fields()?;
        self.check_sizes()?;
        // Every factor is bounded above, so nothing here can overflow u64.
        let [d, f, layers, memory] = [
            self.hidden_size,
            self.feed_forward_size,
            self.layers,
            self.memory_tokens,
        ]
        .map(|v| v as u64);
        let tables = 2 * CODEBOOKS as u64 * CODEBOOK_SIZE as u64 * d;
        let block = 4 * d * d + 3 * d * f + 2 * d;
        let total = tables + (layers + 1) * block + memory * d;
        if total > MAX_PARAMETERS {
            return Err(ConfigError::TooLarge);
        }
        Ok(total)
    }

    fn check_fixed_fields(&self) -> Result<(), ConfigError> {
        let fixed = [
            (self.architecture_id == ARCHITECTURE_ID, "architecture_id"),
            (self.codec_id == CODEC_ID, "codec_id"),
            (
                self.codec_format_version == CODEC_FORMAT_VERSION,
                "codec_format_version",
            ),
            (self.sample_rate == SAMPLE_RATE, "sample_rate"),
            (self.codebook_count == CODEBOOKS, "codebook_count"),
            (self.codebook_size == CODEBOOK_SIZE, "codebook_size"),
            (self.code_frame_rate == FRAME_RATE, "code_frame_rate"),
        ];
        match fixed.iter().find(|(ok, _)| !ok) {
            Some((_, field)) => Err(ConfigError::Unsupported(field)),
            None => Ok(()),
        }
    }

    fn check_sizes(&self) -> Result<(), ConfigError> {
        let range = |ok: bool, field| {
            if ok {
                Ok(())
            } else {
                Err(ConfigError::OutOfRange(field))
            }
        };
        range((1..=MAX_LAYERS).contains(&self.layers), "layers")?;
        range(
            (2..=MAX_HIDDEN_SIZE).contains(&self.hidden_size),
            "hidden_size",
        )?;
        range(
            self.attention_heads != 0
                && self.hidden_size.is_multiple_of(self.attention_heads)
                && (self.hidden_size / self.attention_heads).is_multiple_of(2),
            "attention_heads",
        )?;
        range(
            (self.hidden_size..=self.hidden_size * 8).contains(&self.feed_forward_size),
            "feed_forward_size",
        )?;
        range(
            (1..=MAX_CONTEXT_FRAMES).contains(&self.context_frames),
            "context_frames",
        )?;
        range(
            (1..=self.context_frames).contains(&self.chunk_frames),
            "chunk_frames",
        )?;
        range(
            (1..=MAX_MEMORY_TOKENS).contains(&self.memory_tokens),
            "memory_tokens",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> GeneratorConfig {
        let shape = Shape {
            layers: 12,
            hidden_size: 768,
            attention_heads: 12,
            feed_forward_size: 3072,
            context_frames: 4500,
            chunk_frames: 300,
            memory_tokens: 256,
        };
        GeneratorConfig::new(shape, Precision::Float32)
    }

    #[test]
    fn the_largest_preset_fits_the_parameter_limit() {
        // 8 tables of 1024 x 768, 13 blocks and a 256 x 768 memory bank.
        let block = 4 * 768 * 768 + 3 * 768 * 3072 + 2 * 768;
        let expected = 8 * 1024 * 768 + 13 * block + 256 * 768;
        assert_eq!(base().parameter_count(), Ok(expected));
    }

    #[test]
    fn sizes_out_of_range_and_foreign_codecs_are_refused() {
        type Change = fn(&mut GeneratorConfig);
        let cases: [(Change, &str); 10] = [
            (|c| c.layers = usize::MAX, "layers"),
            (|c| c.hidden_size = usize::MAX, "hidden_size"),
            (|c| c.attention_heads = 0, "attention_heads"),
            (|c| c.attention_heads = 768, "attention_heads"),
            (|c| c.feed_forward_size = usize::MAX, "feed_forward_size"),
            (|c| c.context_frames = 18_001, "context_frames"),
            (|c| c.chunk_frames = 0, "chunk_frames"),
            (|c| c.chunk_frames = 4501, "chunk_frames"),
            (|c| c.memory_tokens = 4097, "memory_tokens"),
            (|c| c.memory_tokens = 0, "memory_tokens"),
        ];
        for (change, field) in cases {
            let mut config = base();
            change(&mut config);
            assert_eq!(
                config.parameter_count(),
                Err(ConfigError::OutOfRange(field))
            );
        }
        let mut config = base();
        config.codec_id = "other".to_owned();
        assert_eq!(
            config.parameter_count(),
            Err(ConfigError::Unsupported("codec_id"))
        );
        let mut config = base();
        config.layers = 48;
        assert_eq!(config.parameter_count(), Err(ConfigError::TooLarge));
    }
}
