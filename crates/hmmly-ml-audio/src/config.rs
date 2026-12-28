//! The shape of a music Transformer, with the bounds that make a shape read
//! from a file safe to size buffers from.

use hmmly_compute::{BackendCaps, ComputeBackend, common_dtypes};
use hmmly_ml_ops::number::DType;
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
/// Codec timing is owned by hmmly-media's `EnCodec` token-format contract.
pub use hmmly_codec_tokens::{FRAME_RATE, SAMPLE_RATE};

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
    /// The format to create a new model in for the chosen `cards` (their
    /// ordinals) of `caps`. On CUDA it is the narrowest format every card
    /// computes with: bfloat16, else fp16, else fp32. On wgpu it is bfloat16,
    /// which every device stores while it computes in fp32. The CPU takes no
    /// cards and fp32. A model that exists keeps its own format.
    ///
    /// # Errors
    /// [`ConfigError::Unsupported`] on a GPU for no card, or a card that
    /// `caps` does not list as usable.
    pub fn for_new_model(caps: &BackendCaps, cards: &[u32]) -> Result<Self, ConfigError> {
        if caps.backend == ComputeBackend::Cpu {
            return Ok(Self::Float32);
        }
        let chosen = cards
            .iter()
            .map(|&card| {
                caps.devices
                    .iter()
                    .find(|device| device.info.ordinal == card && !device.dtypes.is_empty())
                    .ok_or(ConfigError::Unsupported("card"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if chosen.is_empty() {
            return Err(ConfigError::Unsupported("no card"));
        }
        if caps.backend == ComputeBackend::Wgpu {
            return Ok(Self::Bfloat16);
        }
        let common = common_dtypes(chosen);
        Ok([(DType::Bf16, Self::Bfloat16), (DType::F16, Self::Float16)]
            .into_iter()
            .find(|(dtype, _)| common.contains(dtype))
            .map_or(Self::Float32, |(_, precision)| precision))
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
    /// The model's sizes do not fit the numbers they are counted in.
    #[error("the model is too large to address")]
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
        self.count().ok_or(ConfigError::TooLarge)
    }

    /// The number of parameters; `None` if it, the bytes of its weights or the
    /// positions of a chunk overflow.
    fn count(&self) -> Option<u64> {
        // The history, the memory tokens, the start token and the new frames.
        self.context_frames
            .checked_mul(2)?
            .checked_add(self.memory_tokens)?
            .checked_add(1)?;
        let [d, f, layers, memory] = [
            self.hidden_size,
            self.feed_forward_size,
            self.layers,
            self.memory_tokens,
        ]
        .map(|v| v as u64);
        let tables = (2 * CODEBOOKS as u64 * CODEBOOK_SIZE as u64).checked_mul(d)?;
        let block = (d.checked_mul(d)?.checked_mul(4)?)
            .checked_add(d.checked_mul(f)?.checked_mul(3)?)?
            .checked_add(d.checked_mul(2)?)?;
        let total = (layers.checked_add(1)?.checked_mul(block)?)
            .checked_add(tables)?
            .checked_add(memory.checked_mul(d)?)?;
        total.checked_mul(4)?;
        Some(total)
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
        range(self.layers >= 1, "layers")?;
        range(self.hidden_size >= 2, "hidden_size")?;
        range(
            self.attention_heads != 0
                && self.hidden_size.is_multiple_of(self.attention_heads)
                && (self.hidden_size / self.attention_heads).is_multiple_of(2),
            "attention_heads",
        )?;
        range(
            self.feed_forward_size >= self.hidden_size,
            "feed_forward_size",
        )?;
        range(self.context_frames >= 1, "context_frames")?;
        range(
            (1..=self.context_frames).contains(&self.chunk_frames),
            "chunk_frames",
        )?;
        range(self.memory_tokens >= 1, "memory_tokens")
    }
}

#[cfg(test)]
mod tests {
    use hmmly_compute::{DeviceInfo, DeviceReport, Role};

    use super::*;

    fn caps(backend: ComputeBackend, cards: &[&[DType]]) -> BackendCaps {
        BackendCaps {
            backend,
            train: Role::supported(Vec::new()),
            infer: Role::supported(Vec::new()),
            devices: cards
                .iter()
                .zip(0..)
                .map(|(dtypes, ordinal)| DeviceReport {
                    info: DeviceInfo {
                        backend,
                        ordinal,
                        name: "card".to_owned(),
                        total_memory_bytes: None,
                    },
                    adapter: None,
                    limits: None,
                    features: Vec::new(),
                    dtypes: dtypes.to_vec(),
                    compute_class: None,
                })
                .collect(),
            compute_class: None,
        }
    }

    #[test]
    fn a_new_model_takes_the_format_all_chosen_cards_have() {
        use DType::{Bf16, F16, F32};
        let pick = |caps: &BackendCaps, cards: &[u32]| Precision::for_new_model(caps, cards).ok();
        let cuda = caps(
            ComputeBackend::Cuda,
            &[&[F32, F16, Bf16], &[F32, F16], &[F32], &[]],
        );
        assert_eq!(pick(&cuda, &[0]), Some(Precision::Bfloat16));
        assert_eq!(pick(&cuda, &[0, 1]), Some(Precision::Float16));
        assert_eq!(pick(&cuda, &[0, 1, 2]), Some(Precision::Float32));
        // No card, one that cannot be used, one that is not there.
        assert_eq!(pick(&cuda, &[]), None);
        assert_eq!(pick(&cuda, &[0, 3]), None);
        assert_eq!(pick(&cuda, &[4]), None);
        let wgpu = caps(ComputeBackend::Wgpu, &[&[F32]]);
        assert_eq!(pick(&wgpu, &[0]), Some(Precision::Bfloat16));
        assert_eq!(pick(&wgpu, &[]), None);
        let cpu = caps(ComputeBackend::Cpu, &[]);
        assert_eq!(pick(&cpu, &[]), Some(Precision::Float32));
    }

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
    fn the_parameters_of_the_largest_preset() {
        // 8 tables of 1024 x 768, 13 blocks and a 256 x 768 memory bank.
        let block = 4 * 768 * 768 + 3 * 768 * 3072 + 2 * 768;
        let expected = 8 * 1024 * 768 + 13 * block + 256 * 768;
        assert_eq!(base().parameter_count(), Ok(expected));
    }

    #[test]
    fn sizes_out_of_range_and_foreign_codecs_are_refused() {
        type Change = fn(&mut GeneratorConfig);
        let cases: [(Change, &str); 7] = [
            (|c| c.layers = 0, "layers"),
            (|c| c.attention_heads = 0, "attention_heads"),
            (|c| c.attention_heads = 768, "attention_heads"),
            (|c| c.feed_forward_size = 767, "feed_forward_size"),
            (|c| c.chunk_frames = 0, "chunk_frames"),
            (|c| c.chunk_frames = 4501, "chunk_frames"),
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
    }

    #[test]
    fn the_recommended_genre_model_has_about_58_75_million_parameters() {
        let config = GeneratorConfig::new(
            Shape {
                layers: 12,
                hidden_size: 512,
                attention_heads: 8,
                feed_forward_size: 2048,
                context_frames: 2048,
                chunk_frames: 512,
                memory_tokens: 32,
            },
            Precision::Bfloat16,
        );
        assert_eq!(config.parameter_count(), Ok(58_749_952));
    }

    #[test]
    fn a_model_of_any_size_is_counted_until_the_numbers_run_out() {
        type Change = fn(&mut GeneratorConfig);
        let mut config = base();
        config.layers = 500;
        config.context_frames = 1_000_000;
        config.memory_tokens = 100_000;
        assert!(config.parameter_count().is_ok());
        let cases: [Change; 4] = [
            |c| c.layers = usize::MAX,
            |c| c.context_frames = usize::MAX,
            |c| c.memory_tokens = usize::MAX,
            |c| c.feed_forward_size = usize::MAX,
        ];
        for change in cases {
            let mut config = base();
            change(&mut config);
            assert_eq!(config.parameter_count(), Err(ConfigError::TooLarge));
        }
    }
}
