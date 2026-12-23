//! Small models for tests.

use std::fmt::Write;

use sha2::{Digest, Sha256};

use crate::artifact::FullSongModel;
use crate::config::{
    ARCHITECTURE_ID, CODEBOOK_SIZE, CODEBOOKS, CODEC_FORMAT_VERSION, CODEC_ID, FRAME_RATE,
    GeneratorConfig, Precision, SAMPLE_RATE,
};

/// The file of the smallest model the bounds allow, all weights 0.5.
pub(crate) fn smallest() -> Vec<u8> {
    let count = 2 * 4 * 1024 * 2 + 2 * (4 * 4 + 3 * 2 * 2 + 2 * 2) + 2;
    let weights = 0.5f32.to_le_bytes().repeat(count);
    let mut sha256 = String::new();
    for byte in Sha256::digest(&weights) {
        write!(sha256, "{byte:02x}").unwrap();
    }
    let manifest = serde_json::json!({
        "format": "safetensors", "format_version": 1, "model_id": "test",
        "architecture_id": ARCHITECTURE_ID, "codec_id": CODEC_ID, "codec_format_version": 1,
        "tensor_name": "flat_parameters_v1", "tensor_dtype": "F32", "tensor_shape": [count],
        "parameter_count": count, "payload_bytes": count * 4, "payload_sha256": sha256,
        "initialization": {"scheme": "test", "seed": 0}, "decode_scale": 0.25,
        "config": {
            "architecture_id": ARCHITECTURE_ID, "codec_id": CODEC_ID, "codec_format_version": 1,
            "sample_rate": 48000, "codebook_count": 4, "codebook_size": 1024,
            "code_frame_rate": 150, "layers": 1, "hidden_size": 2, "attention_heads": 1,
            "feed_forward_size": 2, "context_frames": 1, "chunk_frames": 1,
            "memory_tokens": 1, "precision": "float32"
        }
    });
    let header = serde_json::json!({
        "__metadata__": {"fahrstuhl_manifest": manifest.to_string()},
        "flat_parameters_v1": {"dtype": "F32", "shape": [count], "data_offsets": [0, count * 4]}
    })
    .to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&weights);
    file
}

/// Width 4, two memory tokens, four frames of context, varied weights.
pub(crate) fn tiny() -> FullSongModel {
    let config = GeneratorConfig {
        architecture_id: ARCHITECTURE_ID.to_owned(),
        codec_id: CODEC_ID.to_owned(),
        codec_format_version: CODEC_FORMAT_VERSION,
        sample_rate: SAMPLE_RATE,
        codebook_count: CODEBOOKS,
        codebook_size: CODEBOOK_SIZE,
        code_frame_rate: FRAME_RATE,
        layers: 1,
        hidden_size: 4,
        attention_heads: 1,
        feed_forward_size: 4,
        context_frames: 4,
        chunk_frames: 1,
        memory_tokens: 2,
        precision: Precision::Float32,
    };
    let count = config.parameter_count().unwrap();
    let weights = (0..count)
        .map(|i| f32::from(u16::try_from(i * 7919 % 1009).unwrap()) / 1009.0 - 0.5)
        .collect();
    FullSongModel::from_parts(config, weights)
}
