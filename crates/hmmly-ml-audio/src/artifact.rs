//! The weight file: a safetensors file with one `F32` tensor and a JSON
//! manifest in its metadata. The file is untrusted: the header is bounded
//! before it is read, and the weights are allocated only after the manifest's
//! sizes have been checked and agree with each other.

use std::io::Read;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::config::{
    ARCHITECTURE_ID, CODEC_FORMAT_VERSION, CODEC_ID, ConfigError, GeneratorConfig,
};

/// Largest accepted file header.
pub const MAX_HEADER_BYTES: u64 = 64 * 1024;
/// Scale of a decoded segment when the manifest states none.
pub const DEFAULT_DECODE_SCALE: f32 = 0.1;

const FORMAT_VERSION: u32 = 1;
pub(crate) const TENSOR_NAME: &str = "flat_parameters_v1";
const CHUNK_BYTES: usize = 64 * 1024;

/// A loaded model: its checked shape and its weights in the file's order.
#[derive(Debug, Clone)]
pub struct FullSongModel {
    model_id: String,
    config: GeneratorConfig,
    decode_scale: f32,
    weights: Vec<f32>,
}

impl FullSongModel {
    /// A model from weights in memory, for new or trained weights.
    ///
    /// # Errors
    /// [`ArtifactError`] if the configuration is refused, the number of
    /// weights differs from it, or a weight is not finite.
    pub fn from_weights(
        model_id: &str,
        config: GeneratorConfig,
        weights: Vec<f32>,
    ) -> Result<Self, ArtifactError> {
        if !valid_id(model_id) {
            return Err(ArtifactError::Manifest("model_id"));
        }
        if u64::try_from(weights.len()).ok() != Some(config.parameter_count()?) {
            return Err(ArtifactError::Manifest("parameter_count"));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(ArtifactError::NotFinite);
        }
        Ok(Self {
            model_id: model_id.to_owned(),
            config,
            decode_scale: DEFAULT_DECODE_SCALE,
            weights,
        })
    }

    /// The identifier the file carries.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// The checked configuration.
    #[must_use]
    pub fn config(&self) -> &GeneratorConfig {
        &self.config
    }

    /// The scale to decode audio segments with.
    #[must_use]
    pub fn decode_scale(&self) -> f32 {
        self.decode_scale
    }

    /// All parameters as one slice, in the layout of the specification.
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
}

/// Why a file is refused.
#[derive(Debug, thiserror::Error)]
pub enum ArtifactError {
    /// The file could not be read, or ends early.
    #[error("cannot read the artifact: {0}")]
    Io(#[from] std::io::Error),
    /// The header is too long, not JSON, or not of the expected shape.
    #[error("invalid header: {0}")]
    Header(String),
    /// The manifest states something unsupported or inconsistent.
    #[error("unsupported or inconsistent manifest field: {0}")]
    Manifest(&'static str),
    /// The configuration is refused.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// The weights do not match the recorded hash.
    #[error("weight hash mismatch")]
    Hash,
    /// A weight is infinite or not a number.
    #[error("a weight is not finite")]
    NotFinite,
    /// Data follows the weights.
    #[error("data after the weights")]
    Trailing,
    /// The weights could not be allocated.
    #[error("not enough memory for the weights")]
    Memory,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    #[serde(rename = "__metadata__")]
    metadata: Metadata,
    flat_parameters_v1: Tensor,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    fahrstuhl_manifest: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: String,
    format_version: u32,
    model_id: String,
    architecture_id: String,
    config: GeneratorConfig,
    codec_id: String,
    codec_format_version: u32,
    tensor_name: String,
    tensor_dtype: String,
    tensor_shape: Vec<u64>,
    parameter_count: u64,
    payload_bytes: u64,
    payload_sha256: String,
    #[serde(rename = "initialization")]
    _initialization: Initialization,
    decode_scale: Option<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Initialization {
    #[serde(rename = "scheme")]
    _scheme: String,
    #[serde(rename = "seed")]
    _seed: u64,
}

/// Loads a model from `source`, which must end where the weights end.
///
/// # Errors
/// [`ArtifactError`] for anything but a complete, consistent file.
pub fn load(mut source: impl Read) -> Result<FullSongModel, ArtifactError> {
    let header = read_header(&mut source)?;
    let manifest: Manifest = serde_json::from_str(&header.metadata.fahrstuhl_manifest)
        .map_err(|e| ArtifactError::Header(e.to_string()))?;
    let count = check(&manifest, &header.flat_parameters_v1)?;
    let weights = read_weights(&mut source, count, &manifest.payload_sha256)?;
    if source.read(&mut [0; 1])? != 0 {
        return Err(ArtifactError::Trailing);
    }
    Ok(FullSongModel {
        model_id: manifest.model_id,
        config: manifest.config,
        decode_scale: manifest.decode_scale.unwrap_or(DEFAULT_DECODE_SCALE),
        weights,
    })
}

fn read_header(source: &mut impl Read) -> Result<Header, ArtifactError> {
    let bytes = read_header_bytes(source)?;
    serde_json::from_slice(&bytes).map_err(|e| ArtifactError::Header(e.to_string()))
}

/// The JSON header of a safetensors stream, at most [`MAX_HEADER_BYTES`].
pub(crate) fn read_header_bytes(source: &mut impl Read) -> Result<Vec<u8>, ArtifactError> {
    let mut length = [0; 8];
    source.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    let too_long = || ArtifactError::Header("too long".to_owned());
    if length > MAX_HEADER_BYTES {
        return Err(too_long());
    }
    let mut bytes = vec![0; usize::try_from(length).map_err(|_| too_long())?];
    source.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// Checks the manifest against itself, the configuration and the tensor
/// entry, and returns the parameter count.
fn check(manifest: &Manifest, tensor: &Tensor) -> Result<usize, ArtifactError> {
    let count = manifest.config.parameter_count()?;
    let bytes = count * 4;
    let id = &manifest.model_id;
    let fields = [
        (manifest.format == "safetensors", "format"),
        (manifest.format_version == FORMAT_VERSION, "format_version"),
        (valid_id(id), "model_id"),
        (
            manifest.architecture_id == ARCHITECTURE_ID,
            "architecture_id",
        ),
        (manifest.codec_id == CODEC_ID, "codec_id"),
        (
            manifest.codec_format_version == CODEC_FORMAT_VERSION,
            "codec_format_version",
        ),
        (manifest.tensor_name == TENSOR_NAME, "tensor_name"),
        (manifest.tensor_dtype == "F32", "tensor_dtype"),
        (manifest.tensor_shape == [count], "tensor_shape"),
        (manifest.parameter_count == count, "parameter_count"),
        (manifest.payload_bytes == bytes, "payload_bytes"),
        (
            manifest
                .decode_scale
                .is_none_or(|s| s.is_finite() && s > 0.0),
            "decode_scale",
        ),
        (tensor.dtype == "F32", "dtype"),
        (tensor.shape == [count], "shape"),
        (tensor.data_offsets == [0, bytes], "data_offsets"),
    ];
    if let Some((_, field)) = fields.iter().find(|(ok, _)| !ok) {
        return Err(ArtifactError::Manifest(field));
    }
    usize::try_from(count).map_err(|_| ArtifactError::Memory)
}

/// 1 to 96 ASCII letters, digits, `-` or `_`.
fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 96
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn read_weights(
    source: &mut impl Read,
    count: usize,
    sha256: &str,
) -> Result<Vec<f32>, ArtifactError> {
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(count)
        .map_err(|_| ArtifactError::Memory)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; CHUNK_BYTES];
    while weights.len() < count {
        let take = (count - weights.len()).min(CHUNK_BYTES / 4) * 4;
        let chunk = &mut buffer[..take];
        source.read_exact(chunk)?;
        hash.update(&*chunk);
        for value in chunk.chunks_exact(4) {
            let value = f32::from_le_bytes([value[0], value[1], value[2], value[3]]);
            if !value.is_finite() {
                return Err(ArtifactError::NotFinite);
            }
            weights.push(value);
        }
    }
    if hex(&hash.finalize()) != sha256 {
        return Err(ArtifactError::Hash);
    }
    Ok(weights)
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|b| [HEX[usize::from(b >> 4)], HEX[usize::from(b & 0x0f)]])
        .map(char::from)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::smallest;

    /// The first bytes of fahrstuhlmusik's golden fixture: the header length
    /// and the header, without the 555648 bytes of weights.
    const GOLDEN_HEADER: &[u8] = include_bytes!("../fixtures/golden-tiny.header");

    /// The golden header with `from` replaced by the equally long `to`.
    fn refusal(from: &str, to: &str) -> String {
        assert_eq!(from.len(), to.len());
        let mut file = GOLDEN_HEADER.to_vec();
        let at = file
            .windows(from.len())
            .position(|w| w == from.as_bytes())
            .expect("the header holds the text");
        file[at..at + to.len()].copy_from_slice(to.as_bytes());
        match load(&file[..]) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("{to} was accepted"),
        }
    }

    #[test]
    fn a_model_loads_and_nothing_may_follow_it() {
        let mut file = smallest();
        let model = load(&file[..]).unwrap();
        assert_eq!(model.model_id(), "test");
        assert_eq!(model.config().hidden_size, 2);
        assert_eq!(model.decode_scale().to_bits(), 0.25f32.to_bits());
        assert_eq!(model.weights().len(), 16_450);
        assert!(
            model
                .weights()
                .iter()
                .all(|w| w.to_bits() == 0.5f32.to_bits())
        );
        file.push(0);
        assert!(matches!(load(&file[..]), Err(ArtifactError::Trailing)));
    }

    #[test]
    fn the_golden_header_is_accepted_up_to_the_weights() {
        let mut source = GOLDEN_HEADER;
        let header = read_header(&mut source).unwrap();
        let manifest: Manifest = serde_json::from_str(&header.metadata.fahrstuhl_manifest).unwrap();
        assert_eq!(
            check(&manifest, &header.flat_parameters_v1).unwrap(),
            138_912
        );
        assert_eq!(manifest.decode_scale, None);
        assert!(source.is_empty());
        assert!(matches!(load(GOLDEN_HEADER), Err(ArtifactError::Io(_))));
    }

    #[test]
    fn a_header_that_lies_is_refused_before_the_weights_are_read() {
        assert!(refusal(r#"\"layers\":2"#, r#"\"layers\":9"#).contains("tensor_shape"));
        assert!(refusal("138912],", "138913],").contains("manifest field"));
        assert!(
            refusal(r#"\"hidden_size\":16"#, r#"\"hidden_size\":99"#).contains("attention_heads")
        );
        assert!(refusal(r#""dtype":"F32""#, r#""dtype":"F16""#).contains("dtype"));
        assert!(
            refusal("flat_parameters_v1\":{", "flat_parameters_v2\":{").contains("invalid header")
        );
        let huge = u64::MAX.to_le_bytes();
        assert!(matches!(load(&huge[..]), Err(ArtifactError::Header(_))));
        assert!(matches!(load(&[1, 2, 3][..]), Err(ArtifactError::Io(_))));
    }

    #[test]
    fn weights_must_be_complete_finite_and_match_their_hash() {
        let bytes: Vec<u8> = [1.0f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let sha256 = hex(&Sha256::digest(&bytes));
        assert_eq!(
            read_weights(&mut &bytes[..], 2, &sha256).unwrap(),
            [1.0, -2.0]
        );
        assert!(matches!(
            read_weights(&mut &bytes[..7], 2, &sha256),
            Err(ArtifactError::Io(_))
        ));
        assert!(matches!(
            read_weights(&mut &bytes[..], 2, "0"),
            Err(ArtifactError::Hash)
        ));
        let nan = f32::NAN.to_le_bytes();
        assert!(matches!(
            read_weights(&mut &nan[..], 1, ""),
            Err(ArtifactError::NotFinite)
        ));
    }

    #[test]
    fn weights_in_memory_are_checked_like_a_file() {
        let loaded = load(&smallest()[..]).unwrap();
        let config = loaded.config().clone();
        let build = |id, weights| match FullSongModel::from_weights(id, config.clone(), weights) {
            Ok(model) => model.weights().len().to_string(),
            Err(error) => error.to_string(),
        };
        let weights = loaded.weights().to_vec();
        assert_eq!(build("m", weights.clone()), "16450");
        assert!(build("a b", weights.clone()).contains("model_id"));
        assert!(build("m", weights[1..].to_vec()).contains("parameter_count"));
        let mut broken = weights;
        broken[0] = f32::INFINITY;
        assert!(build("m", broken).contains("not finite"));
    }
}
