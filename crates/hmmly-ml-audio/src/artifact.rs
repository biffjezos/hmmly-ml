//! The weight file: a safetensors file with one tensor, `F32`, `F16` or `BF16`
//! as the configuration's precision says, and a JSON manifest in its metadata. The file is untrusted: the header is bounded
//! before it is read, and the weights are allocated only after the manifest's
//! sizes have been checked and agree with each other.

use std::io::{Read, Write};

use hmmly_ml_llm_ops::number::{DType, decode, encode, round, size};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{
    ARCHITECTURE_ID, CODEC_FORMAT_VERSION, CODEC_ID, ConfigError, GeneratorConfig,
};
use crate::spectral;

/// Largest accepted file header.
pub const MAX_HEADER_BYTES: u64 = 64 * 1024;
/// Scale of a decoded segment when the manifest states none.
pub const DEFAULT_DECODE_SCALE: f32 = 0.1;

const FORMAT_VERSION: u32 = 1;
pub(crate) const TENSOR_NAME: &str = "flat_parameters_v1";
const CHUNK_BYTES: usize = 64 * 1024;

/// A loaded model: its checked shape and its weights in the file's order.
#[derive(Debug, Clone)]
pub struct MusicTransformer {
    model_id: String,
    config: GeneratorConfig,
    decode_scale: Option<f32>,
    initialization: Initialization,
    weights: Vec<f32>,
}

impl MusicTransformer {
    /// A model from weights in memory, for new or trained weights.
    ///
    /// # Errors
    /// [`ArtifactError`] if the configuration is refused, the number of
    /// weights differs from it, or a weight is not finite.
    pub fn from_weights(
        model_id: &str,
        config: GeneratorConfig,
        mut weights: Vec<f32>,
    ) -> Result<Self, ArtifactError> {
        if !valid_id(model_id) {
            return Err(ArtifactError::Manifest("model_id"));
        }
        if u64::try_from(weights.len()).ok() != Some(config.parameter_count()?) {
            return Err(ArtifactError::Manifest("parameter_count"));
        }
        // As a saved file will hold them.
        let dtype = config.precision.dtype();
        for weight in &mut weights {
            *weight = round(dtype, *weight);
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(ArtifactError::NotFinite);
        }
        Ok(Self {
            model_id: model_id.to_owned(),
            config,
            decode_scale: None,
            initialization: Initialization {
                scheme: "provided".to_owned(),
                seed: 0,
            },
            weights,
        })
    }

    /// Writes the model as a file [`load`] accepts.
    ///
    /// # Errors
    /// [`ArtifactError::Io`] if writing fails.
    pub fn save(&self, mut sink: impl Write) -> Result<(), ArtifactError> {
        let count = self.weights.len();
        let precision = self.config.precision;
        let (dtype, name) = (precision.dtype(), precision.tensor_name());
        let manifest = Manifest {
            format: "safetensors".to_owned(),
            format_version: FORMAT_VERSION,
            model_id: self.model_id.clone(),
            architecture_id: ARCHITECTURE_ID.to_owned(),
            config: self.config.clone(),
            codec_id: CODEC_ID.to_owned(),
            codec_format_version: CODEC_FORMAT_VERSION,
            tensor_name: TENSOR_NAME.to_owned(),
            tensor_dtype: name.to_owned(),
            tensor_shape: vec![count as u64],
            parameter_count: count as u64,
            payload_bytes: (count * size(dtype)) as u64,
            payload_sha256: digest(dtype, &self.weights),
            initialization: self.initialization.clone(),
            decode_scale: self.decode_scale,
        };
        write_manifest(&mut sink, &manifest)?;
        write_values(&mut sink, dtype, &self.weights)?;
        Ok(())
    }

    /// Sets the scale to decode audio with, which must be positive.
    ///
    /// # Errors
    /// [`ArtifactError::Manifest`] for another value.
    pub fn set_decode_scale(&mut self, scale: f32) -> Result<(), ArtifactError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(ArtifactError::Manifest("decode_scale"));
        }
        self.decode_scale = Some(scale);
        Ok(())
    }

    pub(crate) fn set_initialization(&mut self, scheme: &str, seed: u64) {
        self.initialization = Initialization {
            scheme: scheme.to_owned(),
            seed,
        };
    }

    /// The SHA-256 of the weights, as the file records it.
    #[must_use]
    pub fn weights_sha256(&self) -> String {
        digest(self.config.precision.dtype(), &self.weights)
    }

    /// The weights, for an optimizer. Keep them finite.
    pub fn weights_mut(&mut self) -> &mut [f32] {
        &mut self.weights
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

    /// The scale to decode audio segments with: the one set on the model or
    /// read from its file, else [`DEFAULT_DECODE_SCALE`].
    #[must_use]
    pub fn decode_scale(&self) -> f32 {
        self.decode_scale.unwrap_or(DEFAULT_DECODE_SCALE)
    }

    /// Whether the model has a decode scale of its own, which training gives
    /// it and a new model lacks. A saved file states one only then.
    #[must_use]
    pub fn is_trained(&self) -> bool {
        self.decode_scale.is_some()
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
pub(crate) struct Tensor {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<u64>,
    pub(crate) data_offsets: [u64; 2],
}

#[derive(Serialize, Deserialize)]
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
    initialization: Initialization,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_scale: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Initialization {
    scheme: String,
    seed: u64,
}

/// A safetensors header: its length, then the JSON.
pub(crate) fn write_header(
    sink: &mut impl Write,
    header: &serde_json::Value,
) -> Result<(), ArtifactError> {
    let header = header.to_string();
    if header.len() as u64 > MAX_HEADER_BYTES {
        return Err(ArtifactError::Header("too long".to_owned()));
    }
    sink.write_all(&(header.len() as u64).to_le_bytes())?;
    sink.write_all(header.as_bytes())?;
    Ok(())
}

/// Writes `values` in little-endian order.
pub(crate) fn write_values(
    sink: &mut impl Write,
    dtype: DType,
    values: &[f32],
) -> Result<(), ArtifactError> {
    let mut buffer = Vec::with_capacity(CHUNK_BYTES);
    for chunk in values.chunks(CHUNK_BYTES / size(dtype)) {
        buffer.clear();
        for &value in chunk {
            encode(dtype, value, &mut buffer);
        }
        sink.write_all(&buffer)?;
    }
    Ok(())
}

/// The SHA-256 of `values` as [`write_values`] writes them.
pub(crate) fn digest(dtype: DType, values: &[f32]) -> String {
    let mut hash = Sha256::new();
    let mut buffer = Vec::with_capacity(size(dtype));
    for &value in values {
        buffer.clear();
        encode(dtype, value, &mut buffer);
        hash.update(&buffer);
    }
    hex(&hash.finalize())
}

/// What a model file says about the model in it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum ModelInfo {
    /// A music Transformer.
    Transformer {
        /// The identifier the file carries.
        model_id: String,
        /// The checked configuration.
        config: GeneratorConfig,
        /// The number of weights.
        parameter_count: u64,
        /// Whether the file states a decode scale, which only training
        /// gives a model.
        trained: bool,
    },
    /// A Spectral model.
    Spectral {
        /// The identifier the file carries.
        model_id: String,
        /// Batches learned.
        version: u64,
        /// Values in one frame.
        bins: usize,
        /// Frames learned in all.
        frames_learned: usize,
        /// The number of values the model holds.
        parameter_count: u64,
        /// Whether anything has been learned.
        trained: bool,
    },
}

/// Checks a model file as completely as [`load`] does, without keeping its
/// weights, and describes it.
///
/// # Errors
/// [`ArtifactError`] for anything but a complete, consistent file.
pub fn inspect(mut source: impl Read) -> Result<ModelInfo, ArtifactError> {
    let header = read_header_bytes(&mut source)?;
    if is_spectral(&header) {
        let model = spectral::load_after_header(&header, source)?;
        return Ok(ModelInfo::Spectral {
            model_id: model.model_id().to_owned(),
            version: model.version(),
            bins: model.bins(),
            frames_learned: model.frames_learned(),
            parameter_count: model.parameter_count(),
            trained: model.frames_learned() > 0,
        });
    }
    let (manifest, count) = parse_manifest(&header)?;
    let dtype = manifest.config.precision.dtype();
    read_payload(
        &mut source,
        dtype,
        count,
        &manifest.payload_sha256,
        |_, _| Ok(()),
    )?;
    end(&mut source)?;
    Ok(ModelInfo::Transformer {
        model_id: manifest.model_id,
        parameter_count: manifest.parameter_count,
        trained: manifest.decode_scale.is_some(),
        config: manifest.config,
    })
}

/// Copies a model file from `source` to `sink` under the identifier
/// `model_id`, checking it on the way. The weights are unchanged.
///
/// # Errors
/// [`ArtifactError`] if the identifier or the file is refused or writing
/// fails. What has reached `sink` by then is not a model file to keep.
pub fn rename(
    mut source: impl Read,
    mut sink: impl Write,
    model_id: &str,
) -> Result<(), ArtifactError> {
    if !valid_id(model_id) {
        return Err(ArtifactError::Manifest("model_id"));
    }
    let header = read_header_bytes(&mut source)?;
    if is_spectral(&header) {
        let mut model = spectral::load_after_header(&header, source)?;
        model.set_model_id(model_id);
        return model.save(sink);
    }
    let (mut manifest, count) = parse_manifest(&header)?;
    model_id.clone_into(&mut manifest.model_id);
    write_manifest(&mut sink, &manifest)?;
    let dtype = manifest.config.precision.dtype();
    read_payload(
        &mut source,
        dtype,
        count,
        &manifest.payload_sha256,
        |bytes, _| Ok(sink.write_all(bytes)?),
    )?;
    end(&mut source)
}

/// Loads a model from `source`, which must end where the weights end.
///
/// # Errors
/// [`ArtifactError`] for anything but a complete, consistent file.
pub fn load(mut source: impl Read) -> Result<MusicTransformer, ArtifactError> {
    let (manifest, count) = read_manifest(&mut source)?;
    let dtype = manifest.config.precision.dtype();
    let weights = read_weights(&mut source, dtype, count, &manifest.payload_sha256)?;
    end(&mut source)?;
    Ok(MusicTransformer {
        model_id: manifest.model_id,
        config: manifest.config,
        decode_scale: manifest.decode_scale,
        initialization: manifest.initialization,
        weights,
    })
}

/// The file's header and manifest, checked, and the parameter count.
fn read_manifest(source: &mut impl Read) -> Result<(Manifest, usize), ArtifactError> {
    parse_manifest(&read_header_bytes(source)?)
}

/// The manifest in `header`, checked, and the parameter count.
fn parse_manifest(header: &[u8]) -> Result<(Manifest, usize), ArtifactError> {
    let header: Header =
        serde_json::from_slice(header).map_err(|e| ArtifactError::Header(e.to_string()))?;
    let manifest: Manifest = serde_json::from_str(&header.metadata.fahrstuhl_manifest)
        .map_err(|e| ArtifactError::Header(e.to_string()))?;
    let count = check(&manifest, &header.flat_parameters_v1)?;
    Ok((manifest, count))
}

/// Whether the header's metadata names a Spectral manifest.
fn is_spectral(header: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(header)
        .is_ok_and(|h| h["__metadata__"].get(spectral::MANIFEST_KEY).is_some())
}

/// The header of a file with `manifest`, which has been checked.
fn write_manifest(sink: &mut impl Write, manifest: &Manifest) -> Result<(), ArtifactError> {
    let text = serde_json::to_string(manifest).map_err(|e| ArtifactError::Header(e.to_string()))?;
    let header = serde_json::json!({
        "__metadata__": {"fahrstuhl_manifest": text},
        TENSOR_NAME: {
            "dtype": manifest.tensor_dtype,
            "shape": manifest.tensor_shape,
            "data_offsets": [0, manifest.payload_bytes],
        },
    });
    write_header(sink, &header)
}

pub(crate) fn end(source: &mut impl Read) -> Result<(), ArtifactError> {
    if source.read(&mut [0; 1])? != 0 {
        return Err(ArtifactError::Trailing);
    }
    Ok(())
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
    let precision = manifest.config.precision;
    let bytes = count * size(precision.dtype()) as u64;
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
        (
            manifest.tensor_dtype == precision.tensor_name(),
            "tensor_dtype",
        ),
        (manifest.tensor_shape == [count], "tensor_shape"),
        (manifest.parameter_count == count, "parameter_count"),
        (manifest.payload_bytes == bytes, "payload_bytes"),
        (
            manifest
                .decode_scale
                .is_none_or(|s| s.is_finite() && s > 0.0),
            "decode_scale",
        ),
        (tensor.dtype == precision.tensor_name(), "dtype"),
        (tensor.shape == [count], "shape"),
        (tensor.data_offsets == [0, bytes], "data_offsets"),
    ];
    if let Some((_, field)) = fields.iter().find(|(ok, _)| !ok) {
        return Err(ArtifactError::Manifest(field));
    }
    usize::try_from(count).map_err(|_| ArtifactError::Memory)
}

/// 1 to 96 ASCII letters, digits, `-` or `_`.
pub(crate) fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 96
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Reads `count` weights, checking that each is finite and that they have
/// the hash `sha256`, and hands them to `each` in pieces, as bytes and as
/// values.
fn read_payload(
    source: &mut impl Read,
    dtype: DType,
    count: usize,
    sha256: &str,
    mut each: impl FnMut(&[u8], &[f32]) -> Result<(), ArtifactError>,
) -> Result<(), ArtifactError> {
    let mut hash = Sha256::new();
    let mut buffer = vec![0; CHUNK_BYTES];
    let mut values = Vec::with_capacity(CHUNK_BYTES / size(dtype));
    let mut left = count;
    while left > 0 {
        let take = left.min(CHUNK_BYTES / size(dtype));
        let chunk = &mut buffer[..take * size(dtype)];
        source.read_exact(chunk)?;
        hash.update(&*chunk);
        values.clear();
        values.extend(chunk.chunks_exact(size(dtype)).map(|v| decode(dtype, v)));
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ArtifactError::NotFinite);
        }
        each(chunk, &values)?;
        left -= take;
    }
    if hex(&hash.finalize()) != sha256 {
        return Err(ArtifactError::Hash);
    }
    Ok(())
}

/// Reads `count` finite values.
pub(crate) fn read_values(
    source: &mut impl Read,
    dtype: DType,
    count: usize,
) -> Result<Vec<f32>, ArtifactError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| ArtifactError::Memory)?;
    let mut buffer = vec![0; CHUNK_BYTES];
    while values.len() < count {
        let take = (count - values.len()).min(CHUNK_BYTES / size(dtype));
        let chunk = &mut buffer[..take * size(dtype)];
        source.read_exact(chunk)?;
        values.extend(chunk.chunks_exact(size(dtype)).map(|v| decode(dtype, v)));
        if values[values.len() - take..].iter().any(|v| !v.is_finite()) {
            return Err(ArtifactError::NotFinite);
        }
    }
    Ok(values)
}

/// [`read_values`] for weights that must have the hash `sha256`.
pub(crate) fn read_weights(
    source: &mut impl Read,
    dtype: DType,
    count: usize,
    sha256: &str,
) -> Result<Vec<f32>, ArtifactError> {
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(count)
        .map_err(|_| ArtifactError::Memory)?;
    read_payload(source, dtype, count, sha256, |_, values| {
        weights.extend_from_slice(values);
        Ok(())
    })?;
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

    /// A file as fahrstuhlmusik's writer made it before this crate took the
    /// format over: its header as written (safetensors 0.8), for a model
    /// whose 65800 bytes of weights are all zero.
    const APP_HEADER: &[u8] = include_bytes!("../fixtures/app-transformer.header");

    #[test]
    fn a_file_the_app_wrote_still_loads_as_a_new_model() {
        let mut file = APP_HEADER.to_vec();
        file.resize(file.len() + 65_800, 0);
        let model = load(&file[..]).unwrap();
        assert_eq!(model.model_id(), "fixture");
        assert_eq!(model.weights().len(), 16_450);
        assert!(!model.is_trained());
        assert!(matches!(
            inspect(&file[..]).unwrap(),
            ModelInfo::Transformer {
                parameter_count: 16_450,
                trained: false,
                ..
            }
        ));
    }

    #[test]
    fn inspecting_checks_the_whole_file_and_keeps_no_weights() {
        let file = smallest();
        let info = inspect(&file[..]).unwrap();
        let model = load(&file[..]).unwrap();
        assert_eq!(
            info,
            ModelInfo::Transformer {
                model_id: "test".to_owned(),
                config: model.config().clone(),
                parameter_count: 16_450,
                trained: true,
            }
        );
        let mut damaged = file.clone();
        *damaged.last_mut().unwrap() ^= 1;
        assert!(matches!(inspect(&damaged[..]), Err(ArtifactError::Hash)));
        assert!(matches!(
            inspect(&file[..file.len() - 1]),
            Err(ArtifactError::Io(_))
        ));
        let mut longer = file;
        longer.push(0);
        assert!(matches!(inspect(&longer[..]), Err(ArtifactError::Trailing)));
    }

    #[test]
    fn only_a_model_given_a_scale_is_trained() {
        let config = load(&smallest()[..]).unwrap().config().clone();
        let mut model = MusicTransformer::initialize("new", config, 1).unwrap();
        let mut file = Vec::new();
        model.save(&mut file).unwrap();
        assert!(!String::from_utf8_lossy(&file[..2048]).contains("decode_scale"));
        let loaded = load(&file[..]).unwrap();
        assert!(!loaded.is_trained());
        assert_eq!(
            loaded.decode_scale().to_bits(),
            DEFAULT_DECODE_SCALE.to_bits()
        );

        model.set_decode_scale(0.5).unwrap();
        file.clear();
        model.save(&mut file).unwrap();
        assert!(matches!(
            inspect(&file[..]).unwrap(),
            ModelInfo::Transformer { trained: true, .. }
        ));
    }

    #[test]
    fn renaming_changes_the_name_and_nothing_else() {
        let file = smallest();
        let mut renamed = Vec::new();
        rename(&file[..], &mut renamed, "other").unwrap();
        let (before, after) = (load(&file[..]).unwrap(), load(&renamed[..]).unwrap());
        assert_eq!(after.model_id(), "other");
        assert_eq!(after.config(), before.config());
        assert_eq!(after.weights(), before.weights());
        assert_eq!(after.is_trained(), before.is_trained());
        assert!(rename(&file[..], &mut Vec::new(), "../other").is_err());
        let mut damaged = file;
        *damaged.last_mut().unwrap() ^= 1;
        assert!(matches!(
            rename(&damaged[..], &mut Vec::new(), "other"),
            Err(ArtifactError::Hash)
        ));
    }

    #[test]
    fn the_golden_header_is_accepted_up_to_the_weights() {
        let mut source = GOLDEN_HEADER;
        let header = read_header_bytes(&mut source).unwrap();
        let (manifest, count) = parse_manifest(&header).unwrap();
        assert_eq!(count, 138_912);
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
            read_weights(&mut &bytes[..], DType::F32, 2, &sha256).unwrap(),
            [1.0, -2.0]
        );
        assert!(matches!(
            read_weights(&mut &bytes[..7], DType::F32, 2, &sha256),
            Err(ArtifactError::Io(_))
        ));
        assert!(matches!(
            read_weights(&mut &bytes[..], DType::F32, 2, "0"),
            Err(ArtifactError::Hash)
        ));
        let nan = f32::NAN.to_le_bytes();
        assert!(matches!(
            read_weights(&mut &nan[..], DType::F32, 1, ""),
            Err(ArtifactError::NotFinite)
        ));
    }

    #[test]
    fn weights_in_memory_are_checked_like_a_file() {
        let loaded = load(&smallest()[..]).unwrap();
        let config = loaded.config().clone();
        let build = |id, weights| match MusicTransformer::from_weights(id, config.clone(), weights)
        {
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
