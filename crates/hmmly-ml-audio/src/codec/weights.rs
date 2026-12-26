//! Loading the encoder and decoder from the model's `model.safetensors`. Only the file
//! with the known hash is accepted; its sizes are still checked one by one.

use std::io::Read;

use serde::Deserialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

use super::net::{DecoderNet, Down, EncoderNet, Residual, Up};
use super::ops::{Conv, Lstm, Norm, Upsample};
use super::{EMBEDDING, EncodecDecoder, EncodecEncoder};
use hmmly_ml_ops::PseudoRandom;

use crate::config::{CODEBOOK_SIZE, CODEBOOKS};
use crate::stream::{ArtifactError, hex, read_header_bytes};

/// Size of the accepted file.
pub const WEIGHTS_BYTES: u64 = 76_291_152;
/// SHA-256 of the accepted file, `facebook/encodec_48khz` `model.safetensors`.
pub const WEIGHTS_SHA256: &str = "47a15ffbaf7bb76176d0833e10590de0a8988a7848748608cefc36a1c88adfdc";

/// Why the weights could not be loaded.
#[derive(Debug, Error)]
pub enum WeightsError {
    /// Reading failed or the header is not a safetensors header.
    #[error(transparent)]
    File(#[from] ArtifactError),
    /// The file is not the accepted one.
    #[error("this is not the expected EnCodec weight file")]
    Hash,
    /// A tensor is missing or has another type or size.
    #[error("tensor {0} is missing or wrong")]
    Tensor(String),
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// The tensors of a safetensors file: header entries and the data after them.
struct Tensors {
    entries: serde_json::Map<String, serde_json::Value>,
    data: Vec<u8>,
}

/// Made-up weights of the right sizes, for comparing devices and timing them
/// without the model's file.
struct Random {
    rng: std::cell::RefCell<PseudoRandom>,
}

impl Source for Random {
    fn get(&self, _: &str, shape: &[usize]) -> Result<Vec<f32>, WeightsError> {
        let count: usize = shape.iter().product();
        // Small enough that the sums of a layer stay near one.
        let fan = u16::try_from(count / shape.first().copied().unwrap_or(1).max(1));
        let spread = 2.0 / fan.map_or(256.0, |fan| f32::from(fan.max(1)).sqrt());
        let mut rng = self.rng.borrow_mut();
        Ok((0..count)
            .map(|_| (rng.next_f32() - 0.5) * spread)
            .collect())
    }
}

impl Source for Tensors {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, WeightsError> {
        let wrong = || WeightsError::Tensor(name.to_owned());
        let entry = self.entries.get(name).ok_or_else(wrong)?;
        let entry = Entry::deserialize(entry).map_err(|_| wrong())?;
        let [start, end] = entry.data_offsets;
        let count: usize = shape.iter().product();
        let bytes = self.data.get(start..end).ok_or_else(wrong)?;
        if entry.dtype != "F32" || entry.shape != shape || bytes.len() != count * 4 {
            return Err(wrong());
        }
        let values: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(wrong());
        }
        Ok(values)
    }
}

/// Where the layers' weights come from. The provided methods build the layers,
/// so their sizes are written once.
trait Source {
    /// The values of the reference's tensor `name`, of `shape`.
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, WeightsError>;

    fn norm(&self, prefix: &str, channels: usize) -> Result<Norm, WeightsError> {
        Ok(Norm {
            weight: self.get(&format!("{prefix}.norm.weight"), &[channels])?,
            bias: self.get(&format!("{prefix}.norm.bias"), &[channels])?,
        })
    }

    fn conv(
        &self,
        prefix: &str,
        input: usize,
        output: usize,
        kernel: usize,
    ) -> Result<Conv, WeightsError> {
        Ok(Conv {
            weight: self.get(&format!("{prefix}.conv.weight"), &[output, input, kernel])?,
            bias: self.get(&format!("{prefix}.conv.bias"), &[output])?,
            norm: self.norm(prefix, output)?,
            stride: 1,
        })
    }

    fn residual(&self, prefix: &str, width: usize) -> Result<Residual<Conv>, WeightsError> {
        Ok(Residual {
            narrow: self.conv(&format!("{prefix}.block.1"), width, width / 2, 3)?,
            widen: self.conv(&format!("{prefix}.block.3"), width / 2, width, 1)?,
            shortcut: self.conv(&format!("{prefix}.shortcut"), width, width, 1)?,
        })
    }

    fn codebooks(&self) -> Result<Vec<Vec<f32>>, WeightsError> {
        (0..CODEBOOKS)
            .map(|i| {
                self.get(
                    &format!("quantizer.layers.{i}.codebook.embed"),
                    &[CODEBOOK_SIZE, EMBEDDING],
                )
            })
            .collect()
    }

    fn lstms(&self, prefix: &str, size: usize) -> Result<[Lstm; 2], WeightsError> {
        Ok([self.lstm(prefix, 0, size)?, self.lstm(prefix, 1, size)?])
    }

    fn lstm(&self, prefix: &str, layer: usize, size: usize) -> Result<Lstm, WeightsError> {
        let get = |name: &str, shape: &[usize]| {
            self.get(&format!("{prefix}.lstm.{name}_l{layer}"), shape)
        };
        let mut bias = get("bias_ih", &[4 * size])?;
        for (b, other) in bias.iter_mut().zip(get("bias_hh", &[4 * size])?) {
            *b += other;
        }
        Ok(Lstm {
            input: get("weight_ih", &[4 * size, size])?,
            hidden: get("weight_hh", &[4 * size, size])?,
            bias,
        })
    }

    fn decoder(&self) -> Result<EncodecDecoder, WeightsError> {
        let codebooks = self.codebooks()?;
        // The layer numbers of the reference count its activations too.
        let mut width = 512;
        let input = self.conv("decoder.layers.0", EMBEDDING, width, 7)?;
        let lstm = self.lstms("decoder.layers.1", width)?;
        let mut stages = Vec::new();
        for (ratio, at) in [(8, 3), (5, 6), (4, 9), (2, 12)] {
            let half = width / 2;
            let up = format!("decoder.layers.{at}");
            let residual = format!("decoder.layers.{}", at + 1);
            stages.push(Up {
                up: Upsample {
                    weight: self.get(&format!("{up}.conv.weight"), &[width, half, 2 * ratio])?,
                    bias: self.get(&format!("{up}.conv.bias"), &[half])?,
                    norm: self.norm(&up, half)?,
                    stride: ratio,
                },
                residual: self.residual(&residual, half)?,
            });
            width = half;
        }
        Ok(EncodecDecoder {
            codebooks,
            net: DecoderNet {
                input,
                lstm,
                stages,
                output: self.conv("decoder.layers.15", width, 2, 7)?,
            },
        })
    }

    fn encoder(&self) -> Result<EncodecEncoder, WeightsError> {
        let mut width = 32;
        let input = self.conv("encoder.layers.0", 2, width, 7)?;
        let mut stages = Vec::new();
        for (ratio, at) in [(2, 1), (4, 4), (5, 7), (8, 10)] {
            let down = format!("encoder.layers.{}", at + 2);
            let mut conv = self.conv(&down, width, 2 * width, 2 * ratio)?;
            conv.stride = ratio;
            stages.push(Down {
                residual: self.residual(&format!("encoder.layers.{at}"), width)?,
                conv,
            });
            width *= 2;
        }
        Ok(EncodecEncoder {
            net: EncoderNet {
                input,
                stages,
                lstm: self.lstms("encoder.layers.13", width)?,
                output: self.conv("encoder.layers.15", width, EMBEDDING, 7)?,
            },
            codebooks: self.codebooks()?,
        })
    }
}

fn random(seed: u64) -> Random {
    Random {
        rng: std::cell::RefCell::new(PseudoRandom::seed_from_u64(seed)),
    }
}

/// Reads the file, accepts it only by its hash, and splits it into tensors.
fn tensors(source: impl Read) -> Result<Tensors, WeightsError> {
    let mut file = Vec::new();
    usize::try_from(WEIGHTS_BYTES)
        .ok()
        .and_then(|size| file.try_reserve_exact(size + 1).ok())
        .ok_or(ArtifactError::Memory)?;
    source
        .take(WEIGHTS_BYTES + 1)
        .read_to_end(&mut file)
        .map_err(ArtifactError::from)?;
    if hex(&Sha256::digest(&file)) != WEIGHTS_SHA256 {
        return Err(WeightsError::Hash);
    }
    let mut rest = file.as_slice();
    let header = read_header_bytes(&mut rest).map_err(ArtifactError::from)?;
    let entries =
        serde_json::from_slice(&header).map_err(|e| ArtifactError::Header(e.to_string()))?;
    let data = rest.to_vec();
    Ok(Tensors { entries, data })
}

impl EncodecDecoder {
    /// Loads the decoder from the model's `model.safetensors`.
    ///
    /// # Errors
    /// [`WeightsError`] if reading fails or the file is not the accepted one.
    pub fn load(source: impl Read) -> Result<Self, WeightsError> {
        tensors(source)?.decoder()
    }

    /// A decoder with the real sizes and made-up weights, to compare devices
    /// and time them. It decodes noise.
    ///
    /// # Errors
    /// [`WeightsError`] if the weights cannot be built.
    pub fn random(seed: u64) -> Result<Self, WeightsError> {
        random(seed).decoder()
    }
}

impl EncodecEncoder {
    /// Loads the encoder from the model's `model.safetensors`.
    ///
    /// # Errors
    /// [`WeightsError`] if reading fails or the file is not the accepted one.
    pub fn load(source: impl Read) -> Result<Self, WeightsError> {
        tensors(source)?.encoder()
    }

    /// An encoder with the real sizes and made-up weights, as
    /// [`EncodecDecoder::random`].
    ///
    /// # Errors
    /// [`WeightsError`] if the weights cannot be built.
    pub fn random(seed: u64) -> Result<Self, WeightsError> {
        random(seed).encoder()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_file_is_refused() {
        let other = EncodecDecoder::load(&b"not the model"[..]);
        assert!(matches!(other, Err(WeightsError::Hash)));
    }

    #[test]
    fn a_tensor_of_the_wrong_size_type_or_value_is_refused() {
        let entry = |dtype: &str, shape: &str| {
            format!(r#"{{"t":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[0,8]}}}}"#)
        };
        let tensors = |header: String, values: [f32; 2]| Tensors {
            entries: serde_json::from_str(&header).unwrap(),
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let good = tensors(entry("F32", "[2]"), [1.0, 2.0]);
        assert_eq!(good.get("t", &[2]).unwrap(), [1.0, 2.0]);
        assert!(good.get("t", &[1]).is_err());
        assert!(good.get("u", &[2]).is_err());
        assert!(
            tensors(entry("F16", "[2]"), [1.0, 2.0])
                .get("t", &[2])
                .is_err()
        );
        assert!(
            tensors(entry("F32", "[2]"), [1.0, f32::NAN])
                .get("t", &[2])
                .is_err()
        );
        assert!(
            tensors(entry("F32", "[3]"), [1.0, 2.0])
                .get("t", &[3])
                .is_err()
        );
    }
}
