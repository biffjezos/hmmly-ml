//! The decoder of `facebook/encodec_48khz` (Défossez et al. 2022,
//! arXiv:2210.13438) on the CPU: codebook ids to 48 kHz stereo.
//!
//! One segment is up to [`SEGMENT_FRAMES`] frames and decodes to 320 samples
//! per frame and channel. [`EncodecDecoder::decode`] cuts a song into
//! segments; `hmmly-audio` (`hmmly-media`) scales and joins them, overlapping
//! by 1%.

mod ops;
mod weights;

use std::sync::atomic::{AtomicBool, Ordering};

use hmmly_audio::encodec::{Frame as AudioFrame, STRIDE, overlap_add};
use hmmly_audio::{AudioError, MAX_DURATION_SECONDS, Planar};
use thiserror::Error;

use crate::config::{CODEBOOK_SIZE, CODEBOOKS, FRAME_RATE};
use crate::model::Frame;
use ops::{Conv, Lstm, Signal, Upsample, add, elu};
pub use weights::{WEIGHTS_BYTES, WEIGHTS_SHA256, WeightsError};

/// Frames in a full segment: one second.
pub const SEGMENT_FRAMES: usize = 150;
/// Samples per channel one frame decodes to.
pub const SAMPLES_PER_FRAME: usize = 320;
const EMBEDDING: usize = 128;

/// Why a segment could not be decoded.
#[derive(Debug, Error)]
pub enum CodecError {
    /// The segment is empty or too long, or a code is out of range.
    #[error("invalid segment: {0}")]
    Segment(&'static str),
    /// A matrix operation failed.
    #[error(transparent)]
    Op(#[from] hmmly_compute_cpu::OpError),
    /// The weights produced a value that is not finite.
    #[error("the decoded audio is not finite")]
    NotFinite,
    /// The segments could not be joined.
    #[error(transparent)]
    Audio(#[from] AudioError),
    /// The cancel flag was set.
    #[error("decoding was cancelled")]
    Cancelled,
}

/// A residual unit: two convolutions beside a shortcut.
#[derive(Debug)]
struct Residual {
    narrow: Conv,
    widen: Conv,
    shortcut: Conv,
}

/// One upsampling stage.
#[derive(Debug)]
struct Stage {
    up: Upsample,
    residual: Residual,
}

/// The loaded decoder.
#[derive(Debug)]
pub struct EncodecDecoder {
    /// Each `[CODEBOOK_SIZE, 128]`.
    codebooks: Vec<Vec<f32>>,
    input: Conv,
    lstm: Vec<Lstm>,
    stages: Vec<Stage>,
    output: Conv,
}

impl EncodecDecoder {
    /// The sum of the codebook vectors of every frame, `[128, frames]`.
    fn embed(&self, frames: &[Frame]) -> Result<Signal, CodecError> {
        if frames.is_empty() || frames.len() > SEGMENT_FRAMES {
            return Err(CodecError::Segment("frame count"));
        }
        let time = frames.len();
        let mut data = hmmly_compute_cpu::zeroed_f32(EMBEDDING * time)?;
        for (t, frame) in frames.iter().enumerate() {
            for (book, &code) in self.codebooks.iter().zip(frame) {
                let code = usize::from(code);
                if code >= CODEBOOK_SIZE {
                    return Err(CodecError::Segment("code"));
                }
                let vector = &book[code * EMBEDDING..(code + 1) * EMBEDDING];
                for (channel, &v) in vector.iter().enumerate() {
                    data[channel * time + t] += v;
                }
            }
        }
        Ok(Signal {
            channels: EMBEDDING,
            time,
            data,
        })
    }

    /// Decodes one segment to the left and right channel, still divided by the
    /// segment's loudness scale.
    ///
    /// # Errors
    /// [`CodecError`] for an empty or too long segment, a code outside the
    /// codebooks, or a result that is not finite.
    pub fn decode_segment(&self, frames: &[Frame]) -> Result<[Vec<f32>; 2], CodecError> {
        const { assert!(CODEBOOKS == 4) };
        let mut x = self.input.apply(&self.embed(frames)?)?;
        let skip = x.clone();
        for layer in &self.lstm {
            x = layer.apply(&x)?;
        }
        x = add(x, &skip)?;
        for stage in &self.stages {
            x = stage.up.apply(&elu(x))?;
            let shortcut = stage.residual.shortcut.apply(&x)?;
            let narrow = stage.residual.narrow.apply(&elu(x))?;
            x = add(stage.residual.widen.apply(&elu(narrow))?, &shortcut)?;
        }
        let out = self.output.apply(&elu(x))?;
        if out.data.iter().any(|v| !v.is_finite()) {
            return Err(CodecError::NotFinite);
        }
        let mut left = out.data;
        let right = left.split_off(out.time);
        Ok([left, right])
    }

    /// Decodes a song: consecutive segments of [`SEGMENT_FRAMES`] frames, each
    /// multiplied by `scale` (the model's `decode_scale`) and joined. The
    /// result is 48 kHz stereo and empty for no frames. `cancel` is checked
    /// before every segment.
    ///
    /// # Errors
    /// [`CodecError`] for a `scale` that is not positive, a song longer than
    /// `hmmly-audio` accepts, a cancelled run, or as [`Self::decode_segment`].
    pub fn decode(
        &self,
        frames: &[Frame],
        scale: f32,
        cancel: &AtomicBool,
    ) -> Result<Planar, CodecError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(CodecError::Segment("scale"));
        }
        check_length(frames.len())?;
        let mut segments = Vec::new();
        for (index, frames) in frames.chunks(SEGMENT_FRAMES).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(CodecError::Cancelled);
            }
            let [left, right] = self.decode_segment(frames)?;
            segments.push(AudioFrame {
                offset: index * STRIDE,
                scale,
                samples: Planar::from_channels(vec![left, right])?,
            });
        }
        Ok(overlap_add(&segments)?)
    }
}

/// Refuses, before any work, a song that could not be joined afterwards.
fn check_length(frames: usize) -> Result<(), CodecError> {
    let limit = u64::from(MAX_DURATION_SECONDS) * u64::from(FRAME_RATE);
    if u64::try_from(frames).map_or(true, |frames| frames > limit) {
        return Err(AudioError::TooLong.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_hour_is_the_longest_song() {
        let hour = 3_600 * 150;
        assert!(check_length(hour).is_ok());
        assert!(check_length(hour + 1).is_err());
    }
}
