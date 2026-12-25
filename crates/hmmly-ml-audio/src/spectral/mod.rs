//! The Spectral model: the mean magnitude spectrum of the audio it learned
//! and a bank of transitions between adjacent frames, over short-time Fourier
//! frames that the caller computes. This module is the model, its input
//! checks, its file ([`Model::load`], [`Model::save`]) and its computation on
//! the CPU ([`cpu`]), which a caller has to choose: nothing falls back to it.

pub mod cpu;
mod file;

pub(crate) use file::{MANIFEST_KEY, load_after_header};

use std::sync::atomic::AtomicBool;

use hmmly_compute::ComputeError;

use serde::{Deserialize, Serialize};

/// The one sample rate, of the frames and of the audio made from them.
pub const SAMPLE_RATE: u32 = 22_050;
/// Most values in a frame.
pub const MAX_BINS: usize = 2049;
/// Most transitions a model keeps.
pub const MAX_TRANSITIONS: usize = 8192;
/// Most frames in one training batch.
pub const MAX_FRAMES: usize = 50_000;
/// Fewest and most frames generated at once.
const GENERATED_FRAMES: (usize, usize) = (8, 110_000);
/// Most frames a batch turns into transitions, roughly: a longer batch is
/// sampled at a stride.
const SAMPLED_PAIRS: usize = 4096;

/// Why a GPU did not do what was asked with the Spectral model.
#[derive(Debug, thiserror::Error)]
pub enum DeviceSpectralError {
    /// The model or the request is refused, or was cancelled.
    #[error(transparent)]
    Spectral(#[from] SpectralError),
    /// The device or its toolkit refused. Nothing falls back to the CPU.
    #[error(transparent)]
    Device(#[from] ComputeError),
}

/// Training and generation on a GPU. Its methods are asynchronous because a
/// browser cannot wait for its GPU. [`cpu`] is the reference.
#[expect(
    async_fn_in_trait,
    reason = "a browser's futures are not Send, so the trait does not ask for it"
)]
pub trait Engine {
    /// Why the device did not do what was asked.
    type Error: std::error::Error + From<SpectralError>;

    /// Learns a batch of frames, as [`cpu::train`] does.
    async fn train(&self, model: &mut Model, frames: &Frames) -> Result<(), Self::Error>;

    /// `seconds` of mono audio at [`SAMPLE_RATE`], as [`cpu::generate`]
    /// makes it. Setting `cancel` stops it after the step under way.
    async fn generate(
        &self,
        model: &Model,
        seconds: f32,
        temperature: f32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, Self::Error>;
}

/// Why frames, a model or a request is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SpectralError {
    /// The preprocessing is not one this model supports.
    #[error(
        "unsupported preprocessing: 22050 Hz, a power-of-two FFT size from 256 to 4096 and a hop of a quarter of it are required"
    )]
    Preprocessing,
    /// The bytes are not 2 to [`MAX_FRAMES`] whole frames of finite values.
    #[error("not between 2 and 50000 whole frames of finite values")]
    Frames,
    /// A model cannot hold frames of this many values.
    #[error("a frame has 2 to 2049 values")]
    Bins,
    /// The model has learned as many frames as it can count.
    #[error("the model cannot count more training frames")]
    TooManyFrames,
    /// The identifier is not 1 to 96 letters, digits, `-` or `_`.
    #[error("invalid model identifier")]
    Id,
    /// Nothing has been learned yet.
    #[error("the model has not been trained")]
    Untrained,
    /// The model's frames are too short to make audio from.
    #[error("the model's frames are too short to make audio from")]
    TooShort,
    /// The audio could not be allocated.
    #[error("not enough memory for the audio")]
    Memory,
    /// The cancel flag was set.
    #[error("cancelled")]
    Cancelled,
}

/// How the caller turned audio into frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preprocessing {
    /// Samples per second; [`SAMPLE_RATE`].
    pub sample_rate: u32,
    /// Samples in one Fourier window.
    pub fft_size: u32,
    /// Samples from one window to the next.
    pub hop_size: u32,
}

impl Preprocessing {
    /// The number of values in one frame.
    ///
    /// # Errors
    /// [`SpectralError::Preprocessing`] for what synthesis cannot honour: it
    /// makes [`SAMPLE_RATE`] audio with a hop of a quarter window.
    pub fn bins(&self) -> Result<usize, SpectralError> {
        if self.sample_rate != SAMPLE_RATE
            || !(256..=4096).contains(&self.fft_size)
            || !self.fft_size.is_power_of_two()
            || self.hop_size != self.fft_size / 4
        {
            return Err(SpectralError::Preprocessing);
        }
        Ok(self.fft_size as usize / 2 + 1)
    }
}

/// A batch of checked frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Frames {
    bins: usize,
    values: Vec<f32>,
}

impl Frames {
    /// Frames from little-endian `f32`, one frame after the other.
    ///
    /// # Errors
    /// [`SpectralError`] for unsupported preprocessing or bytes that are not
    /// 2 to [`MAX_FRAMES`] whole frames of finite values.
    pub fn from_le_bytes(
        bytes: &[u8],
        preprocessing: &Preprocessing,
    ) -> Result<Self, SpectralError> {
        let bins = preprocessing.bins()?;
        let (values, rest) = bytes.as_chunks::<4>();
        let count = values.len() / bins;
        if !rest.is_empty()
            || !values.len().is_multiple_of(bins)
            || !(2..=MAX_FRAMES).contains(&count)
        {
            return Err(SpectralError::Frames);
        }
        let values: Vec<f32> = values.iter().map(|v| f32::from_le_bytes(*v)).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(SpectralError::Frames);
        }
        Ok(Self { bins, values })
    }

    /// The values in one frame.
    #[must_use]
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// The number of frames.
    #[must_use]
    pub fn count(&self) -> usize {
        self.values.len() / self.bins
    }

    /// All values, frame after frame.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// A Spectral model.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    id: String,
    version: u64,
    mean: Vec<f32>,
    /// The transitions, one after the other.
    transitions: Vec<f32>,
    frames_learned: usize,
}

/// What a training step over a batch computes from it, and where.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sampling {
    /// Frames between the first frames of two sampled pairs.
    pub stride: usize,
    /// Transitions the batch adds; zero once the model is full.
    pub pairs: usize,
}

impl Model {
    /// A model that has learned nothing, of frames of `bins` values.
    ///
    /// # Errors
    /// [`SpectralError::Id`] or [`SpectralError::Bins`].
    pub fn new(model_id: &str, bins: usize) -> Result<Self, SpectralError> {
        if !crate::stream::valid_id(model_id) {
            return Err(SpectralError::Id);
        }
        if !(2..=MAX_BINS).contains(&bins) {
            return Err(SpectralError::Bins);
        }
        Ok(Self {
            id: model_id.to_owned(),
            version: 0,
            mean: vec![0.0; bins],
            transitions: Vec::new(),
            frames_learned: 0,
        })
    }

    /// Names the model, with an identifier already checked.
    pub(crate) fn set_model_id(&mut self, model_id: &str) {
        model_id.clone_into(&mut self.id);
    }

    /// The identifier the file carries.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.id
    }

    /// Batches learned.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The values in one frame.
    #[must_use]
    pub fn bins(&self) -> usize {
        self.mean.len()
    }

    /// The mean spectrum.
    #[must_use]
    pub fn mean(&self) -> &[f32] {
        &self.mean
    }

    /// The transitions, [`Model::bins`] values each.
    #[must_use]
    pub fn transitions(&self) -> &[f32] {
        &self.transitions
    }

    /// Frames learned in all.
    #[must_use]
    pub fn frames_learned(&self) -> usize {
        self.frames_learned
    }

    /// The number of values the model holds.
    #[must_use]
    pub fn parameter_count(&self) -> u64 {
        (self.transitions.len() + self.mean.len()) as u64
    }

    /// Readies the model for a batch of `frames` and says what to compute. A
    /// batch with another number of values per frame starts the model anew.
    /// A backend computes the new mean and `pairs` transitions and hands them
    /// to [`Model::learn`].
    ///
    /// # Errors
    /// [`SpectralError::TooManyFrames`] past `i32::MAX` frames in all.
    pub fn prepare(&mut self, frames: &Frames) -> Result<Sampling, SpectralError> {
        if self.bins() != frames.bins {
            self.version = 0;
            self.mean = vec![0.0; frames.bins];
            self.transitions = Vec::new();
            self.frames_learned = 0;
        }
        let count = frames.count();
        if self
            .frames_learned
            .checked_add(count)
            .is_none_or(|total| i32::try_from(total).is_err())
        {
            return Err(SpectralError::TooManyFrames);
        }
        let stride = (count / SAMPLED_PAIRS).max(1);
        let room = MAX_TRANSITIONS.saturating_sub(self.transitions.len() / self.bins());
        let pairs = (count - 1).div_ceil(stride).min(room);
        Ok(Sampling { stride, pairs })
    }

    /// Takes what a backend computed from a batch of `count` frames: the new
    /// mean and the new transitions, as [`Model::prepare`] asked.
    ///
    /// # Errors
    /// [`SpectralError::Frames`] if a length is not the model's or a value is
    /// not finite; the model is unchanged.
    pub fn learn(
        &mut self,
        count: usize,
        mean: Vec<f32>,
        transitions: &[f32],
    ) -> Result<(), SpectralError> {
        let bins = self.bins();
        if mean.len() != bins
            || !transitions.len().is_multiple_of(bins)
            || self.transitions.len() + transitions.len() > MAX_TRANSITIONS * bins
            || mean.iter().chain(transitions).any(|v| !v.is_finite())
        {
            return Err(SpectralError::Frames);
        }
        self.mean = mean;
        self.transitions.extend_from_slice(transitions);
        self.frames_learned += count;
        self.version += 1;
        Ok(())
    }

    /// The shape of `seconds` of audio from this model.
    ///
    /// # Errors
    /// [`SpectralError::Untrained`] before any training;
    /// [`SpectralError::TooShort`] for a frame of fewer than three values,
    /// which a file may state and no training here makes.
    pub fn synthesis(&self, seconds: f32) -> Result<Synthesis, SpectralError> {
        if self.frames_learned == 0 {
            return Err(SpectralError::Untrained);
        }
        let nfft = (self.bins() - 1) * 2;
        let hop = nfft / 4;
        if hop == 0 {
            return Err(SpectralError::TooShort);
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "saturates, and the result is clamped"
        )]
        let wanted = (seconds * SAMPLE_RATE as f32) as usize / hop;
        let frames = wanted.clamp(GENERATED_FRAMES.0, GENERATED_FRAMES.1);
        Ok(Synthesis {
            frames,
            nfft,
            hop,
            samples: frames * hop + nfft,
        })
    }
}

/// The sizes of one generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Synthesis {
    /// Frames to generate.
    pub frames: usize,
    /// Samples in one Fourier window.
    pub nfft: usize,
    /// Samples from one window to the next.
    pub hop: usize,
    /// Samples of audio.
    pub samples: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preprocessing() -> Preprocessing {
        Preprocessing {
            sample_rate: SAMPLE_RATE,
            fft_size: 256,
            hop_size: 64,
        }
    }

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn frames_must_match_the_preprocessing() {
        let good = preprocessing();
        assert_eq!(good.bins(), Ok(129));
        let frames = Frames::from_le_bytes(&bytes(&[0.5; 258]), &good).unwrap();
        assert_eq!((frames.bins(), frames.count()), (129, 2));
        for values in [&[0.0f32; 256][..], &[0.0; 129], &[f32::NAN; 258]] {
            assert_eq!(
                Frames::from_le_bytes(&bytes(values), &good),
                Err(SpectralError::Frames)
            );
        }
        for bad in [
            Preprocessing {
                sample_rate: 44_100,
                ..good
            },
            Preprocessing {
                fft_size: 1000,
                hop_size: 250,
                ..good
            },
            Preprocessing {
                hop_size: 128,
                ..good
            },
        ] {
            assert_eq!(bad.bins(), Err(SpectralError::Preprocessing));
        }
    }

    #[test]
    fn a_batch_is_sampled_within_the_room_left() {
        let mut model = Model::new("m", 129).unwrap();
        let frames = Frames::from_le_bytes(&bytes(&[0.5; 129 * 10]), &preprocessing()).unwrap();
        assert_eq!(
            model.prepare(&frames),
            Ok(Sampling {
                stride: 1,
                pairs: 9
            })
        );
        model.transitions = vec![0.0; (MAX_TRANSITIONS - 4) * 129];
        assert_eq!(model.prepare(&frames).unwrap().pairs, 4);
        model.transitions = vec![0.0; MAX_TRANSITIONS * 129];
        assert_eq!(model.prepare(&frames).unwrap().pairs, 0);
        model.frames_learned = i32::MAX as usize - 9;
        assert_eq!(model.prepare(&frames), Err(SpectralError::TooManyFrames));
        assert!(Model::new("m", 1).is_err() && Model::new("m", 2050).is_err());
        assert!(Model::new("../m", 129).is_err());
    }
}
