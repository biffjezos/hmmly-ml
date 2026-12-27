//! A recording to its token file: `hmmly-audio` turns the input into 48 kHz
//! stereo and cuts it into segments, an encoder turns each into codebook ids,
//! and `hmmly-codec-tokens` holds them.

use hmmly_audio::AudioError;
use hmmly_audio::encodec::{Frame as AudioSegment, Framer, InputConverter, SEGMENT};
use hmmly_codec_tokens::{Segment, TokenFile};
use hmmly_compute::ComputeError;
use thiserror::Error;

use super::{DeviceCodecError, SegmentEncoder};
use crate::model::Frame;

/// How audio reaches the encoder. It changes whenever the same recording would
/// give the encoder other samples, so tokens stored under another version are
/// not to be reused.
pub const INPUT_VERSION: &str = "stereo-48000-hmmly-v2";

/// Why a recording could not be tokenized.
#[derive(Debug, Error)]
pub enum TokenizeError {
    /// The input was refused.
    #[error(transparent)]
    Audio(#[from] AudioError),
    /// The encoder failed. Nothing falls back to another one.
    #[error(transparent)]
    Encoder(#[from] DeviceCodecError<ComputeError>),
    /// The progress callback said to stop.
    #[error("tokenizing was stopped")]
    Stopped,
    /// An earlier call failed or stopped part way: a segment is missing, so
    /// the recording has to be started again.
    #[error("the tokenization is incomplete and cannot go on")]
    Broken,
}

/// A recording being cut into the segments the encoder takes, for a caller
/// that encodes them elsewhere, such as on several workers: each segment's
/// `samples` go to [`SegmentEncoder::encode_segment`] on their own, in any
/// order, and [`Assembly::tokens`] puts the results together. The file is the
/// one [`Tokenization`] makes.
pub struct Segmenter {
    channels: usize,
    converter: InputConverter,
    framer: Framer,
    sample_count: u64,
    scales: Vec<f64>,
    broken: bool,
}

impl Segmenter {
    /// Starts a recording of `channels` interleaved channels at `source_rate`
    /// Hz.
    ///
    /// # Errors
    /// [`AudioError`] for a rate or channel count that is not accepted.
    pub fn new(source_rate: u32, channels: usize) -> Result<Self, AudioError> {
        Ok(Self {
            channels,
            converter: InputConverter::new(source_rate, channels)?,
            framer: Framer::new(),
            sample_count: 0,
            scales: Vec::new(),
            broken: false,
        })
    }

    /// Takes the next piece, of any length in whole frames, and returns the
    /// segments it completes. A piece with a partial frame or a value that is
    /// not finite is refused and changes nothing. A long piece's segments are
    /// all held at once.
    ///
    /// # Errors
    /// [`TokenizeError`].
    pub fn push(&mut self, interleaved: &[f32]) -> Result<Vec<AudioSegment>, TokenizeError> {
        self.check(interleaved)?;
        // Until the whole piece is through, a failure leaves a gap.
        self.broken = true;
        let audio = self.converter.push_interleaved(interleaved)?;
        self.sample_count += audio.frames() as u64;
        let segments = self.framer.push(&audio)?;
        self.scales
            .extend(segments.iter().map(|s| f64::from(s.scale)));
        self.broken = false;
        Ok(segments)
    }

    /// Ends the recording: its last segments, and what turns the codes of all
    /// of them into the token file.
    ///
    /// # Errors
    /// [`TokenizeError`].
    pub fn finish(mut self) -> Result<(Vec<AudioSegment>, Assembly), TokenizeError> {
        if self.broken {
            return Err(TokenizeError::Broken);
        }
        let audio = self.converter.finish()?;
        self.sample_count += audio.frames() as u64;
        let mut segments = self.framer.push(&audio)?;
        segments.extend(self.framer.finish());
        self.scales
            .extend(segments.iter().map(|s| f64::from(s.scale)));
        let assembly = Assembly {
            sample_count: self.sample_count,
            scales: self.scales,
        };
        Ok((segments, assembly))
    }

    fn check(&self, interleaved: &[f32]) -> Result<(), TokenizeError> {
        if self.broken {
            return Err(TokenizeError::Broken);
        }
        if !interleaved.len().is_multiple_of(self.channels) {
            return Err(AudioError::PartialFrame.into());
        }
        if !interleaved.iter().all(|s| s.is_finite()) {
            return Err(AudioError::NonFinite.into());
        }
        Ok(())
    }
}

/// What a finished [`Segmenter`] knows of its recording beside the codes.
#[derive(Debug)]
pub struct Assembly {
    sample_count: u64,
    scales: Vec<f64>,
}

impl Assembly {
    /// The number of segments the recording was cut into.
    #[must_use]
    pub fn segments(&self) -> usize {
        self.scales.len()
    }

    /// The token file, from the codes of every segment in the order the
    /// segments were handed out.
    ///
    /// # Errors
    /// [`TokenizeError::Broken`] unless there are codes for each of them.
    pub fn tokens(self, codes: Vec<Vec<Frame>>) -> Result<TokenFile, TokenizeError> {
        if codes.len() != self.scales.len() {
            return Err(TokenizeError::Broken);
        }
        let segments = (self.scales.into_iter().zip(codes))
            .map(|(scale, frames)| Segment { scale, frames })
            .collect();
        Ok(TokenFile {
            sample_count: self.sample_count,
            segments,
        })
    }
}

/// A recording being tokenized, fed piece by piece. The result does not depend
/// on how the recording is cut into pieces, and only the segment being worked
/// on is held beside the ids. Its futures are not `Send`.
///
/// `progress` is called with the number of segments encoded so far before each
/// next one; returning false stops with [`TokenizeError::Stopped`].
pub struct Tokenization<E> {
    encoder: E,
    segmenter: Segmenter,
    codes: Vec<Vec<Frame>>,
    broken: bool,
}

impl<E: SegmentEncoder> Tokenization<E> {
    /// Starts a recording of `channels` interleaved channels at `source_rate`
    /// Hz. `encoder` may be a reference, `&dyn SegmentEncoder` too.
    ///
    /// # Errors
    /// [`AudioError`] for a rate or channel count that is not accepted.
    pub fn new(encoder: E, source_rate: u32, channels: usize) -> Result<Self, AudioError> {
        Ok(Self {
            encoder,
            segmenter: Segmenter::new(source_rate, channels)?,
            codes: Vec::new(),
            broken: false,
        })
    }

    /// Takes the next piece, of any length in whole frames, and encodes the
    /// segments it completes. A piece with a partial frame or a value that is
    /// not finite is refused and changes nothing.
    ///
    /// # Errors
    /// [`TokenizeError`].
    pub async fn push(
        &mut self,
        interleaved: &[f32],
        mut progress: impl FnMut(usize) -> bool,
    ) -> Result<(), TokenizeError> {
        if self.broken {
            return Err(TokenizeError::Broken);
        }
        self.segmenter.check(interleaved)?;
        // Until the whole piece is through, a failure leaves a gap.
        self.broken = true;
        for piece in interleaved.chunks(SEGMENT * self.segmenter.channels) {
            for segment in self.segmenter.push(piece)? {
                encode(&self.encoder, &mut self.codes, segment, &mut progress).await?;
            }
        }
        self.broken = false;
        Ok(())
    }

    /// Ends the recording and returns its token file.
    ///
    /// # Errors
    /// [`TokenizeError`].
    pub async fn finish(
        mut self,
        mut progress: impl FnMut(usize) -> bool,
    ) -> Result<TokenFile, TokenizeError> {
        if self.broken {
            return Err(TokenizeError::Broken);
        }
        let (segments, assembly) = self.segmenter.finish()?;
        for segment in segments {
            encode(&self.encoder, &mut self.codes, segment, &mut progress).await?;
        }
        assembly.tokens(self.codes)
    }
}

async fn encode(
    encoder: &impl SegmentEncoder,
    codes: &mut Vec<Vec<Frame>>,
    segment: AudioSegment,
    progress: &mut impl FnMut(usize) -> bool,
) -> Result<(), TokenizeError> {
    if !progress(codes.len()) {
        return Err(TokenizeError::Stopped);
    }
    codes.push(encoder.encode_segment(&segment.samples).await?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use hmmly_audio::Planar;
    use pollster::block_on;

    use super::*;

    /// Numbers the ids of each segment, one per 320 samples.
    struct Counting;

    #[async_trait(?Send)]
    impl SegmentEncoder for Counting {
        async fn encode_segment(
            &self,
            audio: &Planar,
        ) -> Result<Vec<Frame>, DeviceCodecError<ComputeError>> {
            let count = u16::try_from(audio.frames().div_ceil(320)).unwrap();
            Ok((0..count).map(|i| [i, 1, 2, 3]).collect())
        }
    }

    fn tokenize(pieces: usize, rate: u32, channels: usize, frames: usize) -> TokenFile {
        let audio = vec![0.25; frames * channels];
        let mut run = Tokenization::new(&Counting, rate, channels).unwrap();
        for piece in audio.chunks(audio.len().div_ceil(pieces).next_multiple_of(channels)) {
            block_on(run.push(piece, |_| true)).unwrap();
        }
        block_on(run.finish(|_| true)).unwrap()
    }

    #[test]
    fn however_it_is_cut_the_file_is_the_same() {
        let whole = tokenize(1, 48_000, 2, 50_000);
        // A full segment, and the rest from one stride on.
        assert_eq!(whole.sample_count, 50_000);
        let lengths: Vec<_> = whole.segments.iter().map(|s| s.frames.len()).collect();
        assert_eq!(lengths, [150, 8]);
        assert_eq!(tokenize(7, 48_000, 2, 50_000), whole);
        assert_eq!(tokenize(3, 44_100, 1, 44_100).sample_count, 48_000);
    }

    #[test]
    fn a_stopped_run_does_not_go_on_and_a_refused_piece_changes_nothing() {
        let mut run = Tokenization::new(&Counting, 48_000, 2).unwrap();
        for refused in [&[0.0][..], &[f32::NAN, 0.0]] {
            assert!(matches!(
                block_on(run.push(refused, |_| true)),
                Err(TokenizeError::Audio(_))
            ));
        }
        assert!(matches!(
            block_on(run.push(&vec![0.0; 4 * SEGMENT], |done| done < 1)),
            Err(TokenizeError::Stopped)
        ));
        assert!(matches!(
            block_on(run.push(&[0.0, 0.0], |_| true)),
            Err(TokenizeError::Broken)
        ));
        assert!(matches!(
            block_on(run.finish(|_| true)),
            Err(TokenizeError::Broken)
        ));
    }

    #[test]
    fn segments_encoded_apart_and_out_of_order_make_the_same_file() {
        let audio = vec![0.25; 130_000 * 2];
        let mut cut = Segmenter::new(48_000, 2).unwrap();
        let mut segments = Vec::new();
        for piece in audio.chunks(30_002) {
            segments.extend(cut.push(piece).unwrap());
        }
        let (rest, assembly) = cut.finish().unwrap();
        segments.extend(rest);
        assert_eq!(assembly.segments(), segments.len());
        let mut codes: Vec<_> = segments
            .iter()
            .rev()
            .map(|s| block_on(Counting.encode_segment(&s.samples)).unwrap())
            .collect();
        codes.reverse();
        let file = assembly.tokens(codes).unwrap();
        assert_eq!(file, tokenize(1, 48_000, 2, 130_000));
    }

    #[test]
    fn a_file_needs_the_codes_of_every_segment() {
        let mut cut = Segmenter::new(48_000, 2).unwrap();
        cut.push(&[0.0; 200]).unwrap();
        let (segments, assembly) = cut.finish().unwrap();
        assert_eq!(segments.len(), 1);
        assert!(matches!(
            assembly.tokens(Vec::new()),
            Err(TokenizeError::Broken)
        ));
    }
}
