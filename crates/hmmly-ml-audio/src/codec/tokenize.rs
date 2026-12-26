//! A recording to its token file: `hmmly-audio` turns the input into 48 kHz
//! stereo and cuts it into segments, an encoder turns each into codebook ids,
//! and `hmmly-codec-tokens` holds them.

use hmmly_audio::AudioError;
use hmmly_audio::encodec::{Frame as AudioFrame, Framer, InputConverter, SEGMENT};
use hmmly_codec_tokens::{Segment, TokenFile};
use hmmly_compute::ComputeError;
use thiserror::Error;

use super::{DeviceCodecError, SegmentEncoder};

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

/// A recording being tokenized, fed piece by piece. The result does not depend
/// on how the recording is cut into pieces, and only the segment being worked
/// on is held beside the ids. Its futures are not `Send`.
///
/// `progress` is called with the number of segments encoded so far before each
/// next one; returning false stops with [`TokenizeError::Stopped`].
pub struct Tokenization<E> {
    encoder: E,
    channels: usize,
    converter: InputConverter,
    framer: Framer,
    tokens: TokenFile,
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
            channels,
            converter: InputConverter::new(source_rate, channels)?,
            framer: Framer::new(),
            tokens: TokenFile {
                sample_count: 0,
                segments: Vec::new(),
            },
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
        if !interleaved.len().is_multiple_of(self.channels) {
            return Err(AudioError::PartialFrame.into());
        }
        if !interleaved.iter().all(|s| s.is_finite()) {
            return Err(AudioError::NonFinite.into());
        }
        // Until the whole piece is through, a failure leaves a gap.
        self.broken = true;
        for piece in interleaved.chunks(SEGMENT * self.channels) {
            let audio = self.converter.push_interleaved(piece)?;
            self.tokens.sample_count += audio.frames() as u64;
            for segment in self.framer.push(&audio)? {
                encode(&self.encoder, &mut self.tokens, segment, &mut progress).await?;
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
        let audio = self.converter.finish()?;
        self.tokens.sample_count += audio.frames() as u64;
        let mut segments = self.framer.push(&audio)?;
        segments.extend(self.framer.finish());
        for segment in segments {
            encode(&self.encoder, &mut self.tokens, segment, &mut progress).await?;
        }
        Ok(self.tokens)
    }
}

async fn encode(
    encoder: &impl SegmentEncoder,
    tokens: &mut TokenFile,
    segment: AudioFrame,
    progress: &mut impl FnMut(usize) -> bool,
) -> Result<(), TokenizeError> {
    if !progress(tokens.segments.len()) {
        return Err(TokenizeError::Stopped);
    }
    let frames = encoder.encode_segment(&segment.samples).await?;
    tokens.segments.push(Segment {
        scale: f64::from(segment.scale),
        frames,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use hmmly_audio::Planar;
    use pollster::block_on;

    use super::*;
    use crate::model::Frame;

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
}
