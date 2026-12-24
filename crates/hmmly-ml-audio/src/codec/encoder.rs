//! The encoder: one segment of audio to codebook ids at 6 kbit/s.

use hmmly_audio::Planar;
use hmmly_compute_cpu::{MatmulShape, Transpose, matmul_f32, reserve_f32};

use super::net::EncoderNet;
use super::ops::{Conv, Cpu, Lstm, Signal};
use super::{CodecError, EMBEDDING, SAMPLES_PER_FRAME, SEGMENT_FRAMES};
use crate::config::CODEBOOK_SIZE;
use crate::model::Frame;

/// The loaded encoder.
#[derive(Debug)]
pub struct EncodecEncoder {
    pub(super) net: EncoderNet<Conv, Lstm>,
    /// Each `[CODEBOOK_SIZE, 128]`.
    pub(super) codebooks: Vec<Vec<f32>>,
}

impl EncodecEncoder {
    /// The layers, for a device to run.
    #[must_use]
    pub fn net(&self) -> &EncoderNet<Conv, Lstm> {
        &self.net
    }

    /// Encodes one segment of 48 kHz stereo, already divided by its loudness
    /// scale (`hmmly-audio`'s `encodec::Framer` cuts and scales segments). It
    /// gives one frame per started 320 samples.
    ///
    /// # Errors
    /// [`CodecError`] for audio that is not stereo, empty, longer than a
    /// segment, or leads to values that are not finite.
    pub fn encode_segment(&self, audio: &Planar) -> Result<Vec<Frame>, CodecError> {
        self.codes(&self.embedding(audio)?)
    }

    /// The network's output for a segment, before quantisation; a device's is
    /// compared with it.
    ///
    /// # Errors
    /// As [`Self::signal`], and if a matrix operation fails.
    pub fn embedding(&self, audio: &Planar) -> Result<Signal, CodecError> {
        Ok(self.net.forward(&Cpu, &Self::signal(audio)?)?)
    }

    /// A segment as the network's input.
    ///
    /// # Errors
    /// [`CodecError`] for audio that is not stereo, empty or longer than a
    /// segment.
    pub fn signal(audio: &Planar) -> Result<Signal, CodecError> {
        let samples = audio.frames();
        if audio.channel_count() != 2
            || samples == 0
            || samples > SEGMENT_FRAMES * SAMPLES_PER_FRAME
        {
            return Err(CodecError::Segment("audio shape"));
        }
        let mut data = reserve_f32(2 * samples)?;
        for channel in 0..2 {
            data.extend_from_slice(audio.channel(channel).unwrap_or_default());
        }
        Ok(Signal {
            channels: 2,
            time: samples,
            data,
        })
    }

    /// The codes of the network's output.
    ///
    /// # Errors
    /// [`CodecError`] if it is not a finite `[128, frames]` embedding.
    pub fn codes(&self, embedding: &Signal) -> Result<Vec<Frame>, CodecError> {
        if embedding.channels != EMBEDDING || embedding.data.len() != EMBEDDING * embedding.time {
            return Err(CodecError::Segment("embedding shape"));
        }
        if embedding.data.iter().any(|v| !v.is_finite()) {
            return Err(CodecError::NotFinite);
        }
        self.quantize(embedding)
    }

    /// Residual vector quantisation: each codebook takes the nearest entry to
    /// what the ones before it left over.
    fn quantize(&self, embedding: &Signal) -> Result<Vec<Frame>, CodecError> {
        let time = embedding.time;
        // `[time, 128]`.
        let mut rest = reserve_f32(time * EMBEDDING)?;
        for t in 0..time {
            rest.extend((0..EMBEDDING).map(|c| embedding.data[c * time + t]));
        }
        let mut frames = vec![Frame::default(); time];
        for (book, entries) in self.codebooks.iter().enumerate() {
            let shape = MatmulShape {
                rows: time,
                inner: EMBEDDING,
                cols: CODEBOOK_SIZE,
            };
            let dots = matmul_f32(&rest, Transpose::No, entries, Transpose::Yes, shape)?;
            let norms: Vec<f32> = entries
                .chunks_exact(EMBEDDING)
                .map(|e| e.iter().map(|v| v * v).sum())
                .collect();
            for ((frame, row), dots) in frames
                .iter_mut()
                .zip(rest.chunks_exact_mut(EMBEDDING))
                .zip(dots.chunks_exact(CODEBOOK_SIZE))
            {
                // Nearest is the smallest |e|² - 2 x·e; the first one wins.
                let mut best = (0, f32::INFINITY);
                for (code, (norm, dot)) in norms.iter().zip(dots).enumerate() {
                    let distance = norm - 2.0 * dot;
                    if distance < best.1 {
                        best = (code, distance);
                    }
                }
                let entry = &entries[best.0 * EMBEDDING..][..EMBEDDING];
                for (value, e) in row.iter_mut().zip(entry) {
                    *value -= e;
                }
                frame[book] = u16::try_from(best.0).map_err(|_| CodecError::Segment("code"))?;
            }
        }
        Ok(frames)
    }
}
