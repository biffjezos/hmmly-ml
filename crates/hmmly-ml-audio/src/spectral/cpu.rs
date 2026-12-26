//! The Spectral model computed on the CPU, step for step as the CUDA kernels
//! compute it. A caller chooses this; nothing falls back to it. Synthesis
//! sums every frequency of every window, so long audio takes minutes.

use std::sync::atomic::{AtomicBool, Ordering};

use super::{Frames, Model, SpectralError};

const TAU: f32 = 6.283_185_5;

/// Learns a batch of frames.
///
/// # Errors
/// [`SpectralError`] if the model cannot take more frames or a result is not
/// finite; the model keeps what it had, or, for a batch of another frame
/// size, has started anew.
pub fn train(model: &mut Model, frames: &Frames) -> Result<(), SpectralError> {
    let sampling = model.prepare(frames)?;
    let (bins, count) = (frames.bins(), frames.count());
    let values = frames.values();
    #[expect(clippy::cast_precision_loss, reason = "as the kernel computes it")]
    let (learned, total) = (
        model.frames_learned as f32,
        (model.frames_learned + count) as f32,
    );
    let mean: Vec<f32> = (0..bins)
        .map(|bin| {
            let sum = values
                .iter()
                .skip(bin)
                .step_by(bins)
                .fold(model.mean[bin] * learned, |sum, value| sum + value);
            sum / total
        })
        .collect();
    let length = sampling
        .pairs
        .checked_mul(bins)
        .ok_or(SpectralError::Memory)?;
    let mut transitions =
        hmmly_compute_cpu::zeroed_f32(length).map_err(|_| SpectralError::Memory)?;
    for (pair, out) in transitions.chunks_exact_mut(bins).enumerate() {
        let first = pair * sampling.stride;
        if first + 1 >= count {
            continue;
        }
        let a = &values[first * bins..][..bins];
        let b = &values[(first + 1) * bins..][..bins];
        let peak = |frame: &[f32]| frame.iter().copied().fold(1e-6, f32::max);
        let (max_a, max_b) = (peak(a), peak(b));
        for ((out, a), b) in out.iter_mut().zip(a).zip(b) {
            *out = (a / max_a + b / max_b) * 0.5;
        }
    }
    model.learn(count, mean, &transitions)
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// The generated magnitudes, `frames` frames one after the other.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the seed wraps, and transitions beyond u32 do not fit in memory"
)]
fn spectra(
    model: &Model,
    frames: usize,
    temperature: f32,
    cancel: &AtomicBool,
) -> Result<Vec<f32>, SpectralError> {
    let bins = model.bins();
    let rows = (model.transitions.len() / bins) as u32;
    let mut out =
        hmmly_compute_cpu::reserve_f32(frames * bins).map_err(|_| SpectralError::Memory)?;
    for frame in 0..frames {
        if cancel.load(Ordering::Relaxed) {
            return Err(SpectralError::Cancelled);
        }
        let seed = (frame as u32).wrapping_add(12_345);
        let chosen = (rows > 0).then(|| {
            let a = (hash(seed) % rows) as usize;
            let b = (hash(seed.wrapping_add(98_765)) % rows) as usize;
            (a * bins, b * bins)
        });
        for bin in 0..bins {
            let mean = model.mean[bin];
            let value = chosen.map_or(mean, |(a, b)| {
                model.transitions[a + bin] * 0.92 + model.transitions[b + bin] * 0.08 * temperature
            });
            let envelope = mean.max(0.0);
            out.push(value.max(0.0) * (0.2 + envelope.min(3.0) * 0.8));
        }
    }
    Ok(out)
}

/// `seconds` of mono audio at [`super::SAMPLE_RATE`].
///
/// Setting `cancel` stops it within a few samples.
///
/// # Errors
/// [`SpectralError`] if the model cannot make audio, the memory cannot be had
/// or `cancel` is set.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "as the kernel computes it"
)]
pub fn generate(
    model: &Model,
    seconds: f32,
    temperature: f32,
    cancel: &AtomicBool,
) -> Result<Vec<f32>, SpectralError> {
    let shape = model.synthesis(seconds)?;
    let bins = model.bins();
    let spectra = spectra(model, shape.frames, temperature, cancel)?;
    let nfft = shape.nfft;
    let sample = |sample: usize| {
        let first = (sample + 1).saturating_sub(nfft) / shape.hop;
        let last = (sample / shape.hop).min(shape.frames - 1);
        let (mut sum, mut normalization) = (0.0f32, 0.0f32);
        for frame in first..=last {
            let Some(position) = sample.checked_sub(frame * shape.hop).filter(|&p| p < nfft) else {
                continue;
            };
            let mut value = 0.0f32;
            for (k, magnitude) in spectra[frame * bins..][..bins].iter().enumerate() {
                let seed = (frame as u32)
                    .wrapping_mul(104_729)
                    .wrapping_add((k as u32).wrapping_mul(7919))
                    .wrapping_add(1);
                let phase = hash(seed) as f32 / u32::MAX as f32 * TAU;
                let angle = TAU * k as f32 * position as f32 / nfft as f32 + phase;
                value += magnitude * angle.cos();
            }
            value /= bins as f32;
            let window = 0.5 - 0.5 * (TAU * position as f32 / (nfft - 1) as f32).cos();
            sum += value * window;
            normalization += window * window;
        }
        if normalization > 1e-6 {
            sum / normalization
        } else {
            0.0
        }
    };
    let mut audio =
        hmmly_compute_cpu::zeroed_f32(shape.samples).map_err(|_| SpectralError::Memory)?;
    let fill = |start: usize, out: &mut [f32]| {
        for (offset, value) in out.iter_mut().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            *value = sample(start + offset);
        }
    };
    // One thread where there is only one, as in a browser, which cannot
    // start more.
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    if threads == 1 {
        fill(0, &mut audio);
    } else {
        let piece = shape.samples.div_ceil(threads);
        let fill = &fill;
        std::thread::scope(|scope| {
            for (index, out) in audio.chunks_mut(piece).enumerate() {
                scope.spawn(move || fill(index * piece, out));
            }
        });
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(SpectralError::Cancelled);
    }
    Ok(audio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral::{Preprocessing, SAMPLE_RATE};

    static RUN: AtomicBool = AtomicBool::new(false);

    fn frames(values: &[[f32; 129]]) -> Frames {
        let bytes: Vec<u8> = values
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let preprocessing = Preprocessing {
            sample_rate: SAMPLE_RATE,
            fft_size: 256,
            hop_size: 64,
        };
        Frames::from_le_bytes(&bytes, &preprocessing).unwrap()
    }

    #[test]
    fn training_keeps_a_running_mean_and_normalised_pairs() {
        let mut model = Model::new("m", 129).unwrap();
        train(&mut model, &frames(&[[1.0; 129], [3.0; 129]])).unwrap();
        assert_eq!(model.mean(), [2.0; 129]);
        assert_eq!(model.transitions(), [1.0; 129]);
        train(&mut model, &frames(&[[5.0; 129], [7.0; 129]])).unwrap();
        assert_eq!(model.mean(), [4.0; 129]);
        assert_eq!((model.frames_learned(), model.version()), (4, 2));
        assert_eq!(model.parameter_count(), 3 * 129);
    }

    #[test]
    fn generation_is_repeatable_and_bounded() {
        let mut model = Model::new("m", 129).unwrap();
        assert_eq!(
            generate(&model, 1.0, 1.0, &RUN),
            Err(SpectralError::Untrained)
        );
        train(&mut model, &frames(&[[0.5; 129], [1.0; 129], [0.25; 129]])).unwrap();
        let audio = generate(&model, 0.0, 0.8, &RUN).unwrap();
        // At least eight frames.
        assert_eq!(audio.len(), 8 * 64 + 256);
        assert!(audio.iter().all(|s| s.is_finite()) && audio.iter().any(|&s| s != 0.0));
        assert_eq!(generate(&model, 0.0, 0.8, &RUN).unwrap(), audio);
        assert_ne!(generate(&model, 0.0, 2.0, &RUN).unwrap(), audio);
        assert_eq!(
            generate(&model, 600.0, 1.0, &AtomicBool::new(true)),
            Err(SpectralError::Cancelled)
        );
    }
}
