//! The Spectral model on a wgpu device. Every dispatch is small, so that a
//! browser's watchdog lets it finish, and a cancel is seen between them.

use std::sync::atomic::{AtomicBool, Ordering};

use hmmly_compute::ComputeError;
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::spectral::{DeviceSpectralError, Engine, Frames, Model, SpectralError};

use crate::shape;
use hmmly_ml_wgpu::{self as gpu, Gpu};

/// Frame values one dispatch of training reads, about.
const VALUES_PER_DISPATCH: usize = 1 << 19;
/// Samples one dispatch of synthesis makes.
const SAMPLES_PER_DISPATCH: usize = 1 << 13;

/// The fields of the kernels' `Params`.
#[derive(Default)]
struct Params {
    bins: usize,
    count: usize,
    rows: usize,
    first_frame: usize,
    nfft: usize,
    hop: usize,
    start: usize,
    samples: usize,
    temperature: f32,
}

impl Params {
    /// Eight integers and the temperature.
    fn bytes(&self) -> Result<Vec<u8>, ComputeError> {
        let mut bytes = gpu::words(&[
            self.bins,
            self.count,
            self.rows,
            self.first_frame,
            self.nfft,
            self.hop,
            self.start,
            self.samples,
        ])?;
        bytes.extend_from_slice(&self.temperature.to_le_bytes());
        Ok(gpu::padded(bytes))
    }
}

/// Training and generation of the Spectral model on one device.
pub struct SpectralEngine {
    gpu: Gpu,
    mean_add: wgpu::ComputePipeline,
    transitions: wgpu::ComputePipeline,
    spectra: wgpu::ComputePipeline,
    synthesis: wgpu::ComputePipeline,
}

impl SpectralEngine {
    /// Builds the kernels for `device`.
    ///
    /// # Errors
    /// If the device refuses them.
    pub async fn new(device: &WgpuDevice) -> Result<Self, DeviceSpectralError<ComputeError>> {
        Self::on(Gpu::new(device)).await
    }

    pub(crate) async fn on(gpu: Gpu) -> Result<Self, DeviceSpectralError<ComputeError>> {
        let build = gpu.clone();
        gpu.guarded(DeviceSpectralError::Device, async move {
            let source = include_str!("../kernels/spectral.wgsl");
            let pipeline = |entry| gpu::pipeline(build.device(), source, entry);
            Ok(Self {
                mean_add: pipeline("mean_add"),
                transitions: pipeline("transitions"),
                spectra: pipeline("spectra"),
                synthesis: pipeline("synthesis"),
                gpu: build.clone(),
            })
        })
        .await
    }

    async fn learn(
        &self,
        model: &mut Model,
        frames: &Frames,
    ) -> Result<(), DeviceSpectralError<ComputeError>> {
        let sampling = model.prepare(frames)?;
        let (bins, count) = (frames.bins(), frames.count());
        let values = frames.values();
        #[expect(clippy::cast_precision_loss, reason = "as the CPU computes it")]
        let (learned, total) = (
            model.frames_learned() as f32,
            (model.frames_learned() + count) as f32,
        );
        let start: Vec<f32> = model.mean().iter().map(|mean| mean * learned).collect();
        let sum = self
            .gpu
            .upload(&start)
            .map_err(DeviceSpectralError::Device)?;
        let per_dispatch = (VALUES_PER_DISPATCH / bins).max(1);
        for chunk in values.chunks(per_dispatch * bins) {
            let batch = self
                .gpu
                .upload(chunk)
                .map_err(DeviceSpectralError::Device)?;
            let params = Params {
                bins,
                count: chunk.len() / bins,
                ..Params::default()
            };
            let groups = shape::mean_add([sum.len, batch.len], params.count, bins)
                .map_err(DeviceSpectralError::Device)?;
            let storage = [(1, &sum), (2, &batch)];
            self.gpu.dispatch(
                &self.mean_add,
                &params.bytes().map_err(DeviceSpectralError::Device)?,
                &storage,
                [groups, 1],
            );
        }
        let mut mean = self
            .gpu
            .download(&sum)
            .await
            .map_err(DeviceSpectralError::Device)?;
        for value in &mut mean {
            *value /= total;
        }

        let mut transitions = Vec::with_capacity(sampling.pairs * bins);
        let per_dispatch = (VALUES_PER_DISPATCH / (2 * bins)).max(1);
        for first in (0..sampling.pairs).step_by(per_dispatch) {
            let pairs = per_dispatch.min(sampling.pairs - first);
            let mut gathered = Vec::with_capacity(pairs * 2 * bins);
            for pair in first..first + pairs {
                let at = pair * sampling.stride * bins;
                let both = values.get(at..at + 2 * bins).ok_or(SpectralError::Frames)?;
                gathered.extend_from_slice(both);
            }
            let batch = self
                .gpu
                .upload(&gathered)
                .map_err(DeviceSpectralError::Device)?;
            let out = self
                .gpu
                .zeros(pairs * bins)
                .map_err(DeviceSpectralError::Device)?;
            let params = Params {
                bins,
                count: pairs,
                ..Params::default()
            };
            let groups = shape::transitions([out.len, batch.len], pairs, bins)
                .map_err(DeviceSpectralError::Device)?;
            let storage = [(1, &out), (2, &batch)];
            self.gpu.dispatch(
                &self.transitions,
                &params.bytes().map_err(DeviceSpectralError::Device)?,
                &storage,
                [groups, 1],
            );
            transitions.extend(
                self.gpu
                    .download(&out)
                    .await
                    .map_err(DeviceSpectralError::Device)?,
            );
        }
        model.learn(count, mean, &transitions)?;
        Ok(())
    }

    async fn play(
        &self,
        model: &Model,
        seconds: f32,
        temperature: f32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, DeviceSpectralError<ComputeError>> {
        let song = model.synthesis(seconds)?;
        let bins = model.bins();
        let rows = model.transitions().len() / bins;
        let mean = self
            .gpu
            .upload(model.mean())
            .map_err(DeviceSpectralError::Device)?;
        // A buffer may not be empty; with no rows the kernel does not read it.
        let transitions = if rows == 0 {
            self.gpu
                .upload(&[0.0])
                .map_err(DeviceSpectralError::Device)?
        } else {
            self.gpu
                .upload(model.transitions())
                .map_err(DeviceSpectralError::Device)?
        };
        let mut audio = Vec::new();
        audio
            .try_reserve_exact(song.samples)
            .map_err(|_| SpectralError::Memory)?;
        for start in (0..song.samples).step_by(SAMPLES_PER_DISPATCH) {
            if cancel.load(Ordering::Relaxed) {
                return Err(SpectralError::Cancelled.into());
            }
            let count = SAMPLES_PER_DISPATCH.min(song.samples - start);
            let (first_frame, window) =
                shape::overlapping(start, count, [song.frames, song.nfft, song.hop])
                    .map_err(DeviceSpectralError::Device)?;
            let spectra = self
                .gpu
                .zeros(window * bins)
                .map_err(DeviceSpectralError::Device)?;
            let params = Params {
                bins,
                count: window,
                rows,
                first_frame,
                temperature,
                ..Params::default()
            };
            let groups =
                shape::spectra([spectra.len, mean.len, transitions.len], window, bins, rows)
                    .map_err(DeviceSpectralError::Device)?;
            let storage = [(1, &spectra), (2, &mean), (3, &transitions)];
            self.gpu.dispatch(
                &self.spectra,
                &params.bytes().map_err(DeviceSpectralError::Device)?,
                &storage,
                [groups, 1],
            );

            let out = self.gpu.zeros(count).map_err(DeviceSpectralError::Device)?;
            let params = Params {
                bins,
                rows: song.frames,
                first_frame,
                nfft: song.nfft,
                hop: song.hop,
                start,
                samples: count,
                ..Params::default()
            };
            let groups = shape::synthesis([out.len, spectra.len], count, window, bins)
                .map_err(DeviceSpectralError::Device)?;
            let storage = [(1, &out), (2, &spectra)];
            self.gpu.dispatch(
                &self.synthesis,
                &params.bytes().map_err(DeviceSpectralError::Device)?,
                &storage,
                [groups, 1],
            );
            // Reading each piece back also lets a browser see a cancel.
            audio.extend(
                self.gpu
                    .download(&out)
                    .await
                    .map_err(DeviceSpectralError::Device)?,
            );
        }
        Ok(audio)
    }
}

impl Engine for SpectralEngine {
    type Error = DeviceSpectralError<ComputeError>;

    async fn train(&self, model: &mut Model, frames: &Frames) -> Result<(), Self::Error> {
        self.gpu
            .guarded(DeviceSpectralError::Device, self.learn(model, frames))
            .await
    }

    async fn generate(
        &self,
        model: &Model,
        seconds: f32,
        temperature: f32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, Self::Error> {
        self.gpu
            .guarded(
                DeviceSpectralError::Device,
                self.play(model, seconds, temperature, cancel),
            )
            .await
    }
}

#[cfg(test)]
mod tests {
    use hmmly_ml_audio::check::{TOLERANCE, compare_spectral, difference};
    use hmmly_ml_audio::spectral::{Preprocessing, SAMPLE_RATE, cpu};
    use pollster::block_on;

    use super::*;
    use hmmly_ml_wgpu::test_device::gpu;

    static RUN: AtomicBool = AtomicBool::new(false);

    #[test]
    fn the_kernels_are_valid_wgsl() {
        let module =
            naga::front::wgsl::parse_str(include_str!("../kernels/spectral.wgsl")).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    fn training_and_generation_agree_with_the_cpu() {
        let engine = block_on(SpectralEngine::on(gpu())).unwrap();
        let found = block_on(compare_spectral(&engine)).unwrap();
        assert!(found <= TOLERANCE, "{found}");
    }

    /// Frames of the largest size, over several dispatches, and audio over
    /// several pieces.
    #[test]
    fn work_split_over_dispatches_agrees_with_the_cpu() {
        let preprocessing = Preprocessing {
            sample_rate: SAMPLE_RATE,
            fft_size: 4096,
            hop_size: 1024,
        };
        let bytes: Vec<u8> = (0..2049 * 300u32)
            .flat_map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "a small remainder")]
                let value = (i.wrapping_mul(2_654_435_761) % 1000) as f32 / 1000.0;
                value.to_le_bytes()
            })
            .collect();
        let frames = Frames::from_le_bytes(&bytes, &preprocessing).unwrap();
        let mut reference = Model::new("m", 2049).unwrap();
        let mut device = reference.clone();
        let engine = block_on(SpectralEngine::on(gpu())).unwrap();
        cpu::train(&mut reference, &frames).unwrap();
        block_on(engine.train(&mut device, &frames)).unwrap();
        assert_eq!(device.frames_learned(), 300);
        assert!(difference(reference.mean(), device.mean(), 1e-3) <= TOLERANCE);
        assert!(difference(reference.transitions(), device.transitions(), 1e-3) <= TOLERANCE);
        // 9 frames of 1024 samples: two pieces.
        let expected = cpu::generate(&reference, 0.3, 0.8, &RUN).unwrap();
        let played = block_on(engine.generate(&reference, 0.3, 0.8, &RUN)).unwrap();
        assert!(expected.len() > SAMPLES_PER_DISPATCH);
        let found = difference(&expected, &played, 1e-3);
        assert!(found <= 1e-2, "{found}");

        let cancelled = AtomicBool::new(true);
        assert!(matches!(
            block_on(engine.generate(&reference, 1.0, 0.8, &cancelled)),
            Err(DeviceSpectralError::Spectral(SpectralError::Cancelled))
        ));
    }
}
