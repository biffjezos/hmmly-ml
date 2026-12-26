//! The Spectral model on a CUDA card. `hmmly_ml_audio::spectral` holds the
//! model and its CPU computation, which is the reference for these kernels.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cudarc::driver::{CudaFunction, CudaStream, DriverError, PushKernelArg};
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::{CudaRuntime, GpuClass, KernelSources, SourceFile};
use hmmly_ml_audio::spectral::{DeviceSpectralError, Engine, Frames, Model, SpectralError};

use crate::kernels::{launch, refused};
use crate::shape;

const SOURCES: KernelSources = KernelSources {
    entries: &[(
        GpuClass::Pascal,
        SourceFile {
            name: "spectral.cu",
            text: include_str!("../kernels/spectral.cu"),
        },
    )],
    options: &[],
    headers: &[],
};

/// Samples synthesized by one launch, between looks at the cancel flag.
const SAMPLES_PER_LAUNCH: usize = 1 << 16;

fn driver(error: DriverError) -> DeviceSpectralError<ComputeError> {
    DeviceSpectralError::Device(ComputeError::Launch(format!("CUDA: {error}")))
}

/// Training and generation of the Spectral model on one card. Its methods
/// block until the card is done, though the trait declares them `async`: run
/// them on a thread that may block.
pub struct SpectralEngine {
    stream: Arc<CudaStream>,
    mean: CudaFunction,
    transitions: CudaFunction,
    spectra: CudaFunction,
    synthesis: CudaFunction,
}

impl SpectralEngine {
    /// Compiles the kernels for the card of `runtime`.
    ///
    /// # Errors
    /// If they do not compile or load.
    pub fn new(runtime: &CudaRuntime) -> Result<Self, DeviceSpectralError<ComputeError>> {
        let module = runtime
            .compile_kernels(&SOURCES)
            .map_err(DeviceSpectralError::Device)?
            .module;
        let load = |name| {
            module
                .load_function(name)
                .map_err(|error| ComputeError::Compilation(error.to_string()))
        };
        Ok(Self {
            stream: runtime.default_stream(),
            mean: load("spectral_mean").map_err(DeviceSpectralError::Device)?,
            transitions: load("spectral_transitions").map_err(DeviceSpectralError::Device)?,
            spectra: load("spectral_spectra").map_err(DeviceSpectralError::Device)?,
            synthesis: load("spectral_synthesis").map_err(DeviceSpectralError::Device)?,
        })
    }
}

impl Engine for SpectralEngine {
    type Error = DeviceSpectralError<ComputeError>;

    async fn train(
        &self,
        model: &mut Model,
        frames: &Frames,
    ) -> Result<(), DeviceSpectralError<ComputeError>> {
        let sampling = model.prepare(frames)?;
        let (bins, count) = (frames.bins(), frames.count());
        let batch = self.stream.clone_htod(frames.values()).map_err(driver)?;
        let old = self.stream.clone_htod(model.mean()).map_err(driver)?;
        let mut mean = self.stream.alloc_zeros::<f32>(bins).map_err(driver)?;
        let learned = model.frames_learned();
        let (grid, [frame_count, width, before]) =
            shape::spectral_mean([mean.len(), batch.len(), old.len()], count, bins, learned)
                .map_err(refused)
                .map_err(DeviceSpectralError::Device)?;
        let mut call = self.stream.launch_builder(&self.mean);
        call.arg(&mut mean);
        call.arg(&batch);
        call.arg(&old);
        call.arg(&frame_count).arg(&width).arg(&before);
        launch(&mut call, grid).map_err(DeviceSpectralError::Device)?;

        let mut pairs = Vec::new();
        if sampling.pairs > 0 {
            let mut out = self
                .stream
                .alloc_zeros::<f32>(sampling.pairs * bins)
                .map_err(driver)?;
            let (grid, [frame_count, width, stride, pair_count]) = shape::spectral_transitions(
                [out.len(), batch.len()],
                count,
                bins,
                sampling.stride,
                sampling.pairs,
            )
            .map_err(refused)
            .map_err(DeviceSpectralError::Device)?;
            let mut call = self.stream.launch_builder(&self.transitions);
            call.arg(&mut out);
            call.arg(&batch);
            call.arg(&frame_count).arg(&width);
            call.arg(&stride).arg(&pair_count);
            launch(&mut call, grid).map_err(DeviceSpectralError::Device)?;
            pairs = self.stream.clone_dtoh(&out).map_err(driver)?;
        }
        let mean = self.stream.clone_dtoh(&mean).map_err(driver)?;
        model.learn(count, mean, &pairs)?;
        Ok(())
    }

    async fn generate(
        &self,
        model: &Model,
        seconds: f32,
        temperature: f32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, DeviceSpectralError<ComputeError>> {
        let synthesis = model.synthesis(seconds)?;
        let cancelled = || cancel.load(Ordering::Relaxed);
        if cancelled() {
            return Err(SpectralError::Cancelled.into());
        }
        let bins = model.bins();
        let rows = model.transitions().len() / bins;
        let mean = self.stream.clone_htod(model.mean()).map_err(driver)?;
        // A buffer may not be empty; with no rows the kernel does not read it.
        let transitions = if rows == 0 {
            self.stream.clone_htod(&[0.0f32]).map_err(driver)?
        } else {
            self.stream
                .clone_htod(model.transitions())
                .map_err(driver)?
        };
        let mut spectra = self
            .stream
            .alloc_zeros::<f32>(synthesis.frames * bins)
            .map_err(driver)?;
        let (grid, [width, frames, row_count]) = shape::spectral_spectra(
            [spectra.len(), mean.len(), transitions.len()],
            synthesis.frames,
            bins,
            rows,
        )
        .map_err(refused)
        .map_err(DeviceSpectralError::Device)?;
        let mut call = self.stream.launch_builder(&self.spectra);
        call.arg(&mut spectra);
        call.arg(&mean);
        call.arg(&transitions);
        call.arg(&width).arg(&frames).arg(&row_count);
        call.arg(&temperature);
        launch(&mut call, grid).map_err(DeviceSpectralError::Device)?;

        let mut audio = self
            .stream
            .alloc_zeros::<f32>(synthesis.samples)
            .map_err(driver)?;
        for start in (0..synthesis.samples).step_by(SAMPLES_PER_LAUNCH) {
            if cancelled() {
                return Err(SpectralError::Cancelled.into());
            }
            let count = SAMPLES_PER_LAUNCH.min(synthesis.samples - start);
            let (grid, [width, frames, nfft, hop, first, samples]) = shape::spectral_synthesis(
                [audio.len(), spectra.len()],
                [synthesis.frames, bins, synthesis.nfft, synthesis.hop],
                start,
                count,
            )
            .map_err(refused)
            .map_err(DeviceSpectralError::Device)?;
            let mut call = self.stream.launch_builder(&self.synthesis);
            call.arg(&mut audio);
            call.arg(&spectra);
            call.arg(&width).arg(&frames).arg(&nfft).arg(&hop);
            call.arg(&first).arg(&samples);
            launch(&mut call, grid).map_err(DeviceSpectralError::Device)?;
            // Wait, so that a cancel is seen between launches.
            self.stream.synchronize().map_err(driver)?;
        }
        self.stream.clone_dtoh(&audio).map_err(driver)
    }
}

#[cfg(test)]
mod compile {
    use super::*;

    #[test]
    #[ignore = "requires NVRTC"]
    fn every_kernel_file_compiles() {
        hmmly_compute_cuda::check_every_class(&[SOURCES]).unwrap();
    }
}
