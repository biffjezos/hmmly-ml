//! The Spectral model on a CUDA card. `hmmly_ml_audio::spectral` holds the
//! model and its CPU computation, which is the reference for these kernels.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cudarc::driver::{CudaFunction, CudaStream, DriverError, PushKernelArg};
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::{CudaRuntime, GpuClass, KernelSources, SourceFile};
use hmmly_ml_audio::spectral::{Frames, Model, SpectralError};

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

/// Why the card did not do what was asked.
#[derive(Debug, thiserror::Error)]
pub enum CudaSpectralError {
    /// The model or the request is refused, or was cancelled.
    #[error(transparent)]
    Spectral(#[from] SpectralError),
    /// The card or its toolkit refused.
    #[error(transparent)]
    Compute(#[from] ComputeError),
    /// The driver failed.
    #[error("CUDA: {0}")]
    Driver(#[from] DriverError),
}

/// Training and generation of the Spectral model on one card.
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
    pub fn new(runtime: &CudaRuntime) -> Result<Self, CudaSpectralError> {
        let module = runtime.compile_kernels(&SOURCES)?.module;
        let load = |name| {
            module
                .load_function(name)
                .map_err(|error| ComputeError::Compilation(error.to_string()))
        };
        Ok(Self {
            stream: runtime.default_stream(),
            mean: load("spectral_mean")?,
            transitions: load("spectral_transitions")?,
            spectra: load("spectral_spectra")?,
            synthesis: load("spectral_synthesis")?,
        })
    }

    /// Learns a batch of frames.
    ///
    /// # Errors
    /// As [`hmmly_ml_audio::spectral::cpu::train`], and if the card fails.
    pub async fn train(&self, model: &mut Model, frames: &Frames) -> Result<(), CudaSpectralError> {
        let sampling = model.prepare(frames)?;
        let (bins, count) = (frames.bins(), frames.count());
        let batch = self.stream.clone_htod(frames.values())?;
        let old = self.stream.clone_htod(model.mean())?;
        let mut mean = self.stream.alloc_zeros::<f32>(bins)?;
        let learned = model.frames_learned();
        let (grid, [frame_count, width, before]) =
            shape::spectral_mean([mean.len(), batch.len(), old.len()], count, bins, learned)
                .map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.mean);
        call.arg(&mut mean);
        call.arg(&batch);
        call.arg(&old);
        call.arg(&frame_count).arg(&width).arg(&before);
        launch(&mut call, grid)?;

        let mut pairs = Vec::new();
        if sampling.pairs > 0 {
            let mut out = self.stream.alloc_zeros::<f32>(sampling.pairs * bins)?;
            let (grid, [frame_count, width, stride, pair_count]) = shape::spectral_transitions(
                [out.len(), batch.len()],
                count,
                bins,
                sampling.stride,
                sampling.pairs,
            )
            .map_err(refused)?;
            let mut call = self.stream.launch_builder(&self.transitions);
            call.arg(&mut out);
            call.arg(&batch);
            call.arg(&frame_count).arg(&width);
            call.arg(&stride).arg(&pair_count);
            launch(&mut call, grid)?;
            pairs = self.stream.clone_dtoh(&out)?;
        }
        let mean = self.stream.clone_dtoh(&mean)?;
        model.learn(count, mean, &pairs)?;
        Ok(())
    }

    /// `seconds` of mono audio at
    /// [`hmmly_ml_audio::spectral::SAMPLE_RATE`]. Setting `cancel` stops it
    /// after the launch under way.
    ///
    /// # Errors
    /// As [`hmmly_ml_audio::spectral::cpu::generate`], and if the card fails.
    pub async fn generate(
        &self,
        model: &Model,
        seconds: f32,
        temperature: f32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, CudaSpectralError> {
        let synthesis = model.synthesis(seconds)?;
        let cancelled = || cancel.load(Ordering::Relaxed);
        if cancelled() {
            return Err(SpectralError::Cancelled.into());
        }
        let bins = model.bins();
        let rows = model.transitions().len() / bins;
        let mean = self.stream.clone_htod(model.mean())?;
        // A buffer may not be empty; with no rows the kernel does not read it.
        let transitions = if rows == 0 {
            self.stream.clone_htod(&[0.0f32])?
        } else {
            self.stream.clone_htod(model.transitions())?
        };
        let mut spectra = self.stream.alloc_zeros::<f32>(synthesis.frames * bins)?;
        let (grid, [width, frames, row_count]) = shape::spectral_spectra(
            [spectra.len(), mean.len(), transitions.len()],
            synthesis.frames,
            bins,
            rows,
        )
        .map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.spectra);
        call.arg(&mut spectra);
        call.arg(&mean);
        call.arg(&transitions);
        call.arg(&width).arg(&frames).arg(&row_count);
        call.arg(&temperature);
        launch(&mut call, grid)?;

        let mut audio = self.stream.alloc_zeros::<f32>(synthesis.samples)?;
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
            .map_err(refused)?;
            let mut call = self.stream.launch_builder(&self.synthesis);
            call.arg(&mut audio);
            call.arg(&spectra);
            call.arg(&width).arg(&frames).arg(&nfft).arg(&hop);
            call.arg(&first).arg(&samples);
            launch(&mut call, grid)?;
            // Wait, so that a cancel is seen between launches.
            self.stream.synchronize()?;
        }
        Ok(self.stream.clone_dtoh(&audio)?)
    }
}
