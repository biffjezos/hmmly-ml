//! CUDA inference and training for the music Transformer, and the
//! `EnCodec` encoder and decoder, checked against the CPU reference of `hmmly-ml-audio` by [`check::check_all`] (also
//! the `gpu_check` example). One set of kernels serves every class from
//! Pascal on. The matrix products of the music
//! Transformer and `EnCodec` can run through cuBLAS instead, in fp32 on every card and in
//! TF32, fp16 or bf16 on newer ones ([`Matmul`]).
//!
//! [`CudaEngine`] implements [`hmmly_ml_audio::generate::Engine`], so
//! sampling, history and cancel are the CPU's own code. [`CudaTrainer`]
//! implements [`hmmly_ml_audio::train::TrainEngine`], so the run over the
//! data, settings, checkpoints and resume are the CPU's too.

// The interfaces are asynchronous for the browser's sake; CUDA itself waits.
#![expect(
    clippy::unused_async,
    reason = "these methods share their signatures with backends that do await"
)]

mod attention;
pub mod check;
mod codec;
mod codec_kernels;
mod engine;
mod forward;
mod kernels;
mod layout;
mod precision;
mod shape;
mod spectral;
mod train;

pub use codec::{CudaCodecError, CudaEncodecDecoder, CudaEncodecEncoder};
pub use engine::CudaEngine;
pub use precision::Matmul;
pub use spectral::{CudaSpectralError, SpectralEngine};
pub use train::CudaTrainer;
