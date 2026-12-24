//! CUDA inference and training for the Full-Song frame Transformer, and the
//! `EnCodec` encoder and decoder, checked against the CPU reference of `hmmly-ml-audio` by [`check::check_all`] (also
//! the `gpu_check` example). One set of `f32` kernels serves every class from
//! Pascal on.
//!
//! [`CudaEngine`] implements [`hmmly_ml_audio::generate::Engine`], so
//! sampling, history and cancel are the CPU's own code. [`CudaTrainer`]
//! implements [`hmmly_ml_audio::train::TrainEngine`], so the run over the
//! data, settings, checkpoints and resume are the CPU's too.

pub mod check;
mod codec;
mod codec_kernels;
mod engine;
mod forward;
mod kernels;
mod layout;
mod shape;
mod train;

pub use codec::{CudaCodecError, CudaEncodecDecoder, CudaEncodecEncoder};
pub use engine::CudaEngine;
pub use train::CudaTrainer;
