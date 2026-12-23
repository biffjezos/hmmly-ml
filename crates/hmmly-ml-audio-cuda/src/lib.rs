//! CUDA inference for the Full-Song frame Transformer, checked against the
//! CPU reference of `hmmly-ml-audio` by the `gpu_check` example. One set of
//! `f32` kernels serves every class from Pascal on.
//!
//! [`CudaEngine`] implements [`hmmly_ml_audio::generate::Engine`], so
//! sampling, history and cancel are the CPU's own code.

mod engine;
mod kernels;
mod shape;

pub use engine::CudaEngine;
