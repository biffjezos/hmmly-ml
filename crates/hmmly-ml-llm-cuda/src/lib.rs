//! The language model of `hmmly-ml-llm` on NVIDIA cards: training in `f32`,
//! with the crate's own matrix product or cuBLAS, and the benchmark that
//! picks the product's tile. The Transformer's shared kernels are those of
//! `hmmly-ml-cuda`; this crate adds the language model's.

pub mod bench;
mod error;
mod kernels;
mod shape;
mod train;

pub use error::CudaError;
pub use hmmly_ml_cuda::{Matmul, variants_for};
pub use shape::MAX_HEAD_DIM;
pub use train::{CudaTrainer, Options};
