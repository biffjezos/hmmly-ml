//! Decoder-only transformer language models (a small Llama/Gemma-style
//! architecture) on the reference numerics of `hmmly-ml-ops`.
//!
//! [`config`] describes a model's shape and estimates what it costs;
//! [`model`] holds its weights and runs it on the CPU, forward, backward and
//! token by token; [`train`] trains them there
//! [`checkpoint`] stores them,
//! [`generate`] writes text and [`eval`] measures it.
//!
//! Taken over from scriptonait's `llm-core`.

pub mod bench;
pub mod checkpoint;
pub mod config;
pub mod eval;
pub mod generate;
pub mod gpu;
pub mod model;
pub mod train;
