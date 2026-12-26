//! Decoder-only transformer language models (a small Llama/Gemma-style
//! architecture) on the reference numerics of `hmmly-ml-ops`.
//!
//! [`config`] describes a model's shape and estimates what it costs;
//! [`model`] holds its weights and runs it on the CPU, forward, backward and
//! token by token; [`train`] trains them there
//! and [`checkpoint`] stores them.
//!
//! Taken over from scriptonait's `llm-core`.

pub mod checkpoint;
pub mod config;
pub mod model;
pub mod train;
