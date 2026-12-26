//! The language model of `hmmly-ml-llm` on Vulkan, Metal, DX12 and WebGPU:
//! [`WgpuTrainer`], and [`WgpuModel`] with its [`WgpuDecoder`], checked against the CPU reference.
//! The arithmetic and the stored weights are `f32`. Models with per-layer
//! embeddings are written with and not trained, and nothing stands in for what
//! is not supported.

mod backward;
mod decode;
mod error;
mod net;
mod profile;
#[cfg(test)]
mod tests;
mod train;

pub use decode::{WgpuDecoder, WgpuModel};
pub use error::WgpuError;
pub use profile::{KernelTiming, PhaseTimings, StepProfile};
pub use train::WgpuTrainer;
