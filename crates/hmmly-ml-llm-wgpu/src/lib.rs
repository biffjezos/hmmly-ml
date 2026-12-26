//! The language model of `hmmly-ml-llm` on Vulkan, Metal, DX12 and WebGPU:
//! [`WgpuTrainer`] and [`WgpuDecoder`], checked against the CPU reference.
//! The arithmetic and the stored weights are `f32`. Per-layer embeddings are
//! not supported, and nothing stands in for what is not.

mod backward;
mod decode;
mod error;
mod net;
#[cfg(test)]
mod tests;
mod train;

pub use decode::WgpuDecoder;
pub use error::WgpuError;
pub use train::WgpuTrainer;
