//! The models on Vulkan, Metal, DX12 and WebGPU, checked against the CPU
//! reference of `hmmly-ml-audio` by [`check::check_all`]. So far the Spectral
//! model ([`SpectralEngine`]), generation ([`WgpuEngine`]) and training of
//! `f32` models ([`WgpuTrainer`]) with the music Transformer and `EnCodec`
//! ([`WgpuEncodecEncoder`], [`WgpuEncodecDecoder`]); what is not here is not
//! supported and nothing stands in for it.

pub mod check;
mod codec;
mod gpu;
mod shape;
mod spectral;
#[cfg(test)]
mod test_device;
mod train;
mod transformer;

pub use codec::{WgpuEncodecDecoder, WgpuEncodecEncoder};
pub use spectral::SpectralEngine;
pub use train::WgpuTrainer;
pub use transformer::WgpuEngine;
