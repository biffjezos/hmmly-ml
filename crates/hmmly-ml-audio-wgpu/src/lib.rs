//! The models on Vulkan, Metal, DX12 and WebGPU, checked against the CPU
//! reference of `hmmly-ml-audio` by [`check::check_all`]. So far the Spectral
//! model ([`SpectralEngine`]), generation with the music Transformer
//! ([`WgpuEngine`]) and `EnCodec` ([`WgpuEncodecEncoder`],
//! [`WgpuEncodecDecoder`]); what is not here is not supported and nothing stands in
//! for it.

pub mod check;
mod codec;
mod gpu;
mod shape;
mod spectral;
#[cfg(test)]
mod test_device;
mod transformer;

pub use codec::{WgpuCodecError, WgpuEncodecDecoder, WgpuEncodecEncoder};
pub use spectral::{SpectralEngine, WgpuSpectralError};
pub use transformer::WgpuEngine;
