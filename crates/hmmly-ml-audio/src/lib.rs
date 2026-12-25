//! Audio models. So far: the music Transformer's configuration
//! ([`config`]), the loader of its weight file ([`artifact`]), the CPU
//! reference forward pass ([`model`]), generation ([`generate`]) and the
//! `EnCodec` encoder and decoder between audio and frames ([`codec`]) and
//! training on the CPU ([`train`]).
//!
//! The architecture is fahrstuhlmusik's `music-transformer-v1`.
//! Audio decoding, resampling and conventional codecs are `hmmly-media`'s.

pub mod artifact;
pub mod check;
pub mod codec;
pub mod config;
pub mod generate;
mod init;
pub mod layout;
pub mod memory;
pub mod model;
pub mod spectral;
mod stream;
pub mod train;

#[cfg(test)]
mod test_support;
