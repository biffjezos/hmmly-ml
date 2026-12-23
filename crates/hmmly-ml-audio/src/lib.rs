//! Audio models. So far: the Full-Song frame Transformer's configuration
//! ([`config`]), the loader of its weight file ([`artifact`]), the CPU
//! reference forward pass ([`model`]) and generation ([`generate`]).
//!
//! The architecture is fahrstuhlmusik's `full-song-frame-transformer-v1`.
//! Audio decoding, resampling and conventional codecs are `hmmly-media`'s.

pub mod artifact;
pub mod config;
pub mod generate;
pub mod model;

#[cfg(test)]
mod test_support;
