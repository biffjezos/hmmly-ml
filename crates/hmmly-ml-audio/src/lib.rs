//! Audio models. So far: the Full-Song frame Transformer's configuration
//! ([`config`]), the loader of its weight file ([`artifact`]) and the CPU
//! reference forward pass ([`model`]).
//!
//! The architecture is fahrstuhlmusik's `full-song-frame-transformer-v1`.
//! Audio decoding, resampling and conventional codecs are `hmmly-media`'s.

pub mod artifact;
pub mod config;
pub mod model;

#[cfg(test)]
mod test_support;
