//! Audio models. So far: the Full-Song frame Transformer's configuration
//! ([`config`]) and the loader of its weight file ([`artifact`]).
//!
//! The architecture is fahrstuhlmusik's `full-song-frame-transformer-v1`.
//! Audio decoding, resampling and conventional codecs are `hmmly-media`'s.

pub mod artifact;
pub mod config;
