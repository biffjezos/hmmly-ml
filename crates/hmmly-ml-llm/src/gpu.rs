//! What the GPU crates compute: one rule, which their constructors apply and
//! an app can ask before it offers the GPU.

use hmmly_ml_ops::wgsl::MAX_HEAD_DIM;

use crate::config::ModelConfig;

/// Why a GPU cannot write with a model of this shape.
///
/// # Errors
/// A shape that breaks [`ModelConfig::validate`], or heads wider than the
/// attention kernels hold.
pub fn check_decoding(config: &ModelConfig) -> Result<(), &'static str> {
    if config.validate().is_err() {
        return Err("an invalid model shape");
    }
    if config.head_dim() > MAX_HEAD_DIM {
        return Err("attention heads this wide");
    }
    Ok(())
}

/// Why a GPU cannot train a model of this shape, or teach from one.
///
/// # Errors
/// As [`check_decoding`], and per-layer embeddings.
pub fn check_training(config: &ModelConfig) -> Result<(), &'static str> {
    check_decoding(config)?;
    if config.use_ple {
        return Err("training per-layer embeddings");
    }
    Ok(())
}

/// Whether a GPU can write with a model of this shape.
#[must_use]
pub fn supports(config: &ModelConfig) -> bool {
    check_decoding(config).is_ok()
}

/// Whether a GPU can train a model of this shape.
#[must_use]
pub fn supports_training(config: &ModelConfig) -> bool {
    check_training(config).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_layer_embeddings_write_but_do_not_train() {
        let config = ModelConfig {
            use_ple: true,
            ..ModelConfig::default()
        };
        assert!(supports(&config));
        assert!(!supports_training(&config));
        assert!(supports_training(&ModelConfig::default()));
    }

    #[test]
    fn wide_heads_and_broken_shapes_are_refused() {
        let wide = ModelConfig {
            hidden_dim: MAX_HEAD_DIM + 2,
            num_heads: 1,
            num_kv_heads: 1,
            ..ModelConfig::default()
        };
        assert!(!supports(&wide));
        let broken = ModelConfig {
            num_heads: 0,
            ..ModelConfig::default()
        };
        assert!(!supports(&broken));
    }
}
