//! What the GPU crates compute: one rule, which their constructors apply and
//! an app can ask before it offers the GPU.

use hmmly_ml_ops::wgsl::MAX_HEAD_DIM;
use hmmly_ml_ops::{clip_factor, norm_of_squares};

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

/// A batch's mean loss and the norm of its mean gradient, from what a GPU
/// trainer adds up over its `windows`: the losses and the partial sums of the
/// summed gradient's squares.
#[must_use]
pub fn batch_means(loss_sum: f32, squares: &[f32], windows: usize) -> (f32, f32) {
    let mean = per_window(windows);
    (loss_sum * mean, norm_of_squares(squares) * mean)
}

/// What a GPU trainer multiplies the gradient summed over `windows` by: the
/// mean, clipped so that its norm `norm` is at most `max_norm`.
#[must_use]
pub fn step_factor(norm: f32, max_norm: f32, windows: usize) -> f32 {
    clip_factor(norm, max_norm) * per_window(windows)
}

#[expect(clippy::cast_precision_loss, reason = "windows in a batch")]
fn per_window(windows: usize) -> f32 {
    1.0 / windows as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_is_the_mean_of_its_windows() {
        let (loss, norm) = batch_means(6.0, &[9.0, 27.0], 2);
        assert!((loss - 3.0).abs() < 1e-6 && (norm - 3.0).abs() < 1e-6);
        assert!((step_factor(norm, 1.5, 2) - 0.25).abs() < 1e-6);
        assert!((step_factor(norm, 10.0, 2) - 0.5).abs() < 1e-6);
    }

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
