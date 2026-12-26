//! Reference numerics for transformer models, language and audio: every
//! operation has a forward function and the exact analytic backward, each
//! gradient-checked against finite differences in its own tests.
//!
//! This is the CPU reference path. GPU kernels (WGSL, CUDA) are checked
//! against it, never the other way round. Its one direct registry dependency is
//! `half`, for the 16-bit formats ([`number`]). `hmmly-compute` names those
//! formats, and `hmmly-compute-cpu` owns the matrix product and [`OpError`],
//! the one error type for shape and allocation failures.
//!
//! Conventions: sequences are row-major `[rows, dim]`; no batch dimension.

mod activation;
mod attention;
mod linear;
mod loss;
mod num;
pub mod number;
mod optim;
mod rope;
mod sample;
mod softmax;
pub mod wgsl;

pub use activation::{
    Activation, ActivationError, ActivationGrad, rmsnorm_bwd, rmsnorm_fwd, sigmoid,
};
pub use attention::{
    AttentionGrad, AttentionShape, HeadLayout, attention_bwd, attention_fwd, attention_step,
    band_width,
};
pub use hmmly_compute_cpu::OpError;
pub use hmmly_pseudorandom::PseudoRandom;
pub use linear::{linear_bwd, linear_fwd};
pub use loss::{LossError, argmax, cross_entropy, distill_loss};
pub use optim::{
    ADAM_BETA1, ADAM_BETA2, ADAM_EPS, ADAM_WEIGHT_DECAY, AdamW, AdamWPart, AdamWSettings,
    bias_corrections, bias_corrections_for, clip_factor, clip_grad_norm, grad_norm, grad_norm_of,
    norm_of_squares, stored_second,
};
pub use rope::{ROPE_MAX_POSITIONS, RopeError, rope_apply, rope_apply_at};
pub use sample::{SampleError, SampleFilter, sample};

/// Helpers shared by the gradient checks of every module.
#[cfg(test)]
mod test_support {
    use crate::PseudoRandom;

    /// Central-difference numerical gradient of `f` with respect to each
    /// element of `x`.
    pub(crate) fn numerical_grad<F: Fn(&[f32]) -> f32>(x: &[f32], f: F, eps: f32) -> Vec<f32> {
        let mut grad = Vec::with_capacity(x.len());
        let mut probe = x.to_vec();
        for i in 0..x.len() {
            let original = probe[i];
            probe[i] = original + eps;
            let plus = f(&probe);
            probe[i] = original - eps;
            let minus = f(&probe);
            probe[i] = original;
            grad.push((plus - minus) / (2.0 * eps));
        }
        grad
    }

    /// Asserts `a` and `b` agree element-wise within a relative `tol`
    /// (absolute below 1).
    pub(crate) fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let diff = (x - y).abs();
            let scale = x.abs().max(y.abs()).max(1.0);
            assert!(
                diff / scale < tol,
                "{label}[{i}]: analytic={x} numeric={y} diff={diff}"
            );
        }
    }

    /// Reproducible pseudo-random values, roughly normal with sd 0.5.
    pub(crate) fn seeded_vec(seed: u64, len: usize) -> Vec<f32> {
        let mut rng = PseudoRandom::seed_from_u64(seed);
        (0..len).map(|_| rng.next_gaussian() * 0.5).collect()
    }
}
