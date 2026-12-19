//! `RMSNorm` and the feed-forward activations.
//!
//! The feed-forward block of a transformer maps `x` through one or two
//! up-projections, an activation, and a down-projection. [`Activation`]
//! selects the activation:
//!
//! | id | formula | up-projections | reference |
//! |---|---|---|---|
//! | `swiglu` | `silu(gate) * up` | 2 (gate, up) | Shazeer 2020, arXiv:2002.05202 |
//! | `geglu` | `gelu(gate) * up` | 2 (gate, up) | Shazeer 2020, arXiv:2002.05202 |
//! | `squared_relu` | `relu(x)^2` | 1 | So et al. 2021 (Primer), arXiv:2109.08668 |
//!
//! `gelu` is the tanh approximation, the form most GPU implementations use.
//! [`Activation::SwiGlu`] is the default for new models; a stored model
//! records its activation by id and no reader assumes one when it is absent.

use std::fmt;

use crate::num::usize_to_f32;

/// Why a norm over `[rows, dim]` values was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpError {
    /// A slice length does not match the given shape, or `dim` is zero.
    ShapeMismatch,
    /// A shape product overflows `usize`.
    Overflow,
    /// An output buffer could not be allocated.
    Allocation,
}

impl fmt::Display for OpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch => write!(f, "a slice does not match its shape"),
            Self::Overflow => write!(f, "a shape product overflows"),
            Self::Allocation => write!(f, "an output buffer could not be allocated"),
        }
    }
}

impl std::error::Error for OpError {}

/// A zeroed-capacity vector of `len` elements, or [`OpError::Allocation`].
fn reserve(len: usize) -> Result<Vec<f32>, OpError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| OpError::Allocation)?;
    Ok(v)
}

/// `RMSNorm` forward. `x` is `[rows, dim]`, `gain` is `[dim]`. Returns
/// `(y, inv_rms)`; `inv_rms` (one scalar per row) must be kept for the
/// backward pass.
///
/// Every length is checked before anything is allocated: a slice that does
/// not match its shape, a zero `dim` or a shape product that overflows is an
/// error, never a short or padded result.
pub fn rmsnorm_fwd(
    x: &[f32],
    gain: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>), OpError> {
    let len = rows.checked_mul(dim).ok_or(OpError::Overflow)?;
    if dim == 0 || x.len() != len || gain.len() != dim {
        return Err(OpError::ShapeMismatch);
    }
    let mut y = reserve(len)?;
    let mut inv_rms = reserve(rows)?;
    for row in x.chunks_exact(dim) {
        let mean_square = row.iter().map(|v| v * v).sum::<f32>() / usize_to_f32(dim);
        let n = 1.0 / (mean_square + eps).sqrt();
        inv_rms.push(n);
        y.extend(row.iter().zip(gain).map(|(v, g)| v * n * g));
    }
    Ok((y, inv_rms))
}

/// `RMSNorm` backward. Returns `(dx, dgain)`; `dgain` is summed over rows
/// since the gain vector is shared by every row (token position). `dy` and
/// `x` are `[rows, dim]`, `gain` is `[dim]`, `inv_rms` is `[rows]`; any other
/// length is an error (see [`rmsnorm_fwd`]).
pub fn rmsnorm_bwd(
    dy: &[f32],
    x: &[f32],
    gain: &[f32],
    inv_rms: &[f32],
    rows: usize,
    dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), OpError> {
    let len = rows.checked_mul(dim).ok_or(OpError::Overflow)?;
    if dim == 0 || dy.len() != len || x.len() != len || gain.len() != dim || inv_rms.len() != rows {
        return Err(OpError::ShapeMismatch);
    }
    let mut dx = reserve(len)?;
    let mut dgain = reserve(dim)?;
    dgain.resize(dim, 0.0);
    let rows_iter = x.chunks_exact(dim).zip(dy.chunks_exact(dim)).zip(inv_rms);
    for ((x_row, dy_row), &n) in rows_iter {
        let mut s = 0.0_f32;
        for (((acc, &xv), &dv), &g) in dgain.iter_mut().zip(x_row).zip(dy_row).zip(gain) {
            *acc += dv * xv * n;
            s += dv * g * xv;
        }
        let n3_over_d = n * n * n / usize_to_f32(dim);
        dx.extend(
            x_row
                .iter()
                .zip(dy_row)
                .zip(gain)
                .map(|((&xv, &dv), &g)| n * g * dv - n3_over_d * xv * s),
        );
    }
    Ok((dx, dgain))
}

/// The logistic function.
#[must_use]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x * sigmoid(x)`.
#[must_use]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `d silu(x) / dx`.
#[must_use]
fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s + x * s * (1.0 - s)
}

/// `sqrt(2 / pi)`, the scale inside the tanh approximation of GELU.
const GELU_SCALE: f32 = 0.797_884_6;
/// The cubic coefficient of the tanh approximation of GELU.
const GELU_CUBIC: f32 = 0.044_715;

/// GELU, tanh approximation:
/// `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
#[must_use]
fn gelu(x: f32) -> f32 {
    let inner = GELU_SCALE * (x + GELU_CUBIC * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// `d gelu(x) / dx` for the tanh approximation.
#[must_use]
fn gelu_grad(x: f32) -> f32 {
    let inner = GELU_SCALE * (x + GELU_CUBIC * x * x * x);
    let t = inner.tanh();
    let d_inner = GELU_SCALE * (1.0 + 3.0 * GELU_CUBIC * x * x);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * d_inner
}

/// `relu(x)^2`.
#[must_use]
fn squared_relu(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

/// `SwiGLU(gate, up) = silu(gate) * up`, element-wise.
#[must_use]
fn swiglu_fwd(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect()
}

/// Backward of [`swiglu_fwd`]. Returns `(dgate, dup)`.
#[must_use]
fn swiglu_bwd(d_act: &[f32], gate: &[f32], up: &[f32]) -> (Vec<f32>, Vec<f32>) {
    gated_bwd(d_act, gate, up, silu, silu_grad)
}

/// `GeGLU(gate, up) = gelu(gate) * up`, element-wise.
#[must_use]
fn geglu_fwd(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter().zip(up).map(|(&g, &u)| gelu(g) * u).collect()
}

/// Backward of [`geglu_fwd`]. Returns `(dgate, dup)`.
#[must_use]
fn geglu_bwd(d_act: &[f32], gate: &[f32], up: &[f32]) -> (Vec<f32>, Vec<f32>) {
    gated_bwd(d_act, gate, up, gelu, gelu_grad)
}

/// Squared `ReLU`, element-wise: `relu(x)^2`. There is no gate matrix.
#[must_use]
fn squared_relu_fwd(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| squared_relu(v)).collect()
}

/// Backward of [`squared_relu_fwd`]: `d_act * 2 relu(x)`.
#[must_use]
fn squared_relu_bwd(d_act: &[f32], x: &[f32]) -> Vec<f32> {
    d_act
        .iter()
        .zip(x)
        .map(|(&d, &v)| d * 2.0 * v.max(0.0))
        .collect()
}

fn gated_bwd(
    d_act: &[f32],
    gate: &[f32],
    up: &[f32],
    f: fn(f32) -> f32,
    f_grad: fn(f32) -> f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut dgate = Vec::with_capacity(gate.len());
    let mut dup = Vec::with_capacity(up.len());
    for ((&d, &g), &u) in d_act.iter().zip(gate).zip(up) {
        dgate.push(d * u * f_grad(g));
        dup.push(d * f(g));
    }
    (dgate, dup)
}

/// The feed-forward activation of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Activation {
    /// `silu(gate) * up`. The default for NEW models only: a stored model
    /// always records its activation by id.
    #[default]
    SwiGlu,
    /// `gelu(gate) * up`.
    GeGlu,
    /// `relu(x)^2`, with no gate matrix (fewer parameters).
    SquaredRelu,
}

/// Why an activation call was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationError {
    /// The input slices differ in length.
    LengthMismatch,
    /// A gated activation got no `up` values, or an ungated one got some.
    WrongInputs,
}

impl fmt::Display for ActivationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch => write!(f, "activation inputs differ in length"),
            Self::WrongInputs => write!(
                f,
                "a gated activation needs `up` values and an ungated one takes none"
            ),
        }
    }
}

impl std::error::Error for ActivationError {}

/// The gradients [`Activation::backward`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct ActivationGrad {
    /// Gradient with respect to the gate (or, for squared `ReLU`, the only
    /// projection).
    pub d_gate: Vec<f32>,
    /// Gradient with respect to `up`; empty for an ungated activation.
    pub d_up: Vec<f32>,
}

impl Activation {
    /// Every activation, in a fixed order.
    pub const ALL: [Self; 3] = [Self::SwiGlu, Self::GeGlu, Self::SquaredRelu];

    /// The stable id stored in configs and checkpoints: lower-case letters,
    /// digits and `_`.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::SwiGlu => "swiglu",
            Self::GeGlu => "geglu",
            Self::SquaredRelu => "squared_relu",
        }
    }

    /// The activation with this id, or `None` for an unknown id.
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.id() == id)
    }

    /// Whether the activation multiplies a gate by an `up` projection.
    #[must_use]
    pub const fn is_gated(self) -> bool {
        !matches!(self, Self::SquaredRelu)
    }

    /// Weight matrices in the feed-forward block: 3 (gate, up, down) when
    /// gated, 2 (up, down) when not.
    #[must_use]
    pub const fn ffn_matrices(self) -> usize {
        if self.is_gated() { 3 } else { 2 }
    }

    /// The feed-forward width for a model of width `hidden`: 8/3 of `hidden`
    /// for the gated activations (three matrices) and 4 times `hidden` for
    /// squared `ReLU` (two matrices), so the parameter count is about equal;
    /// both rounded up to a multiple of 32, a friendly size for GPU tiling.
    /// `None` if `hidden` is zero or the result overflows.
    #[must_use]
    pub fn ffn_dim(self, hidden: usize) -> Option<usize> {
        if hidden == 0 {
            return None;
        }
        let raw = if self.is_gated() {
            hidden.checked_mul(8)? / 3
        } else {
            hidden.checked_mul(4)?
        };
        raw.checked_next_multiple_of(32)
    }

    /// The activated values. `gate` is the gate projection (the only one
    /// for squared `ReLU`). `up` must have the length of `gate` for a gated
    /// activation and be empty for squared `ReLU`.
    pub fn forward(self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, ActivationError> {
        self.check(gate, up)?;
        Ok(match self {
            Self::SwiGlu => swiglu_fwd(gate, up),
            Self::GeGlu => geglu_fwd(gate, up),
            Self::SquaredRelu => squared_relu_fwd(gate),
        })
    }

    /// The gradients for upstream gradient `d_act` (same length as `gate`).
    pub fn backward(
        self,
        d_act: &[f32],
        gate: &[f32],
        up: &[f32],
    ) -> Result<ActivationGrad, ActivationError> {
        self.check(gate, up)?;
        if d_act.len() != gate.len() {
            return Err(ActivationError::LengthMismatch);
        }
        Ok(match self {
            Self::SwiGlu => {
                let (d_gate, d_up) = swiglu_bwd(d_act, gate, up);
                ActivationGrad { d_gate, d_up }
            }
            Self::GeGlu => {
                let (d_gate, d_up) = geglu_bwd(d_act, gate, up);
                ActivationGrad { d_gate, d_up }
            }
            Self::SquaredRelu => ActivationGrad {
                d_gate: squared_relu_bwd(d_act, gate),
                d_up: Vec::new(),
            },
        })
    }

    fn check(self, gate: &[f32], up: &[f32]) -> Result<(), ActivationError> {
        if self.is_gated() {
            if up.is_empty() && !gate.is_empty() {
                return Err(ActivationError::WrongInputs);
            }
            if up.len() != gate.len() {
                return Err(ActivationError::LengthMismatch);
            }
        } else if !up.is_empty() {
            return Err(ActivationError::WrongInputs);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{assert_close, numerical_grad, seeded_vec};

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn rmsnorm_gradient_check() {
        let rows = 3;
        let dim = 5;
        let x = seeded_vec(1, rows * dim);
        let gain: Vec<f32> = seeded_vec(2, dim).iter().map(|v| v + 1.0).collect();
        let upstream = seeded_vec(3, rows * dim);
        let eps = 1e-4;

        let (_, inv_rms) = rmsnorm_fwd(&x, &gain, rows, dim, eps).unwrap();
        let (dx, dgain) = rmsnorm_bwd(&upstream, &x, &gain, &inv_rms, rows, dim).unwrap();
        let loss_of = |xx: &[f32], gg: &[f32]| {
            let (y, _) = rmsnorm_fwd(xx, gg, rows, dim, eps).unwrap();
            dot(&y, &upstream)
        };
        assert_close(
            &dx,
            &numerical_grad(&x, |xx| loss_of(xx, &gain), 1e-3),
            5e-2,
            "rmsnorm dx",
        );
        assert_close(
            &dgain,
            &numerical_grad(&gain, |gg| loss_of(&x, gg), 1e-3),
            5e-2,
            "rmsnorm dgain",
        );
    }

    #[test]
    fn rmsnorm_refuses_bad_shapes_instead_of_cutting_or_padding() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let gain = [1.0, 1.0];
        let (_, inv) = rmsnorm_fwd(&x, &gain, 2, 2, 1e-5).unwrap();
        // Wrong x length, wrong gain length, zero dim.
        assert_eq!(
            rmsnorm_fwd(&x[..3], &gain, 2, 2, 1e-5),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            rmsnorm_fwd(&x, &gain[..1], 2, 2, 1e-5),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            rmsnorm_fwd(&[], &[], 2, 0, 1e-5),
            Err(OpError::ShapeMismatch)
        );
        // Backward: every operand is checked.
        let dy = [1.0; 4];
        assert!(rmsnorm_bwd(&dy, &x, &gain, &inv, 2, 2).is_ok());
        assert_eq!(
            rmsnorm_bwd(&dy[..3], &x, &gain, &inv, 2, 2),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            rmsnorm_bwd(&dy, &x[..3], &gain, &inv, 2, 2),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            rmsnorm_bwd(&dy, &x, &gain[..1], &inv, 2, 2),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            rmsnorm_bwd(&dy, &x, &gain, &inv[..1], 2, 2),
            Err(OpError::ShapeMismatch)
        );
        // No rows is a valid, empty result.
        assert_eq!(
            rmsnorm_fwd(&[], &gain, 0, 2, 1e-5),
            Ok((Vec::new(), Vec::new()))
        );
    }

    #[test]
    fn rmsnorm_huge_shapes_fail_instead_of_aborting() {
        assert_eq!(
            rmsnorm_fwd(&[], &[], usize::MAX, 2, 1e-5),
            Err(OpError::Overflow)
        );
        assert_eq!(
            rmsnorm_fwd(&[], &[1.0], usize::MAX, 1, 1e-5),
            Err(OpError::ShapeMismatch),
            "a huge row count with no data is refused before any allocation"
        );
        assert_eq!(
            rmsnorm_bwd(&[], &[], &[1.0], &[], usize::MAX, 1),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            rmsnorm_bwd(&[], &[], &[], &[], usize::MAX, 2),
            Err(OpError::Overflow)
        );
    }

    #[test]
    fn each_gated_activation_passes_a_gradient_check() {
        let n = 6;
        let gate = seeded_vec(30, n);
        let up = seeded_vec(31, n);
        let upstream = seeded_vec(32, n);
        for activation in [Activation::SwiGlu, Activation::GeGlu] {
            let grad = activation.backward(&upstream, &gate, &up).unwrap();
            let loss_of = |g: &[f32], u: &[f32]| dot(&activation.forward(g, u).unwrap(), &upstream);
            assert_close(
                &grad.d_gate,
                &numerical_grad(&gate, |g| loss_of(g, &up), 1e-3),
                1e-3,
                &format!("{} dgate", activation.id()),
            );
            assert_close(
                &grad.d_up,
                &numerical_grad(&up, |u| loss_of(&gate, u), 1e-3),
                1e-3,
                &format!("{} dup", activation.id()),
            );
        }
    }

    #[test]
    fn squared_relu_passes_a_gradient_check_away_from_the_kink() {
        // Values stay well clear of 0, where relu has its kink.
        let x = [-1.5, -0.4, 0.3, 0.9, 2.0, -2.2];
        let upstream = seeded_vec(40, x.len());
        let grad = Activation::SquaredRelu
            .backward(&upstream, &x, &[])
            .unwrap();
        let loss_of = |v: &[f32]| dot(&squared_relu_fwd(v), &upstream);
        assert_close(
            &grad.d_gate,
            &numerical_grad(&x, loss_of, 1e-3),
            1e-3,
            "squared_relu dx",
        );
        assert!(grad.d_up.is_empty());
    }

    #[test]
    fn gelu_and_squared_relu_match_known_values() {
        assert!(gelu(0.0).abs() < 1e-7);
        assert!((gelu(1.0) - 0.841_192).abs() < 1e-4);
        assert!((gelu(-1.0) + 0.158_808).abs() < 1e-4);
        assert!((gelu_grad(0.0) - 0.5).abs() < 1e-6);
        assert!(squared_relu(-3.0).abs() < f32::EPSILON);
        assert!((squared_relu(2.0) - 4.0).abs() < f32::EPSILON);
        assert!(squared_relu_bwd(&[1.0], &[0.0])[0].abs() < f32::EPSILON);
    }

    #[test]
    fn swiglu_matches_the_formula() {
        let out = swiglu_fwd(&[2.0], &[3.0]);
        assert!((out[0] - silu(2.0) * 3.0).abs() < 1e-6);
        assert!((silu(0.0)).abs() < f32::EPSILON);
    }

    #[test]
    fn ids_round_trip_and_the_default_is_swiglu() {
        assert_eq!(Activation::default(), Activation::SwiGlu);
        for activation in Activation::ALL {
            assert_eq!(Activation::from_id(activation.id()), Some(activation));
        }
        assert_eq!(Activation::from_id("relu"), None);
        assert_eq!(Activation::from_id(""), None);
        assert_eq!(Activation::from_id("SwiGLU"), None);
        assert_eq!(Activation::from_id("swiglu "), None);
        assert_eq!(Activation::from_id("swiglu\0"), None);
        assert_eq!(Activation::SwiGlu.ffn_matrices(), 3);
        assert_eq!(Activation::GeGlu.ffn_matrices(), 3);
        assert_eq!(Activation::SquaredRelu.ffn_matrices(), 2);
    }

    #[test]
    fn the_feed_forward_width_follows_the_activation() {
        // 8/3 of 128 is 341, rounded up to a multiple of 32.
        assert_eq!(Activation::SwiGlu.ffn_dim(128), Some(352));
        assert_eq!(Activation::GeGlu.ffn_dim(128), Some(352));
        // 4 times 128, already a multiple of 32.
        assert_eq!(Activation::SquaredRelu.ffn_dim(128), Some(512));
        assert_eq!(Activation::SquaredRelu.ffn_dim(130), Some(544));
        for activation in Activation::ALL {
            assert_eq!(activation.ffn_dim(0), None);
            assert_eq!(activation.ffn_dim(usize::MAX), None);
        }
        // Two matrices of 4h cost about the same as three of 8h/3.
        let gated = Activation::SwiGlu.ffn_dim(1024).unwrap() * Activation::SwiGlu.ffn_matrices();
        let plain =
            Activation::SquaredRelu.ffn_dim(1024).unwrap() * Activation::SquaredRelu.ffn_matrices();
        assert!(gated.abs_diff(plain) * 20 < plain, "{gated} vs {plain}");
    }

    #[test]
    fn the_enum_matches_the_free_functions() {
        // Compared with a tolerance, not exactly: under Miri every call of a
        // transcendental function may round differently.
        let gate = seeded_vec(50, 5);
        let up = seeded_vec(51, 5);
        assert_close(
            &Activation::SwiGlu.forward(&gate, &up).unwrap(),
            &swiglu_fwd(&gate, &up),
            1e-4,
            "swiglu",
        );
        assert_close(
            &Activation::GeGlu.forward(&gate, &up).unwrap(),
            &geglu_fwd(&gate, &up),
            1e-4,
            "geglu",
        );
        assert_close(
            &Activation::SquaredRelu.forward(&gate, &[]).unwrap(),
            &squared_relu_fwd(&gate),
            1e-6,
            "squared_relu",
        );
    }

    #[test]
    fn wrong_inputs_are_refused() {
        let gate = [1.0, 2.0];
        assert_eq!(
            Activation::SwiGlu.forward(&gate, &[]),
            Err(ActivationError::WrongInputs)
        );
        assert_eq!(
            Activation::GeGlu.forward(&gate, &[1.0]),
            Err(ActivationError::LengthMismatch)
        );
        assert_eq!(
            Activation::SquaredRelu.forward(&gate, &gate),
            Err(ActivationError::WrongInputs)
        );
        assert_eq!(
            Activation::SwiGlu.backward(&[1.0], &gate, &gate),
            Err(ActivationError::LengthMismatch)
        );
        assert_eq!(Activation::SwiGlu.forward(&[], &[]), Ok(Vec::new()));
        assert!(ActivationError::WrongInputs.to_string().contains("gated"));
    }
}
