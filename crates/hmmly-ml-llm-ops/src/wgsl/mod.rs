//! WGSL kernels of the operations language and audio models share. The
//! functions of this crate are their reference. Each has one entry point,
//! `main`, and binds its parameters at 0 and its buffers from 1 on. A caller
//! checks every index before a dispatch, and may split one into several with
//! the `first` parameter.

/// `y[rows, cols] = x[rows, inner] * w[cols, inner]^T`, a 64 x 64 tile to a
/// workgroup of `(8, 8)`. Parameters: first row, rows, inner, cols; then `x`,
/// `w`, `y`.
pub const MATMUL: &str = include_str!("matmul.wgsl");
/// Root mean square normalisation, one row to a thread, workgroup 64.
/// Parameters: first row, rows, dim, epsilon (`f32` in the eighth word);
/// then `x`, `gain`, `y`.
pub const RMS_NORM: &str = include_str!("rms_norm.wgsl");
/// Rotates neighbouring pairs of each head in place, one (row, head) to a
/// thread, workgroup `(8, 8)`. Parameters: first row, rows, heads, head
/// width, position of row 0, 1 to turn backwards; then `x` and the cosine and
/// sine of each position and pair, `[positions, head_dim / 2, 2]`, as the
/// caller computed them with [`crate::rope_apply_at`].
pub const ROPE: &str = include_str!("rope.wgsl");
/// Causal attention of the rows after `past` cached positions, one (head,
/// row) to a thread, workgroup `(8, 4)`. Parameters: first row, rows, past,
/// heads, key heads, head width (at most 256); then queries, key cache, value
/// cache, output.
pub const ATTENTION: &str = include_str!("attention.wgsl");
/// `out = silu(gate) * up`, workgroup 64. Parameters: first, count; then
/// `gate`, `up`, `out`.
pub const SWIGLU: &str = include_str!("swiglu.wgsl");
/// `x += y`, workgroup 64. Parameters: first, count; then `x`, `y`.
pub const ADD: &str = include_str!("add.wgsl");
