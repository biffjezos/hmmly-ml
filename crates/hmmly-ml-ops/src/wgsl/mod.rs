//! WGSL kernels of the operations language and audio models share. The
//! functions of this crate are their reference. Each has one entry point,
//! `main`, and binds its parameters at 0 and its buffers from 1 on. A caller
//! checks every index before a dispatch, and may split one into several with
//! the `first` parameter.
//!
//! [`MATMUL`]'s `w`, the gains of [`RMS_NORM`] and [`RMS_NORM_BWD`], what
//! [`LOAD`] and [`GATHER`] read and what [`ADAMW`] updates are `array<u32>` in the format the
//! source is completed for by [`with_format`]. The arithmetic is `f32`.

use crate::number::DType;

/// `kernel` reading and rounding its stored values as `dtype`.
#[must_use]
pub fn with_format(kernel: &str, dtype: DType) -> String {
    let format = match dtype {
        DType::F32 => include_str!("stored_f32.wgsl"),
        DType::F16 => concat!(
            include_str!("stored_f16.wgsl"),
            include_str!("rounding.wgsl")
        ),
        DType::Bf16 => concat!(
            include_str!("stored_bf16.wgsl"),
            include_str!("rounding.wgsl")
        ),
    };
    format!("{format}{kernel}")
}

macro_rules! max_head_dim {
    () => {
        256
    };
}

/// The widest head the attention kernels hold.
/// The CUDA kernels of `hmmly-ml-llm-cuda` must hold it too, which that crate
/// asserts when it compiles.
pub const MAX_HEAD_DIM: usize = max_head_dim!();

/// The source of an attention kernel with [`MAX_HEAD_DIM`] declared.
macro_rules! attention {
    ($($file:literal),+) => {
        concat!(
            "const MAX_HEAD_DIM: u32 = ",
            max_head_dim!(),
            "u;\n",
            $(include_str!($file)),+
        )
    };
}

/// The source of a kernel whose `$lanes` invocations work on one item.
macro_rules! lanes {
    ($lanes:literal) => {
        concat!(
            "const LANES: u32 = ",
            $lanes,
            "u;\n",
            include_str!("lanes.wgsl")
        )
    };
}

macro_rules! matmul_tile {
    () => {
        64
    };
}

/// The rows and columns of the tile one workgroup of [`MATMUL`] computes: a
/// matrix whose sides are not multiples of it leaves invocations idle.
pub const MATMUL_TILE: usize = matmul_tile!();

/// `y[rows, cols] = x[rows, inner] * w[cols, inner]^T`, a 64 x 64 tile to a
/// workgroup of `(8, 8)`. Parameters: first row, rows, inner, cols, then the
/// strides of `x` (row, inner) and of `w` (column, inner); then `x`, `w`, `y`.
pub const MATMUL: &str = concat!(
    "const TILE: u32 = ",
    matmul_tile!(),
    "u;\n",
    include_str!("matmul.wgsl")
);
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
/// Causal attention of the rows after `past` cached positions within a
/// sliding window, one (head, row) to a workgroup of 64: dispatch
/// `(heads, rows)`. Parameters: first row, rows, past, heads, key heads, head
/// width (at most [`MAX_HEAD_DIM`]), window (at least every position for
/// none); then queries, key cache, value cache, output.
pub const ATTENTION: &str = concat!(lanes!("64"), attention!("unkept.wgsl", "attention.wgsl"));
/// [`ATTENTION`] that also keeps its weights for
/// [`ATTENTION_DQ_CACHED`] and [`ATTENTION_DKV_CACHED`], which trade a table
/// for scores computed again. An eighth parameter: the entries of one row of
/// the table, the window or the rows, whichever is less. The table,
/// `[rows, heads, that]`, is the last buffer. Dispatch `(heads, rows)`.
pub const ATTENTION_CACHED: &str = concat!(lanes!("64"), attention!("kept.wgsl", "attention.wgsl"));
/// The gradient at the queries from the kept table, one (head, row) to a
/// workgroup of 64: dispatch `(heads, rows)`. Parameters: first row, rows,
/// heads, key heads, head width, window, entries of a row of the table; then
/// keys, values, table, the gradient at the output, `d_scores` (shaped as the
/// table), `dq`.
pub const ATTENTION_DQ_CACHED: &str = concat!(lanes!("64"), attention!("attention_dq_cached.wgsl"));
/// The gradients at the keys and values from the kept table, one (key head,
/// key row) to a workgroup of 64: dispatch `(kv_heads, rows)`, after
/// [`ATTENTION_DQ_CACHED`] has run for every row. Parameters: first key row,
/// count, rows, heads, key heads, head width, window, entries of a row of the
/// table; then queries, table, the gradient at the output, `d_scores`, `dk`,
/// `dv`.
pub const ATTENTION_DKV_CACHED: &str = include_str!("attention_dkv_cached.wgsl");
/// `out = silu(gate) * up`, workgroup 64. Parameters: first, count; then
/// `gate`, `up`, `out`.
pub const SWIGLU: &str = concat!(include_str!("swish.wgsl"), include_str!("gated.wgsl"));
/// `out = gelu(gate) * up`, bound as [`SWIGLU`].
pub const GEGLU: &str = concat!(include_str!("gelu.wgsl"), include_str!("gated.wgsl"));
/// `out = relu(gate)^2`, workgroup 64. Parameters: first, count; then `gate`,
/// `out`.
pub const SQUARED_RELU: &str = include_str!("squared_relu.wgsl");
/// `x += y`, workgroup 64. Parameters: first, count; then `x`, `y`.
pub const ADD: &str = include_str!("add.wgsl");
/// The gradient at the input of [`RMS_NORM`], and in `per_row` each row's
/// part of the gain's gradient, workgroup 64. Parameters: first row, rows,
/// dim, epsilon (`f32` in the eighth word); then `dy`, `x`, `gain`, `dx`,
/// `per_row`.
pub const RMS_NORM_BWD: &str = include_str!("rms_norm_bwd.wgsl");
/// `y[col]`, the sum of column `col` of `x[rows, cols]`, workgroup 64.
/// Parameters: rows, cols; then `x`, `y`.
pub const SUM_ROWS: &str = include_str!("sum_rows.wgsl");
/// The gradients of [`SWIGLU`] at `gate` and `up`, workgroup 64. Parameters:
/// first, count; then `dy`, `gate`, `up`, `d_gate`, `d_up`.
pub const SWIGLU_BWD: &str = concat!(include_str!("swish.wgsl"), include_str!("gated_bwd.wgsl"));
/// The gradients of [`GEGLU`], bound as [`SWIGLU_BWD`].
pub const GEGLU_BWD: &str = concat!(include_str!("gelu.wgsl"), include_str!("gated_bwd.wgsl"));
/// The gradient of [`SQUARED_RELU`]. Parameters: first, count; then `dy`,
/// `gate`, `d_gate`.
pub const SQUARED_RELU_BWD: &str = include_str!("squared_relu_bwd.wgsl");
/// As [`CROSS_ENTROPY`] for [`crate::distill_loss`]. Parameters: first row,
/// rows, vocabulary, then as `f32` alpha and temperature; then `logits`, the
/// teacher's logits, `targets`, `weights`, `d_logits`, `losses`.
pub const DISTILL: &str = concat!(lanes!("256"), include_str!("distill.wgsl"));
/// An embedding's lookup, `out[row] = table[ids[row]]`, one element to a
/// thread, workgroup 64. Parameters: first element, count, width; then the
/// stored table, `ids` (`u32`), `out`.
pub const GATHER: &str = include_str!("gather.wgsl");
/// The gradient of [`GATHER`], added to the table's, one element to a thread,
/// workgroup 64. Parameters: first element, count, width; then `dy`, the
/// distinct ids, the offsets of each one's positions (one more than the ids),
/// the positions, the table's gradient. All ids are `u32`.
pub const SCATTER_ADD: &str = include_str!("scatter_add.wgsl");
/// Each row's weighted cross entropy against its target and the gradient at
/// its logits, one row to a workgroup of 256: dispatch `(rows, 1)`.
/// Parameters: first row, rows, vocabulary; then `logits`, `targets` and
/// `weights` (`f32`, one per row), `d_logits`, `losses`.
pub const CROSS_ENTROPY: &str = concat!(lanes!("256"), include_str!("cross_entropy.wgsl"));
/// The gradient at the queries of causal self-attention, one (head, row) to a
/// thread, workgroup `(8, 4)`; each row's `(high, total, centre)` is left for
/// [`ATTENTION_DKV`]. Parameters: first row, rows, heads, key heads, head
/// width (at most [`MAX_HEAD_DIM`]), window; then queries, keys, values, the forward output, the gradient at it,
/// `stats[rows, heads, 3]`, `dq`.
pub const ATTENTION_DQ: &str = attention!("attention_dq.wgsl");
/// The gradients at the keys and values, one (key head, key row) to a thread,
/// workgroup `(8, 4)`, after [`ATTENTION_DQ`] has run for every row.
/// Parameters: first key row, count, rows, heads, key heads, head width,
/// window; then queries,
/// keys, values, the gradient at the output, `stats`, `dk`, `dv`.
pub const ATTENTION_DKV: &str = attention!("attention_dkv.wgsl");
/// One [`crate::AdamW`] step with the gradient times `clip` and the rounding of
/// [`crate::AdamW::round_to`], one word to a thread, workgroup 64. Parameters:
/// first word, words, place of element 0 in the file's order, row width, then
/// as `f32` rate, clip, the two bias corrections, beta1, beta2, epsilon and
/// weight decay, then the step's number and the elements; then weights,
/// gradient, first and second moment (its square root in a half format) and
/// the file's row for each row of the buffer.
pub const ADAMW: &str = include_str!("adamw.wgsl");
/// `partial[offset + block]`, the sum of squares of the block of `stretch`
/// elements of `x` that starts at `block * stretch`, one block to a thread,
/// workgroup 64. Parameters: blocks, stretch, length of `x`, offset; then
/// `x`, `partial`.
pub const SQUARES: &str = include_str!("squares.wgsl");
/// The first stored values widened to `f32`, workgroup 64. Parameters: first,
/// count; then the stored values, `out`.
pub const LOAD: &str = include_str!("load.wgsl");
