//! The sizes of every dispatch, computed and checked before anything runs.
//! Each function refuses buffers too short for every element the kernel of
//! the same name indexes. Lengths count `f32` values.

use hmmly_compute::ComputeError;
use hmmly_ml_ops::wgsl::MAX_HEAD_DIM;

/// Threads of one workgroup, as the kernels declare.
const BLOCK: usize = 64;
/// Most workgroups one dispatch may have in a WebGPU default device.
const MAX_GROUPS: usize = 65_535;

fn refused(why: &str) -> ComputeError {
    ComputeError::Unsupported(format!("dispatch refused: {why}"))
}

fn int(value: usize) -> Result<u32, ComputeError> {
    u32::try_from(value).map_err(|_| refused("a size is too large"))
}

fn holds(len: usize, factors: &[usize]) -> Result<usize, ComputeError> {
    let needed = factors
        .iter()
        .try_fold(1usize, |n, &f| n.checked_mul(f))
        .ok_or_else(|| refused("a size overflows"))?;
    if len < needed {
        return Err(refused("a buffer is too short"));
    }
    Ok(needed)
}

fn groups(threads: usize) -> Result<u32, ComputeError> {
    let groups = threads.div_ceil(BLOCK);
    if threads == 0 || groups > MAX_GROUPS {
        return Err(refused("no threads, or too many for one dispatch"));
    }
    int(groups)
}

/// `sum` is `[bins]`, `frames` is `[count, bins]`.
pub(crate) fn mean_add(
    [sum, frames]: [usize; 2],
    count: usize,
    bins: usize,
) -> Result<u32, ComputeError> {
    holds(sum, &[bins])?;
    holds(frames, &[count, bins])?;
    groups(bins)
}

/// `out` is `[pairs, bins]`, `frames` is `[pairs, 2, bins]`.
pub(crate) fn transitions(
    [out, frames]: [usize; 2],
    pairs: usize,
    bins: usize,
) -> Result<u32, ComputeError> {
    holds(out, &[pairs, bins])?;
    holds(frames, &[pairs, 2, bins])?;
    groups(pairs)
}

/// `out` is `[count, bins]`, `mean` is `[bins]` and `transitions` is
/// `[rows, bins]`, read only if there are rows.
pub(crate) fn spectra(
    [out, mean, transitions]: [usize; 3],
    count: usize,
    bins: usize,
    rows: usize,
) -> Result<u32, ComputeError> {
    let threads = holds(out, &[count, bins])?;
    holds(mean, &[bins])?;
    holds(transitions, &[rows, bins])?;
    int(threads)?;
    groups(count * bins)
}

/// The frames that overlap the samples `[start, start + count)` of a song of
/// `frames` frames, as `(first, how many)`.
pub(crate) fn overlapping(
    start: usize,
    count: usize,
    [frames, nfft, hop]: [usize; 3],
) -> Result<(usize, usize), ComputeError> {
    let total = frames
        .checked_mul(hop)
        .and_then(|n| n.checked_add(nfft))
        .ok_or_else(|| refused("a size overflows"))?;
    int(total)?;
    let end = start.checked_add(count).filter(|&end| end <= total);
    let (Some(end), true) = (end, frames > 0 && hop > 0 && count > 0) else {
        return Err(refused("samples past the end"));
    };
    let first = (start + 1).saturating_sub(nfft) / hop;
    let last = ((end - 1) / hop).min(frames - 1);
    // The last samples may lie past every window: one frame is still bound.
    let first = first.min(last);
    Ok((first, last - first + 1))
}

/// `audio` is `[count]` and `spectra` is `[window, bins]`, the frames
/// [`overlapping`] names.
pub(crate) fn synthesis(
    [audio, spectra]: [usize; 2],
    count: usize,
    window: usize,
    bins: usize,
) -> Result<u32, ComputeError> {
    holds(audio, &[count])?;
    holds(spectra, &[window, bins])?;
    groups(count)
}

/// The workgroups of a matrix product of the rows `[first, first + count)`:
/// `x` is `[rows, inner]`, `w` is `[cols, inner]`, `y` is `[rows, cols]`.
pub(crate) fn matmul(
    [x, w, y]: [usize; 3],
    [first, count]: [usize; 2],
    inner: usize,
    cols: usize,
) -> Result<[u32; 2], ComputeError> {
    let rows = end(first, count)?;
    holds(x, &[rows, inner])?;
    holds(w, &[cols, inner])?;
    holds(y, &[rows, cols])?;
    int(inner)?;
    two([cols.div_ceil(BLOCK), count.div_ceil(BLOCK)])
}

/// `x` and `y` are `[rows, dim]`, `gain` is `[dim]`.
pub(crate) fn rms_norm(
    [x, gain, y]: [usize; 3],
    [first, count]: [usize; 2],
    dim: usize,
) -> Result<[u32; 2], ComputeError> {
    let rows = end(first, count)?;
    holds(x, &[rows, dim])?;
    holds(gain, &[dim])?;
    holds(y, &[rows, dim])?;
    Ok([groups(count)?, 1])
}

/// `x` is `[rows, heads, head_dim]` and `turns` covers the positions
/// `[0, pos0 + rows)`, a cosine and sine per pair.
pub(crate) fn rope(
    [x, turns]: [usize; 2],
    [first, count]: [usize; 2],
    [heads, head_dim]: [usize; 2],
    pos0: usize,
) -> Result<[u32; 2], ComputeError> {
    let rows = end(first, count)?;
    if !head_dim.is_multiple_of(2) {
        return Err(refused("an odd head width"));
    }
    holds(x, &[rows, heads, head_dim])?;
    holds(turns, &[end(pos0, rows)?, head_dim])?;
    two([heads.div_ceil(8), count.div_ceil(8)])
}

/// `q` and `out` are `[rows, heads, head_dim]`, the caches
/// `[past + rows, heads, head_dim]`.
pub(crate) fn attention(
    [q, keys, values, out]: [usize; 4],
    [first, count]: [usize; 2],
    past: usize,
    [heads, head_dim]: [usize; 2],
) -> Result<[u32; 2], ComputeError> {
    let rows = end(first, count)?;
    let seen = end(past, rows)?;
    if head_dim == 0 || head_dim > MAX_HEAD_DIM {
        return Err(refused("attention heads too wide"));
    }
    holds(q, &[rows, heads, head_dim])?;
    holds(keys, &[seen, heads, head_dim])?;
    holds(values, &[seen, heads, head_dim])?;
    holds(out, &[rows, heads, head_dim])?;
    two([heads, count])
}

/// `dy`, `x`, `dx` and `per_row` are `[rows, dim]`, `gain` is `[dim]`.
pub(crate) fn rms_norm_bwd(
    [dy, x, gain, dx, per_row]: [usize; 5],
    [first, count]: [usize; 2],
    dim: usize,
) -> Result<[u32; 2], ComputeError> {
    let rows = end(first, count)?;
    holds(dy, &[rows, dim])?;
    holds(per_row, &[rows, dim])?;
    rms_norm([x, gain, dx], [first, count], dim)
}

/// `logits` and `d_logits` are `[rows, vocab]`, the rest `[rows]`.
pub(crate) fn cross_entropy(
    [logits, targets, weights, d_logits, losses]: [usize; 5],
    [first, count]: [usize; 2],
    vocab: usize,
) -> Result<[u32; 2], ComputeError> {
    let rows = end(first, count)?;
    holds(logits, &[rows, vocab])?;
    holds(d_logits, &[rows, vocab])?;
    for len in [targets, weights, losses] {
        holds(len, &[rows])?;
    }
    two([count, 1])
}

/// The query rows `[first, first + count)`: `q`, `keys`, `values`, `out`,
/// `d_out` and `dq` are `[rows, heads, head_dim]`, `stats` is
/// `[rows, heads, 3]`.
pub(crate) fn attention_dq(
    [q, keys, values, out, d_out, stats, dq]: [usize; 7],
    [first, count]: [usize; 2],
    [heads, head_dim]: [usize; 2],
) -> Result<[u32; 2], ComputeError> {
    let rows = end(first, count)?;
    holds(d_out, &[rows, heads, head_dim])?;
    holds(dq, &[rows, heads, head_dim])?;
    holds(stats, &[rows, heads, 3])?;
    attention([q, keys, values, out], [first, count], 0, [heads, head_dim])
}

/// The key rows `[first, first + count)` of `rows`: every buffer but `stats`,
/// `[rows, heads, 3]`, is `[rows, heads, head_dim]`.
pub(crate) fn attention_dkv(
    [q, keys, values, d_out, stats, dk, dv]: [usize; 7],
    [first, count]: [usize; 2],
    rows: usize,
    [heads, head_dim]: [usize; 2],
) -> Result<[u32; 2], ComputeError> {
    if end(first, count)? > rows {
        return Err(refused("key rows past the end"));
    }
    if head_dim == 0 || head_dim > MAX_HEAD_DIM {
        return Err(refused("attention heads too wide"));
    }
    for len in [q, keys, values, d_out, dk, dv] {
        holds(len, &[rows, heads, head_dim])?;
    }
    holds(stats, &[rows, heads, 3])?;
    two([heads.div_ceil(8), count.div_ceil(4)])
}

/// The words `[first, first + count)` of a matrix of `len` values, `per_word`
/// to a word: `words` are the lengths of the buffers of packed values, `g` of
/// the gradient, and `rows` of the table with one entry per row of `width`.
pub(crate) fn adamw(
    words: [usize; 3],
    [g, rows]: [usize; 2],
    [len, per_word, width]: [usize; 3],
    [first, count]: [usize; 2],
) -> Result<[u32; 2], ComputeError> {
    if per_word == 0 || width == 0 || len == 0 {
        return Err(refused("an empty matrix"));
    }
    if end(first, count)? > len.div_ceil(per_word) {
        return Err(refused("words past the end"));
    }
    for held in words {
        holds(held, &[len.div_ceil(per_word)])?;
    }
    holds(g, &[len])?;
    holds(rows, &[len.div_ceil(width)])?;
    int(len)?;
    Ok([groups(count)?, 1])
}

/// Every buffer holds the elements `[first, first + count)`.
pub(crate) fn elementwise(
    lens: &[usize],
    [first, count]: [usize; 2],
) -> Result<[u32; 2], ComputeError> {
    let end = end(first, count)?;
    for &len in lens {
        holds(len, &[end])?;
    }
    Ok([groups(count)?, 1])
}

/// A grid of `[columns, rows]` threads in workgroups of 64 x 1, over buffers
/// that hold at least the elements `needs` names, each a product.
pub(crate) fn grid(
    needs: &[(usize, &[usize])],
    [columns, rows]: [usize; 2],
) -> Result<[u32; 2], ComputeError> {
    for &(len, factors) in needs {
        holds(len, factors)?;
    }
    two([columns.div_ceil(BLOCK), rows])
}

fn end(first: usize, count: usize) -> Result<usize, ComputeError> {
    let end = first
        .checked_add(count)
        .ok_or_else(|| refused("a size overflows"))?;
    int(end)?;
    Ok(end)
}

fn two([x, y]: [usize; 2]) -> Result<[u32; 2], ComputeError> {
    if x == 0 || y == 0 || x > MAX_GROUPS || y > MAX_GROUPS {
        return Err(refused("no threads, or too many for one dispatch"));
    }
    Ok([int(x)?, int(y)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_buffers_and_oversized_dispatches_are_refused() {
        assert!(mean_add([129, 258], 2, 129).is_ok());
        assert!(mean_add([129, 257], 2, 129).is_err());
        assert!(mean_add([128, 258], 2, 129).is_err());
        assert!(transitions([129, 258], 1, 129).is_ok());
        assert!(transitions([129, 257], 1, 129).is_err());
        assert!(spectra([1032, 129, 1], 8, 129, 0).is_ok());
        assert!(spectra([1032, 129, 128], 8, 129, 1).is_err());
        assert!(spectra([MAX_GROUPS * BLOCK * 2, 2, 0], MAX_GROUPS * BLOCK, 2, 0).is_err());
        assert!(synthesis([100, 1032], 100, 8, 129).is_ok());
        assert!(synthesis([99, 1032], 100, 8, 129).is_err());
        assert!(synthesis([100, 1031], 100, 8, 129).is_err());
    }

    #[test]
    fn every_transformer_kernel_refuses_a_short_buffer() {
        assert!(matmul([8, 12, 6], [0, 2], 4, 3).is_ok());
        assert!(matmul([8, 12, 6], [1, 2], 4, 3).is_err());
        assert!(matmul([8, 11, 6], [0, 2], 4, 3).is_err());
        assert!(rms_norm([8, 4, 8], [0, 2], 4).is_ok());
        assert!(rms_norm([8, 3, 8], [0, 2], 4).is_err());
        assert!(rope([16, 20], [0, 2], [2, 4], 3).is_ok());
        assert!(rope([16, 19], [0, 2], [2, 4], 3).is_err());
        assert!(attention([16, 32, 32, 16], [0, 2], 2, [2, 4]).is_ok());
        assert!(attention([16, 31, 32, 16], [0, 2], 2, [2, 4]).is_err());
        assert!(attention([600, 600, 600, 600], [0, 1], 0, [2, 300]).is_err());
        assert!(elementwise(&[4, 4], [2, 2]).is_ok());
        assert!(elementwise(&[4, 3], [2, 2]).is_err());
    }

    #[test]
    fn every_training_kernel_refuses_a_short_buffer() {
        assert!(rms_norm_bwd([8, 8, 4, 8, 8], [0, 2], 4).is_ok());
        for short in 0..5 {
            let mut lens = [8, 8, 4, 8, 8];
            lens[short] -= 1;
            assert!(rms_norm_bwd(lens, [0, 2], 4).is_err());
        }
        assert!(cross_entropy([6, 2, 2, 6, 2], [0, 2], 3).is_ok());
        for short in 0..5 {
            let mut lens = [6, 2, 2, 6, 2];
            lens[short] -= 1;
            assert!(cross_entropy(lens, [0, 2], 3).is_err());
        }
        let dq = [16, 16, 16, 16, 16, 12, 16];
        assert!(attention_dq(dq, [0, 2], [2, 4]).is_ok());
        assert!(attention_dkv(dq_to_dkv(dq), [0, 2], 2, [2, 4]).is_ok());
        assert!(attention_dkv(dq_to_dkv(dq), [1, 2], 2, [2, 4]).is_err());
        for short in 0..7 {
            let mut lens = dq;
            lens[short] -= 1;
            assert!(attention_dq(lens, [0, 2], [2, 4]).is_err());
            let mut lens = dq_to_dkv(dq);
            lens[short] -= 1;
            assert!(attention_dkv(lens, [0, 2], 2, [2, 4]).is_err());
        }
    }

    /// The same lengths, with `stats` where the other function takes it.
    fn dq_to_dkv(mut lens: [usize; 7]) -> [usize; 7] {
        lens.swap(4, 5);
        lens
    }

    #[test]
    fn an_update_of_an_odd_number_of_halves_is_bounded() {
        assert!(adamw([3, 3, 3], [5, 1], [5, 2, 5], [0, 3]).is_ok());
        assert!(adamw([3, 3, 3], [5, 1], [5, 2, 5], [1, 3]).is_err());
        assert!(adamw([3, 2, 3], [5, 1], [5, 2, 5], [0, 3]).is_err());
        assert!(adamw([3, 3, 3], [4, 1], [5, 2, 5], [0, 3]).is_err());
        assert!(adamw([8, 8, 8], [8, 1], [8, 1, 4], [0, 8]).is_err());
        assert!(adamw([8, 8, 8], [8, 2], [8, 1, 4], [0, 8]).is_ok());
    }

    #[test]
    fn a_grid_refuses_a_short_buffer() {
        assert!(grid(&[(12, &[3, 4])], [4, 3]).is_ok());
        assert!(grid(&[(11, &[3, 4])], [4, 3]).is_err());
        assert!(grid(&[(0, &[])], [4, MAX_GROUPS + 1]).is_err());
    }

    #[test]
    fn the_overlapping_frames_cover_every_window_of_the_samples() {
        let song = [8, 256, 64];
        assert_eq!(overlapping(0, 64, song).unwrap(), (0, 1));
        // As the kernel counts, one frame too many at a window's edge.
        assert_eq!(overlapping(256, 64, song).unwrap(), (0, 5));
        assert_eq!(overlapping(320, 64, song).unwrap(), (1, 5));
        assert_eq!(overlapping(0, 768, song).unwrap(), (0, 8));
        assert_eq!(overlapping(767, 1, song).unwrap(), (7, 1));
        assert!(overlapping(700, 69, song).is_err());
    }
}
