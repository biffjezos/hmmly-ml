//! The launch sizes of every kernel, computed and checked before anything
//! runs. Each function refuses buffers too short for every element the kernel
//! of the same name indexes.

/// Threads of the one-dimensional blocks. A power of two: the kernels reduce
/// within a block by halving.
pub(crate) const BLOCK: u32 = 256;
/// Side of the matrix product's output tile.
pub(crate) const TILE: u32 = 16;
/// Widest attention head: each of its values is summed by one thread.
pub(crate) const MAX_HEAD_DIM: usize = BLOCK as usize;

/// The largest count a kernel holds in an `int`, with room for one block.
const MAX_INT: usize = (i32::MAX - 1024) as usize;

/// Why a launch is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BadShape(pub(crate) &'static str);

/// Grid and block of one launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Grid {
    pub(crate) grid: (u32, u32, u32),
    pub(crate) block: (u32, u32, u32),
}

fn int(value: usize) -> Result<i32, BadShape> {
    if value == 0 || value > MAX_INT {
        return Err(BadShape("a size is zero or too large"));
    }
    i32::try_from(value).map_err(|_| BadShape("a size is too large"))
}

fn holds(len: usize, factors: &[usize]) -> Result<usize, BadShape> {
    let needed = factors
        .iter()
        .try_fold(1usize, |n, &f| n.checked_mul(f))
        .ok_or(BadShape("a size overflows"))?;
    if len < needed {
        return Err(BadShape("a buffer is too short"));
    }
    Ok(needed)
}

fn blocks(items: usize, per_block: u32) -> Result<u32, BadShape> {
    int(items)?;
    u32::try_from(items.div_ceil(per_block as usize)).map_err(|_| BadShape("a size is too large"))
}

/// `y[rows, cols] = x[rows, inner] * w[cols, inner]^T`.
pub(crate) fn matmul(
    [x, w, y]: [usize; 3],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Result<(Grid, [i32; 3]), BadShape> {
    holds(x, &[rows, inner])?;
    holds(w, &[cols, inner])?;
    holds(y, &[rows, cols])?;
    let args = [int(rows)?, int(inner)?, int(cols)?];
    let grid = Grid {
        grid: (blocks(cols, TILE)?, blocks(rows, TILE)?, 1),
        block: (TILE, TILE, 1),
    };
    Ok((grid, args))
}

/// `y[rows, head_dim]` is head `head` of `x[rows, heads * head_dim]`, or the
/// other way round: `narrow` and `whole` are those two buffers.
pub(crate) fn head_columns(
    [narrow, whole]: [usize; 2],
    [rows, heads, head_dim]: [usize; 3],
    head: usize,
) -> Result<(Grid, [i32; 4]), BadShape> {
    let count = holds(narrow, &[rows, head_dim])?;
    holds(whole, &[rows, heads, head_dim])?;
    if head >= heads {
        return Err(BadShape("no such head"));
    }
    let head = i32::try_from(head).map_err(|_| BadShape("a size is too large"))?;
    let args = [int(rows)?, int(heads)?, int(head_dim)?, head];
    Ok((per_element(count)?, args))
}

/// One block per row of `[rows, seen]`; row `r` reads `past + r + 1` columns.
pub(crate) fn softmax_causal(
    scores: usize,
    rows: usize,
    seen: usize,
    past: usize,
) -> Result<(Grid, [i32; 2]), BadShape> {
    holds(scores, &[rows, seen])?;
    if past.checked_add(rows).is_none_or(|end| end > seen) {
        return Err(BadShape("a row sees past the keys"));
    }
    let past = i32::try_from(past).map_err(|_| BadShape("a size is too large"))?;
    let grid = Grid {
        grid: (blocks(rows, 1)?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, [int(seen)?, past]))
}

/// One block per row; `weights` and `ds` are `[rows, seen]`, `out` and
/// `d_out` are `[rows, head_dim]`.
pub(crate) fn score_gradient(
    [weights, out, d_out, ds]: [usize; 4],
    rows: usize,
    seen: usize,
    head_dim: usize,
) -> Result<(Grid, [i32; 2]), BadShape> {
    for scores in [weights, ds] {
        holds(scores, &[rows, seen])?;
    }
    holds(out, &[rows, head_dim])?;
    holds(d_out, &[rows, head_dim])?;
    let grid = Grid {
        grid: (blocks(rows, 1)?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, [int(seen)?, int(head_dim)?]))
}

/// One block per row.
pub(crate) fn rms_norm(
    [x, gain, y]: [usize; 3],
    rows: usize,
    dim: usize,
) -> Result<(Grid, [i32; 2]), BadShape> {
    holds(x, &[rows, dim])?;
    holds(y, &[rows, dim])?;
    holds(gain, &[dim])?;
    let grid = Grid {
        grid: (blocks(rows, 1)?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, [int(rows)?, int(dim)?]))
}

/// One thread per pair of values; the first row is at position `pos0`.
pub(crate) fn rope(
    len: usize,
    rows: usize,
    heads: usize,
    head_dim: usize,
    pos0: usize,
) -> Result<(Grid, [i32; 4]), BadShape> {
    if !head_dim.is_multiple_of(2) {
        return Err(BadShape("the head size is odd"));
    }
    let values = holds(len, &[rows, heads, head_dim])?;
    pos0.checked_add(rows)
        .ok_or(BadShape("a position overflows"))
        .and_then(int)?;
    let args = [
        int(rows)?,
        int(heads)?,
        int(head_dim)?,
        i32::try_from(pos0).map_err(|_| BadShape("a position is too large"))?,
    ];
    let grid = Grid {
        grid: (blocks(values / 2, BLOCK)?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, args))
}

/// Widest block stretch of `squares`.
const STRETCH: u32 = 4096;

/// One block per row and head of the backward attention. `lens` are of
/// buffers of `rows * heads * head_dim` values and of three stats per row and
/// head, so the shorter of the two bounds every one of them.
pub(crate) fn attention_backward(
    lens: &[usize],
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(Grid, [i32; 3]), BadShape> {
    if head_dim > MAX_HEAD_DIM {
        return Err(BadShape("the attention head is too wide"));
    }
    let (values, stats) = lens.split_at(lens.len().saturating_sub(1));
    for &len in values {
        holds(len, &[rows, heads, head_dim])?;
    }
    for &len in stats {
        holds(len, &[rows, heads, 3])?;
    }
    let args = [int(rows)?, int(heads)?, int(head_dim)?];
    let heads = blocks(heads, 1)?;
    if heads > u32::from(u16::MAX) {
        return Err(BadShape("too many heads"));
    }
    let grid = Grid {
        grid: (blocks(rows, 1)?, heads, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, args))
}

/// One block per row.
pub(crate) fn rms_norm_bwd(
    [dy, x, gain, dx, per_row]: [usize; 5],
    rows: usize,
    dim: usize,
) -> Result<(Grid, [i32; 2]), BadShape> {
    for len in [dy, x, dx, per_row] {
        holds(len, &[rows, dim])?;
    }
    rms_norm([x, gain, dx], rows, dim)
}

/// One thread per column.
pub(crate) fn sum_rows(
    [x, y]: [usize; 2],
    rows: usize,
    cols: usize,
) -> Result<(Grid, [i32; 2]), BadShape> {
    holds(x, &[rows, cols])?;
    holds(y, &[cols])?;
    let grid = Grid {
        grid: (blocks(cols, BLOCK)?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, [int(rows)?, int(cols)?]))
}

/// One block per row of logits.
pub(crate) fn cross_entropy(
    [logits, targets, weights, d_logits, losses]: [usize; 5],
    rows: usize,
    vocab: usize,
) -> Result<(Grid, [i32; 2]), BadShape> {
    holds(logits, &[rows, vocab])?;
    holds(d_logits, &[rows, vocab])?;
    for len in [targets, weights, losses] {
        holds(len, &[rows])?;
    }
    let grid = Grid {
        grid: (blocks(rows, 1)?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, [int(rows)?, int(vocab)?]))
}

/// The number of partial sums `squares` writes for `len` values.
pub(crate) fn partial_sums(len: usize) -> usize {
    len.div_ceil(STRETCH as usize)
}

/// One block per `stretch` values of the input, two sums each.
pub(crate) fn moments([x, sums]: [usize; 2], stretch: usize) -> Result<(Grid, [i32; 2]), BadShape> {
    holds(sums, &[2, x.div_ceil(stretch.max(1))])?;
    let block = u32::try_from(stretch).map_err(|_| BadShape("a size is too large"))?;
    let grid = Grid {
        grid: (blocks(x, block.max(1))?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, [int(x)?, int(stretch)?]))
}

/// One block per stretch of the input, one partial sum each.
pub(crate) fn squares([x, partial]: [usize; 2]) -> Result<(Grid, [i32; 2]), BadShape> {
    holds(partial, &[partial_sums(x)])?;
    let grid = Grid {
        grid: (blocks(x, STRETCH)?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, [int(x)?, int(STRETCH as usize)?]))
}

/// One block per row and head; rows `past..past + rows` attend to everything
/// up to themselves.
pub(crate) fn attention(
    [q, keys, values, out, stats]: [usize; 5],
    past: usize,
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(Grid, [i32; 3]), BadShape> {
    if head_dim > MAX_HEAD_DIM {
        return Err(BadShape("the attention head is too wide"));
    }
    let seen = past
        .checked_add(rows)
        .ok_or(BadShape("a position overflows"))?;
    int(seen)?;
    holds(q, &[rows, heads, head_dim])?;
    holds(out, &[rows, heads, head_dim])?;
    holds(stats, &[rows, heads, 3])?;
    holds(keys, &[seen, heads, head_dim])?;
    holds(values, &[seen, heads, head_dim])?;
    let args = [
        i32::try_from(past).map_err(|_| BadShape("a position is too large"))?,
        int(heads)?,
        int(head_dim)?,
    ];
    let heads = blocks(heads, 1)?;
    if heads > u32::from(u16::MAX) {
        return Err(BadShape("too many heads"));
    }
    let grid = Grid {
        grid: (blocks(rows, 1)?, heads, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, args))
}

/// One thread per element, for `len` elements of every buffer.
pub(crate) fn elementwise(lens: &[usize], len: usize) -> Result<(Grid, i32), BadShape> {
    for &buffer in lens {
        holds(buffer, &[len])?;
    }
    Ok((per_element(len)?, int(len)?))
}

/// One thread per sample of each output step's inputs. `length` is the signal
/// extended to more than the padding.
pub(crate) fn gather(
    [x, columns]: [usize; 2],
    [channels, kernel, time, outputs]: [usize; 4],
    [stride, left, length]: [usize; 3],
) -> Result<(Grid, [i32; 7]), BadShape> {
    holds(x, &[channels, time])?;
    let total = holds(columns, &[channels, kernel, outputs])?;
    // The last index any thread forms.
    int(outputs
        .checked_mul(stride)
        .and_then(|n| n.checked_add(kernel))
        .ok_or(BadShape("a position overflows"))?)?;
    int(length.checked_mul(2).ok_or(BadShape("a size overflows"))?)?;
    let args = [
        int(channels)?,
        int(kernel)?,
        int(time)?,
        int(outputs)?,
        int(stride)?,
        i32::try_from(left).map_err(|_| BadShape("a position is too large"))?,
        int(length)?,
    ];
    Ok((per_element(total)?, args))
}

/// One thread per element of a grid of `items`.
fn per_element(items: usize) -> Result<Grid, BadShape> {
    Ok(Grid {
        grid: (blocks(items, BLOCK)?, 1, 1),
        block: (BLOCK, 1, 1),
    })
}

/// One thread per value: `out` and `old_mean` are `[bins]`, `frames` is
/// `[count, bins]`.
pub(crate) fn spectral_mean(
    [out, frames, old_mean]: [usize; 3],
    count: usize,
    bins: usize,
    learned: usize,
) -> Result<(Grid, [i32; 3]), BadShape> {
    holds(out, &[bins])?;
    holds(old_mean, &[bins])?;
    holds(frames, &[count, bins])?;
    if learned
        .checked_add(count)
        .is_none_or(|total| total > MAX_INT)
    {
        return Err(BadShape("too many frames"));
    }
    let learned = i32::try_from(learned).map_err(|_| BadShape("a size is too large"))?;
    Ok((per_element(bins)?, [int(count)?, int(bins)?, learned]))
}

/// One thread per pair: `out` is `[pairs, bins]`, `frames` is `[count, bins]`.
/// A pair past the last frame is skipped by the kernel, so every first frame
/// it starts from must be an `int`.
pub(crate) fn spectral_transitions(
    [out, frames]: [usize; 2],
    count: usize,
    bins: usize,
    stride: usize,
    pairs: usize,
) -> Result<(Grid, [i32; 4]), BadShape> {
    holds(out, &[pairs, bins])?;
    holds(frames, &[count, bins])?;
    int(pairs
        .checked_mul(stride)
        .ok_or(BadShape("a size overflows"))?)?;
    let args = [int(count)?, int(bins)?, int(stride)?, int(pairs)?];
    Ok((per_element(pairs)?, args))
}

/// One thread per coefficient: `out` is `[frames, bins]`, `mean` is `[bins]`
/// and `transitions` is `[rows, bins]`, read only if there are rows.
pub(crate) fn spectral_spectra(
    [out, mean, transitions]: [usize; 3],
    frames: usize,
    bins: usize,
    rows: usize,
) -> Result<(Grid, [i32; 3]), BadShape> {
    let count = holds(out, &[frames, bins])?;
    holds(mean, &[bins])?;
    holds(transitions, &[rows, bins])?;
    let rows = if rows == 0 { 0 } else { int(rows)? };
    Ok((per_element(count)?, [int(bins)?, int(frames)?, rows]))
}

/// One thread per sample of `[start, start + count)` of `audio`, which holds
/// every frame's window; `spectra` is `[frames, bins]`.
pub(crate) fn spectral_synthesis(
    [audio, spectra]: [usize; 2],
    [frames, bins, nfft, hop]: [usize; 4],
    start: usize,
    count: usize,
) -> Result<(Grid, [i32; 6]), BadShape> {
    holds(spectra, &[frames, bins])?;
    let total = frames
        .checked_mul(hop)
        .and_then(|n| n.checked_add(nfft))
        .ok_or(BadShape("a size overflows"))?;
    holds(audio, &[total])?;
    int(total)?;
    if start.checked_add(count).is_none_or(|end| end > total) {
        return Err(BadShape("samples past the end"));
    }
    let start = i32::try_from(start).map_err(|_| BadShape("a size is too large"))?;
    let args = [
        int(bins)?,
        int(frames)?,
        int(nfft)?,
        int(hop)?,
        start,
        int(count)?,
    ];
    Ok((per_element(count)?, args))
}

/// `full` is the untrimmed length of the output.
pub(crate) fn overlap(
    [parts, bias, y]: [usize; 3],
    [channels, kernel, time, stride, full]: [usize; 5],
) -> Result<(Grid, [i32; 5]), BadShape> {
    holds(parts, &[channels, kernel, time])?;
    holds(bias, &[channels])?;
    let total = holds(y, &[channels, full])?;
    let args = [
        int(channels)?,
        int(kernel)?,
        int(time)?,
        int(stride)?,
        int(full)?,
    ];
    Ok((per_element(total)?, args))
}

/// One thread per element of `x[channels, time]`; `rows` are buffers of one
/// value per channel.
pub(crate) fn per_channel(
    x: usize,
    rows: &[usize],
    channels: usize,
    time: usize,
) -> Result<(Grid, [i32; 2]), BadShape> {
    let total = holds(x, &[channels, time])?;
    for &row in rows {
        holds(row, &[channels])?;
    }
    Ok((per_element(total)?, [int(channels)?, int(time)?]))
}

/// The columns of `x[channels, full]` from `left` on, `kept` of them.
pub(crate) fn trim(
    [x, y]: [usize; 2],
    [channels, full, kept, left]: [usize; 4],
) -> Result<(Grid, [i32; 4]), BadShape> {
    holds(x, &[channels, full])?;
    let total = holds(y, &[channels, kept])?;
    if left.checked_add(kept).is_none_or(|end| end > full) {
        return Err(BadShape("the trim leaves the signal"));
    }
    let left = i32::try_from(left).map_err(|_| BadShape("a position is too large"))?;
    let args = [int(channels)?, int(full)?, int(kept)?, left];
    Ok((per_element(total)?, args))
}

/// One block per unit at step `t`.
pub(crate) fn lstm_step(
    [from_input, hidden, bias, cell, out]: [usize; 5],
    size: usize,
    time: usize,
    t: usize,
) -> Result<(Grid, [i32; 3]), BadShape> {
    holds(from_input, &[4, size, time])?;
    holds(hidden, &[4, size, size])?;
    holds(bias, &[4, size])?;
    holds(cell, &[size])?;
    holds(out, &[size, time])?;
    if t >= time {
        return Err(BadShape("a time step past the signal"));
    }
    let args = [
        int(size)?,
        int(time)?,
        i32::try_from(t).map_err(|_| BadShape("a position is too large"))?,
    ];
    let grid = Grid {
        grid: (blocks(size, 1)?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, args))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHORT: BadShape = BadShape("a buffer is too short");

    #[test]
    fn every_buffer_of_a_matrix_product_is_checked() {
        let (grid, args) = matmul([34, 51, 6], 2, 17, 3).unwrap();
        assert_eq!((grid.grid, args), ((1, 1, 1), [2, 17, 3]));
        assert_eq!(matmul([33, 51, 6], 2, 17, 3), Err(SHORT));
        assert_eq!(matmul([34, 50, 6], 2, 17, 3), Err(SHORT));
        assert_eq!(matmul([34, 51, 5], 2, 17, 3), Err(SHORT));
        assert!(matmul([usize::MAX; 3], usize::MAX, 2, 1).is_err());
        assert!(matmul([1; 3], 0, 1, 1).is_err());
        let (grid, _) = matmul([33 * 4, 40 * 4, 33 * 40], 33, 4, 40).unwrap();
        assert_eq!(grid.grid, (3, 3, 1));
    }

    #[test]
    fn attention_needs_every_key_up_to_the_last_row() {
        // 2 rows after 3 earlier ones, 2 heads of 4.
        let (grid, args) = attention([16, 40, 40, 16, 12], 3, 2, 2, 4).unwrap();
        assert_eq!((grid.grid, args), ((2, 2, 1), [3, 2, 4]));
        assert_eq!(attention([16, 39, 40, 16, 12], 3, 2, 2, 4), Err(SHORT));
        assert_eq!(attention([16, 40, 39, 16, 12], 3, 2, 2, 4), Err(SHORT));
        assert_eq!(attention([15, 40, 40, 16, 12], 3, 2, 2, 4), Err(SHORT));
        assert_eq!(attention([16, 40, 40, 15, 12], 3, 2, 2, 4), Err(SHORT));
        assert_eq!(attention([16, 40, 40, 16, 11], 3, 2, 2, 4), Err(SHORT));
        assert!(attention([usize::MAX; 5], usize::MAX, 1, 1, 2).is_err());
        assert!(attention([usize::MAX; 5], 0, 1, 1, 258).is_err());
    }

    #[test]
    fn rows_rotations_and_elements_are_checked() {
        assert_eq!(rms_norm([8, 4, 8], 2, 4).unwrap().0.grid, (2, 1, 1));
        assert_eq!(rms_norm([8, 3, 8], 2, 4), Err(SHORT));
        assert_eq!(rope(1024, 1, 2, 512, 7).unwrap().1, [1, 2, 512, 7]);
        assert_eq!(rope(1023, 1, 2, 512, 7), Err(SHORT));
        assert!(rope(12, 1, 2, 3, 0).is_err());
        assert!(rope(8, 1, 1, 8, usize::MAX).is_err());
        assert_eq!(elementwise(&[257, 300], 257).unwrap().0.grid, (2, 1, 1));
        assert_eq!(elementwise(&[257, 256], 257), Err(SHORT));
    }

    #[test]
    fn the_training_kernels_buffers_are_checked() {
        // 2 rows of 2 heads of 4: 16 values, 12 stats.
        assert_eq!(attention_backward(&[16, 12], 2, 2, 4).unwrap().1, [2, 2, 4]);
        assert_eq!(attention_backward(&[16, 11], 2, 2, 4), Err(SHORT));
        assert!(rms_norm_bwd([8, 8, 4, 8, 8], 2, 4).is_ok());
        assert_eq!(rms_norm_bwd([8, 8, 4, 8, 7], 2, 4), Err(SHORT));
        assert_eq!(sum_rows([8, 4], 2, 4).unwrap().0.grid, (1, 1, 1));
        assert_eq!(sum_rows([8, 3], 2, 4), Err(SHORT));
        assert!(cross_entropy([8, 2, 2, 8, 2], 2, 4).is_ok());
        assert_eq!(cross_entropy([8, 2, 1, 8, 2], 2, 4), Err(SHORT));
        assert_eq!(squares([4097, 2]).unwrap().0.grid, (2, 1, 1));
        assert_eq!(squares([4097, 1]), Err(SHORT));
        assert_eq!(partial_sums(4096), 1);
    }

    #[test]
    fn the_codec_kernels_buffers_are_checked() {
        let gathered = |lens| gather(lens, [2, 3, 5, 3], [2, 1, 5]);
        assert_eq!(gathered([10, 18]).unwrap().1, [2, 3, 5, 3, 2, 1, 5]);
        assert_eq!(gathered([9, 18]), Err(SHORT));
        assert_eq!(gathered([10, 17]), Err(SHORT));
        assert!(overlap([12, 2, 10], [2, 2, 3, 2, 5]).is_ok());
        assert_eq!(overlap([11, 2, 10], [2, 2, 3, 2, 5]), Err(SHORT));
        assert_eq!(overlap([12, 1, 10], [2, 2, 3, 2, 5]), Err(SHORT));
        assert_eq!(overlap([12, 2, 9], [2, 2, 3, 2, 5]), Err(SHORT));
        // The kernel divides by the stride.
        assert!(overlap([12, 2, 10], [2, 2, 3, 0, 5]).is_err());
        assert_eq!(moments([4097, 4], 4096).unwrap().0.grid, (2, 1, 1));
        assert_eq!(moments([4097, 3], 4096), Err(SHORT));
        assert!(per_channel(6, &[2, 2], 2, 3).is_ok());
        assert_eq!(per_channel(5, &[2], 2, 3), Err(SHORT));
        assert_eq!(per_channel(6, &[2, 1], 2, 3), Err(SHORT));
        assert!(trim([10, 6], [2, 5, 3, 2]).is_ok());
        assert!(trim([10, 6], [2, 5, 3, 3]).is_err());
        assert_eq!(trim([10, 5], [2, 5, 3, 0]), Err(SHORT));
        assert!(lstm_step([24, 16, 8, 2, 6], 2, 3, 2).is_ok());
        assert!(lstm_step([24, 16, 8, 2, 6], 2, 3, 3).is_err());
        assert_eq!(lstm_step([24, 15, 8, 2, 6], 2, 3, 0), Err(SHORT));
    }

    #[test]
    fn spectral_launches_refuse_short_buffers_and_out_of_range_samples() {
        assert!(spectral_mean([129, 258, 129], 2, 129, 0).is_ok());
        assert!(spectral_mean([129, 257, 129], 2, 129, 0).is_err());
        assert!(spectral_mean([129, 258, 129], 2, 129, MAX_INT).is_err());
        assert!(spectral_transitions([129, 258], 2, 129, 1, 1).is_ok());
        assert!(spectral_transitions([128, 258], 2, 129, 1, 1).is_err());
        assert!(spectral_spectra([1032, 129, 1], 8, 129, 0).is_ok());
        assert!(spectral_spectra([1032, 129, 128], 8, 129, 1).is_err());
        let sizes = [8, 129, 256, 64];
        assert!(spectral_synthesis([768, 1032], sizes, 0, 768).is_ok());
        assert!(spectral_synthesis([767, 1032], sizes, 0, 767).is_err());
        assert!(spectral_synthesis([768, 1032], sizes, 700, 69).is_err());
        assert!(spectral_synthesis([768, 1031], sizes, 0, 768).is_err());
    }
}
