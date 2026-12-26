//! The launch sizes of the shared kernels, computed and checked before
//! anything runs. Each function refuses buffers too short for every element
//! the kernel of the same name indexes.

use hmmly_compute_cuda::Grid;

/// Threads of the one-dimensional blocks. A power of two: the kernels reduce
/// within a block by halving.
pub const BLOCK: u32 = 256;

/// The largest count a kernel holds in an `int`, with room for one block.
pub const MAX_INT: usize = (i32::MAX - 1024) as usize;

/// Why a launch is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BadShape(pub &'static str);

/// `value` as a kernel's `int`: not zero and not too large.
pub fn int(value: usize) -> Result<i32, BadShape> {
    if value == 0 || value > MAX_INT {
        return Err(BadShape("a size is zero or too large"));
    }
    i32::try_from(value).map_err(|_| BadShape("a size is too large"))
}

/// The product of `factors`, which a buffer of `len` must hold.
pub fn holds(len: usize, factors: &[usize]) -> Result<usize, BadShape> {
    let needed = factors
        .iter()
        .try_fold(1usize, |n, &f| n.checked_mul(f))
        .ok_or(BadShape("a size overflows"))?;
    if len < needed {
        return Err(BadShape("a buffer is too short"));
    }
    Ok(needed)
}

/// The blocks that cover `items`.
pub fn blocks(items: usize, per_block: u32) -> Result<u32, BadShape> {
    int(items)?;
    u32::try_from(items.div_ceil(per_block as usize)).map_err(|_| BadShape("a size is too large"))
}

/// `y[rows, cols] = x[rows, inner] * w[cols, inner]^T`, a block of [`BLOCK`]
/// threads per tile of `[rows, columns]`.
pub fn matmul(
    [x, w, y]: [usize; 3],
    rows: usize,
    inner: usize,
    cols: usize,
    [tile_rows, tile_cols]: [u32; 2],
) -> Result<(Grid, [i32; 3]), BadShape> {
    holds(x, &[rows, inner])?;
    holds(w, &[cols, inner])?;
    holds(y, &[rows, cols])?;
    let args = [int(rows)?, int(inner)?, int(cols)?];
    let grid = Grid {
        grid: (blocks(cols, tile_cols)?, blocks(rows, tile_rows)?, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, args))
}

/// One block per row.
pub fn rms_norm(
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

/// Widest block stretch of `squares`.
const STRETCH: u32 = 4096;

/// One block per row.
pub fn rms_norm_bwd(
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
pub fn sum_rows(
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
pub fn cross_entropy(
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
#[must_use]
pub fn partial_sums(len: usize) -> usize {
    len.div_ceil(STRETCH as usize)
}

/// One block per stretch of the input, one partial sum each.
pub fn squares([x, partial]: [usize; 2]) -> Result<(Grid, [i32; 2]), BadShape> {
    holds(partial, &[partial_sums(x)])?;
    let grid = Grid {
        grid: (blocks(x, STRETCH)?, 1, 1),
        block: (BLOCK, 1, 1),
    };
    Ok((grid, [int(x)?, int(STRETCH as usize)?]))
}

/// One thread per element, for `len` elements of every buffer.
pub fn elementwise(lens: &[usize], len: usize) -> Result<(Grid, i32), BadShape> {
    for &buffer in lens {
        holds(buffer, &[len])?;
    }
    Ok((per_element(len)?, int(len)?))
}

/// One thread per element of a grid of `items`.
pub fn per_element(items: usize) -> Result<Grid, BadShape> {
    Ok(Grid {
        grid: (blocks(items, BLOCK)?, 1, 1),
        block: (BLOCK, 1, 1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHORT: BadShape = BadShape("a buffer is too short");

    #[test]
    fn every_buffer_of_a_matrix_product_is_checked() {
        let (grid, args) = matmul([34, 51, 6], 2, 17, 3, [16, 16]).unwrap();
        assert_eq!((grid.grid, args), ((1, 1, 1), [2, 17, 3]));
        assert_eq!(matmul([33, 51, 6], 2, 17, 3, [16, 16]), Err(SHORT));
        assert_eq!(matmul([34, 50, 6], 2, 17, 3, [16, 16]), Err(SHORT));
        assert_eq!(matmul([34, 51, 5], 2, 17, 3, [16, 16]), Err(SHORT));
        assert!(matmul([usize::MAX; 3], usize::MAX, 2, 1, [16, 16]).is_err());
        assert!(matmul([1; 3], 0, 1, 1, [16, 16]).is_err());
        let (grid, _) = matmul([33 * 4, 40 * 4, 33 * 40], 33, 4, 40, [16, 16]).unwrap();
        assert_eq!(grid.grid, (3, 3, 1));
    }

    #[test]
    fn rows_elements_and_reductions_are_checked() {
        assert_eq!(rms_norm([8, 4, 8], 2, 4).unwrap().0.grid, (2, 1, 1));
        assert_eq!(rms_norm([8, 3, 8], 2, 4), Err(SHORT));
        assert_eq!(elementwise(&[257, 300], 257).unwrap().0.grid, (2, 1, 1));
        assert_eq!(elementwise(&[257, 256], 257), Err(SHORT));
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
}
