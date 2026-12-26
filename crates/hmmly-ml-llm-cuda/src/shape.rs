//! The launch sizes of this crate's kernels, checked before anything runs.
//! Each function refuses buffers too short for every element the kernel of
//! the same name indexes, and sizes that do not fit its `int`s.

use hmmly_compute_cuda::Grid;
use hmmly_ml_cuda::shape::{BadShape, holds, int, per_element};

// The widest attention head the kernels hold per lane, the same for every
// GPU: `hmmly_ml_llm::gpu` refuses a model past it.
use hmmly_ml_ops::wgsl::MAX_HEAD_DIM;

/// Lanes of a warp.
pub(crate) const WARP: usize = 32;

/// Threads of an attention block. Each warp works alone, so a smaller block
/// only finishes its slowest warp sooner.
const WARP_BLOCK: u32 = 128;

/// The product of `factors`, which a buffer of `len` must hold and a kernel
/// must count in an `int`.
fn counted(len: usize, factors: &[usize]) -> Result<usize, BadShape> {
    let needed = holds(len, factors)?;
    int(needed)?;
    Ok(needed)
}

/// `rows` ids into a table of `[vocab, hidden]`, `[rows, hidden]` on the other
/// side. The grid is one thread per value of the rows.
pub(crate) fn lookup(
    [table, ids, values]: [usize; 3],
    rows: usize,
    vocab: usize,
    hidden: usize,
) -> Result<(Grid, [i32; 3]), BadShape> {
    counted(table, &[vocab, hidden])?;
    holds(ids, &[rows])?;
    let items = counted(values, &[rows, hidden])?;
    Ok((per_element(items)?, [int(rows)?, int(vocab)?, int(hidden)?]))
}

/// One thread per pair of `x[rows, heads, head_dim]`.
pub(crate) fn rope(
    len: usize,
    rows: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(Grid, [i32; 3]), BadShape> {
    if !head_dim.is_multiple_of(2) {
        return Err(BadShape("an odd head dimension"));
    }
    let items = counted(len, &[rows, heads, head_dim])?;
    let grid = per_element(items / 2)?;
    Ok((grid, [int(rows)?, int(heads)?, int(head_dim)?]))
}

/// The buffers of one attention: `rows` positions, each seeing the `band`
/// before and including it.
#[derive(Clone, Copy)]
pub(crate) struct Attention {
    pub(crate) rows: usize,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) band: usize,
}

impl Attention {
    /// The values of `[rows, heads, head_dim]`, of `[rows, kv_heads,
    /// head_dim]` and of `[heads, rows, band]`.
    fn counts(self) -> Result<[usize; 3], BadShape> {
        let Self {
            rows,
            heads,
            kv_heads,
            head_dim,
            band,
        } = self;
        if head_dim > MAX_HEAD_DIM {
            return Err(BadShape("a head is too wide"));
        }
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(BadShape("the heads do not group"));
        }
        let all = |factors: &[usize]| counted(usize::MAX, factors);
        Ok([
            all(&[rows, heads, head_dim])?,
            all(&[rows, kv_heads, head_dim])?,
            all(&[heads, rows, band])?,
        ])
    }

    /// The kernel's `[rows, heads, kv_heads, head_dim, band]`.
    fn args(self) -> Result<[i32; 5], BadShape> {
        Ok([
            int(self.rows)?,
            int(self.heads)?,
            int(self.kv_heads)?,
            int(self.head_dim)?,
            int(self.band)?,
        ])
    }

    /// A warp per row and `heads`.
    fn warps(self, heads: usize) -> Result<Grid, BadShape> {
        let threads = counted(usize::MAX, &[self.rows, heads, WARP])?;
        let blocks = threads.div_ceil(WARP_BLOCK as usize);
        Ok(Grid {
            grid: (
                u32::try_from(blocks).map_err(|_| BadShape("a size is too large"))?,
                1,
                1,
            ),
            block: (WARP_BLOCK, 1, 1),
        })
    }

    /// `q`, `k`, `v`, the output and the table.
    pub(crate) fn forward(self, lens: [usize; 5]) -> Result<(Grid, [i32; 5]), BadShape> {
        let [wide, narrow, table] = self.counts()?;
        covers(lens, [wide, narrow, narrow, wide, table])?;
        Ok((self.warps(self.heads)?, self.args()?))
    }

    /// The output's gradient, `q`, `k`, `v`, the table, the queries' gradient
    /// and one value per head and row.
    pub(crate) fn backward_rows(self, lens: [usize; 7]) -> Result<(Grid, [i32; 5]), BadShape> {
        let [wide, narrow, table] = self.counts()?;
        let per_row = counted(usize::MAX, &[self.heads, self.rows])?;
        covers(lens, [wide, wide, narrow, narrow, table, wide, per_row])?;
        Ok((self.warps(self.heads)?, self.args()?))
    }

    /// The output's gradient, `q`, `v`, the table, the rows pass' values and
    /// the gradients of keys and values.
    pub(crate) fn backward_keys(self, lens: [usize; 7]) -> Result<(Grid, [i32; 5]), BadShape> {
        let [wide, narrow, table] = self.counts()?;
        let per_row = counted(usize::MAX, &[self.heads, self.rows])?;
        covers(lens, [wide, wide, narrow, table, per_row, narrow, narrow])?;
        Ok((self.warps(self.kv_heads)?, self.args()?))
    }
}

/// Refuses any buffer shorter than what is read or written of it.
fn covers<const N: usize>(lens: [usize; N], needed: [usize; N]) -> Result<(), BadShape> {
    for (len, needed) in lens.into_iter().zip(needed) {
        holds(len, &[needed])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHORT: BadShape = BadShape("a buffer is too short");

    const SHAPE: Attention = Attention {
        rows: 3,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        band: 2,
    };

    #[test]
    fn every_buffer_of_an_attention_is_checked() {
        let (wide, narrow, table, per_row) = (96, 48, 24, 12);
        let forward = [wide, narrow, narrow, wide, table];
        let (grid, args) = SHAPE.forward(forward).unwrap();
        assert_eq!((grid.grid, args), ((3, 1, 1), [3, 4, 2, 8, 2]));
        let rows = [wide, wide, narrow, narrow, table, wide, per_row];
        let keys = [wide, wide, narrow, table, per_row, narrow, narrow];
        assert!(SHAPE.backward_rows(rows).is_ok());
        assert_eq!(SHAPE.backward_keys(keys).unwrap().0.grid, (2, 1, 1));
        for at in 0..5 {
            let mut lens = forward;
            lens[at] -= 1;
            assert_eq!(SHAPE.forward(lens), Err(SHORT));
        }
        for at in 0..7 {
            let mut lens = rows;
            lens[at] -= 1;
            assert_eq!(SHAPE.backward_rows(lens), Err(SHORT));
            let mut lens = keys;
            lens[at] -= 1;
            assert_eq!(SHAPE.backward_keys(lens), Err(SHORT));
        }
    }

    #[test]
    fn a_head_too_wide_or_ungrouped_is_refused() {
        let wide = Attention {
            head_dim: 258,
            ..SHAPE
        };
        assert!(wide.forward([usize::MAX; 5]).is_err());
        let ungrouped = Attention {
            kv_heads: 3,
            ..SHAPE
        };
        assert!(ungrouped.forward([usize::MAX; 5]).is_err());
    }

    #[test]
    fn lookups_and_rotations_are_checked() {
        assert!(lookup([20, 3, 15], 3, 4, 5).is_ok());
        assert_eq!(lookup([19, 3, 15], 3, 4, 5), Err(SHORT));
        assert_eq!(lookup([20, 2, 15], 3, 4, 5), Err(SHORT));
        assert_eq!(lookup([20, 3, 14], 3, 4, 5), Err(SHORT));
        assert!(rope(24, 3, 2, 4).is_ok());
        assert_eq!(rope(23, 3, 2, 4), Err(SHORT));
        assert!(rope(18, 3, 2, 3).is_err());
    }
}
