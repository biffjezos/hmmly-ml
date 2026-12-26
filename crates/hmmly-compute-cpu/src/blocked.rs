//! The blocked kernel behind `matmul_f32`.
//!
//! Every output element is still one accumulator summed over `inner` in
//! ascending order, so the result is bit-identical to the plain triple loop
//! (kept in the tests as the oracle). The speed comes only from the order of
//! the *other* two loops and from packing: tiles of `MR x NR` outputs stay in
//! registers while `k` runs, operands are packed so the inner loops read
//! contiguous memory, and the lanes of a vector run across output columns,
//! never across `k`. No fused multiply-add and no second accumulator.
//!
//! The block sizes are a parameter ([`Blocking`]): `matmul_f32` passes
//! [`Blocking::PRODUCTION`], and the tests run both the production values
//! (on shapes that cross both borders) and a small blocking that crosses the
//! borders cheaply, also under Miri.
//!
//! Large products run on several threads ([`Threads`]). The output rows are
//! cut into bands; each band is computed by exactly one thread with the same
//! per-element order of operations (one accumulator, `inner` ascending), and
//! no two threads touch the same output element or share a partial sum. So
//! the result is bit-identical for every thread count, and a thread that
//! cannot be started only means fewer workers share the same bands.

use std::ops::Range;
use std::sync::{Mutex, PoisonError};

use crate::{MatmulShape, OpError, Transpose, zeroed_f32};

/// Rows of the register tile.
const MR: usize = 4;
/// Columns of the register tile; the lanes of the inner loop.
const NR: usize = 8;
/// The block sizes of a product.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Blocking {
    /// Rows of `A` packed at once; a multiple of `MR`.
    mc: usize,
    /// Length of `inner` handled per pass; the output is accumulated across
    /// passes in ascending order.
    kc: usize,
    /// Columns of `B` packed at once; a multiple of `NR`.
    nc: usize,
}

impl Blocking {
    /// The sizes `matmul_f32` uses.
    pub(crate) const PRODUCTION: Self = Self::new(128, 256, 512);

    /// Block sizes; `mc` and `nc` must be non-zero multiples of `MR` and `NR`
    /// and `kc` non-zero (checked when a constant is built, so a wrong one
    /// does not compile).
    pub(crate) const fn new(mc: usize, kc: usize, nc: usize) -> Self {
        assert!(mc > 0 && mc.is_multiple_of(MR) && kc > 0);
        assert!(nc > 0 && nc.is_multiple_of(NR));
        Self { mc, kc, nc }
    }
}

/// The two operands of a product and its shape.
#[derive(Clone, Copy)]
pub(crate) struct Operands<'a> {
    pub(crate) a: &'a [f32],
    pub(crate) a_op: Transpose,
    pub(crate) b: &'a [f32],
    pub(crate) b_op: Transpose,
    pub(crate) shape: MatmulShape,
}

/// How a product is cut up and run.
#[derive(Clone, Copy)]
pub(crate) struct Tuning {
    pub(crate) blocking: Blocking,
    pub(crate) threads: Threads,
}

/// How many threads a product may use.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Threads {
    /// The most threads, including the calling one.
    max: usize,
    /// Multiply-adds one extra thread must be worth before it is used.
    per_thread_work: usize,
}

impl Threads {
    /// One thread, whatever the size.
    #[cfg(any(test, target_arch = "wasm32"))]
    pub(crate) const SINGLE: Self = Self::new(1, usize::MAX);

    /// Up to `max` threads, one more for each `per_thread_work` multiply-adds
    /// (both non-zero, checked when a constant is built).
    pub(crate) const fn new(max: usize, per_thread_work: usize) -> Self {
        assert!(max > 0 && per_thread_work > 0);
        Self {
            max,
            per_thread_work,
        }
    }

    /// What `matmul_f32` uses: the machine's parallelism, and a thread only
    /// for each million multiply-adds, so small products stay on the calling
    /// thread. One thread on `wasm32`, which has no threads to start.
    pub(crate) fn production() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
            Self::new(cores, 1 << 20)
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::SINGLE
        }
    }

    /// Threads for a product of `shape`: at least one, and never more than
    /// there are tile rows to share.
    pub(crate) fn for_product(self, shape: MatmulShape) -> usize {
        let work = shape
            .rows
            .saturating_mul(shape.inner)
            .saturating_mul(shape.cols);
        (work / self.per_thread_work)
            .clamp(1, self.max)
            .min(shape.rows.div_ceil(MR))
    }
}

/// Element `(row, k)` of `op(a)`; `rows` and `inner` are the product's shape.
fn a_at(a: &[f32], op: Transpose, shape: MatmulShape, row: usize, k: usize) -> f32 {
    match op {
        Transpose::No => a[row * shape.inner + k],
        Transpose::Yes => a[k * shape.rows + row],
    }
}

/// Element `(k, col)` of `op(b)`.
fn b_at(b: &[f32], op: Transpose, shape: MatmulShape, k: usize, col: usize) -> f32 {
    match op {
        Transpose::No => b[k * shape.cols + col],
        Transpose::Yes => b[col * shape.inner + k],
    }
}

/// `out += op(a) * op(b)` for an `out` of zeros, `out` being `rows x cols`.
/// The caller has checked every length.
pub(crate) fn multiply(
    operands: Operands<'_>,
    tuning: Tuning,
    out: &mut [f32],
) -> Result<(), OpError> {
    let Operands {
        a,
        a_op,
        b,
        b_op,
        shape,
    } = operands;
    let Tuning { blocking, threads } = tuning;
    if shape.rows == 0 || shape.cols == 0 || shape.inner == 0 {
        return Ok(());
    }
    if shape.rows < MR {
        return skinny(a, a_op, b, b_op, shape, out);
    }
    let count = threads.for_product(shape);
    if count == 1 {
        return band(operands, blocking, 0..shape.rows, out);
    }
    let band_rows = shape.rows.div_ceil(count).next_multiple_of(MR);
    let jobs: Vec<(Range<usize>, &mut [f32])> = out
        .chunks_mut(band_rows * shape.cols)
        .enumerate()
        .map(|(index, chunk)| {
            let start = index * band_rows;
            (start..(start + band_rows).min(shape.rows), chunk)
        })
        .collect();
    let queue = Mutex::new(jobs);
    // Every worker takes bands until none are left; which worker runs which
    // band changes nothing in the result.
    let work = || -> Result<(), OpError> {
        loop {
            let job = queue.lock().unwrap_or_else(PoisonError::into_inner).pop();
            let Some((rows, chunk)) = job else {
                return Ok(());
            };
            band(operands, blocking, rows, chunk)?;
        }
    };
    std::thread::scope(|scope| {
        let helpers: Vec<_> = (1..count)
            .filter_map(|_| std::thread::Builder::new().spawn_scoped(scope, work).ok())
            .collect();
        let mut result = work();
        for helper in helpers {
            match helper.join() {
                Ok(done) => result = result.and(done),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        result
    })
}

/// The output rows `rows` of the product; `out` holds exactly those rows
/// (`rows.len() x cols`).
fn band(
    operands: Operands<'_>,
    blocking: Blocking,
    rows: Range<usize>,
    out: &mut [f32],
) -> Result<(), OpError> {
    let Operands {
        a,
        a_op,
        b,
        b_op,
        shape,
    } = operands;
    let Blocking {
        mc: row_block,
        kc: k_block,
        nc: col_block,
    } = blocking;
    let band_rows = rows.len();
    // Packing buffers sized for the largest block this band uses.
    let k_max = k_block.min(shape.inner);
    let rows_max = row_block.min(band_rows).next_multiple_of(MR);
    let mut a_pack = zeroed_f32(rows_max * k_max)?;
    let cols_max = col_block.min(shape.cols).next_multiple_of(NR);
    let mut b_pack = zeroed_f32(k_max * cols_max)?;
    for k0 in (0..shape.inner).step_by(k_block) {
        let kc = k_block.min(shape.inner - k0);
        for r0 in (0..band_rows).step_by(row_block) {
            let mc = row_block.min(band_rows - r0);
            pack_a(a, a_op, shape, (rows.start + r0, mc), (k0, kc), &mut a_pack);
            for first in (0..shape.cols).step_by(col_block) {
                let width = col_block.min(shape.cols - first);
                pack_b(b, b_op, shape, (k0, kc), (first, width), &mut b_pack);
                for (packed, c0) in b_pack
                    .chunks_exact(kc * NR)
                    .zip((first..first + width).step_by(NR))
                {
                    let nc = NR.min(shape.cols - c0);
                    for i0 in (0..mc).step_by(MR) {
                        let mr = MR.min(mc - i0);
                        let panel = &a_pack[i0 * kc..(i0 + MR) * kc];
                        let at = Tile {
                            row: r0 + i0,
                            col: c0,
                            mr,
                            nr: nc,
                        };
                        micro(panel, packed, at, shape.cols, out);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Pack `mc` rows of `A` over `kc` values of `k` as panels of `MR` rows,
/// `k`-major inside a panel: `pack[panel * MR * kc + k * MR + r]`. Rows past
/// `mc` are zero; they never reach the output.
fn pack_a(
    a: &[f32],
    op: Transpose,
    shape: MatmulShape,
    (r0, mc): (usize, usize),
    (k0, kc): (usize, usize),
    pack: &mut [f32],
) {
    for (panel, dst) in pack.chunks_exact_mut(MR * kc).enumerate() {
        let base = panel * MR;
        if base >= mc {
            break;
        }
        for (k, lane) in dst.chunks_exact_mut(MR).enumerate() {
            for (r, slot) in lane.iter_mut().enumerate() {
                *slot = if base + r < mc {
                    a_at(a, op, shape, r0 + base + r, k0 + k)
                } else {
                    0.0
                };
            }
        }
    }
}

/// Pack `width` columns of `B` from `first` over `kc` values of `k` as panels
/// of `NR` columns, `k`-major inside a panel:
/// `pack[panel * kc * NR + k * NR + c]`. Columns past `width` are zero.
///
/// `B` is read a row at a time: going down a column first would touch a page
/// per value of `k` for a wide matrix.
fn pack_b(
    b: &[f32],
    op: Transpose,
    shape: MatmulShape,
    (k0, kc): (usize, usize),
    (first, width): (usize, usize),
    pack: &mut [f32],
) {
    let panels = width.div_ceil(NR);
    for k in 0..kc {
        for panel in 0..panels {
            let c0 = panel * NR;
            let n = NR.min(width - c0);
            let lane = &mut pack[panel * kc * NR + k * NR..][..NR];
            match op {
                Transpose::No => {
                    lane[..n].copy_from_slice(&b[(k0 + k) * shape.cols + first + c0..][..n]);
                }
                Transpose::Yes => {
                    for (c, slot) in lane[..n].iter_mut().enumerate() {
                        *slot = b_at(b, op, shape, k0 + k, first + c0 + c);
                    }
                }
            }
            lane[n..].fill(0.0);
        }
    }
}

/// Where a register tile sits in the output and how much of it is real.
#[derive(Clone, Copy)]
struct Tile {
    row: usize,
    col: usize,
    mr: usize,
    nr: usize,
}

/// One `MR x NR` tile: load the partial sums, add the products for the packed
/// `k` range in ascending order, store them back.
fn micro(a_panel: &[f32], b_panel: &[f32], at: Tile, ld: usize, out: &mut [f32]) {
    let mut acc = [[0.0f32; NR]; MR];
    for (r, line) in acc.iter_mut().enumerate().take(at.mr) {
        let from = (at.row + r) * ld + at.col;
        line[..at.nr].copy_from_slice(&out[from..from + at.nr]);
    }
    let (a_lanes, _) = a_panel.as_chunks::<MR>();
    let (b_lanes, _) = b_panel.as_chunks::<NR>();
    acc = add_products(acc, a_lanes, b_lanes);
    for (r, line) in acc.iter().enumerate().take(at.mr) {
        let from = (at.row + r) * ld + at.col;
        out[from..from + at.nr].copy_from_slice(&line[..at.nr]);
    }
}

/// The tile's sums plus the products of the packed lanes. The sums are passed
/// and returned by value, so that they stay in registers.
#[inline(never)]
fn add_products(
    mut acc: [[f32; NR]; MR],
    a_lanes: &[[f32; MR]],
    b_lanes: &[[f32; NR]],
) -> [[f32; NR]; MR] {
    for (a, b) in a_lanes.iter().zip(b_lanes) {
        for r in 0..MR {
            for c in 0..NR {
                acc[r][c] += a[r] * b[c];
            }
        }
    }
    acc
}

/// Fewer than `MR` rows (the decode step has one): nothing to reuse `B`
/// across, so no packing. Each row of the result is built from the gathered
/// row of `A`.
fn skinny(
    a: &[f32],
    a_op: Transpose,
    b: &[f32],
    b_op: Transpose,
    shape: MatmulShape,
    out: &mut [f32],
) -> Result<(), OpError> {
    let MatmulShape { rows, inner, cols } = shape;
    let mut a_row = zeroed_f32(inner)?;
    for (row, out_row) in out.chunks_exact_mut(cols).enumerate().take(rows) {
        for (k, slot) in a_row.iter_mut().enumerate() {
            *slot = a_at(a, a_op, shape, row, k);
        }
        match b_op {
            // `b` row `k` is contiguous over the columns: the lanes run there.
            Transpose::No => {
                for (&a_value, b_row) in a_row.iter().zip(b.chunks_exact(cols)) {
                    for (sum, &b_value) in out_row.iter_mut().zip(b_row) {
                        *sum += a_value * b_value;
                    }
                }
            }
            // `b` row `col` is contiguous over `k`: `NR` columns at a time, each
            // with its own accumulator and its own ascending `k`.
            Transpose::Yes => {
                for (out_cols, b_cols) in out_row.chunks_mut(NR).zip(b.chunks(NR * inner)) {
                    let mut acc = [0.0f32; NR];
                    if out_cols.len() == NR {
                        let streams: [&[f32]; NR] =
                            std::array::from_fn(|c| &b_cols[c * inner..(c + 1) * inner]);
                        for (k, &a_value) in a_row.iter().enumerate() {
                            for (sum, stream) in acc.iter_mut().zip(&streams) {
                                *sum += a_value * stream[k];
                            }
                        }
                    } else {
                        for (sum, b_col) in acc.iter_mut().zip(b_cols.chunks_exact(inner)) {
                            for (&a_value, &b_value) in a_row.iter().zip(b_col) {
                                *sum += a_value * b_value;
                            }
                        }
                    }
                    out_cols.copy_from_slice(&acc[..out_cols.len()]);
                }
            }
        }
    }
    Ok(())
}
