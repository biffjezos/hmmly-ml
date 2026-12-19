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
}

impl Blocking {
    /// The sizes `matmul_f32` uses.
    pub(crate) const PRODUCTION: Self = Self::new(128, 256);

    /// Block sizes; `mc` must be a non-zero multiple of `MR` and `kc` non-zero
    /// (checked when a constant is built, so a wrong one does not compile).
    pub(crate) const fn new(mc: usize, kc: usize) -> Self {
        assert!(mc > 0 && mc.is_multiple_of(MR) && kc > 0);
        Self { mc, kc }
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
    a: &[f32],
    a_op: Transpose,
    b: &[f32],
    b_op: Transpose,
    shape: MatmulShape,
    blocking: Blocking,
    out: &mut [f32],
) -> Result<(), OpError> {
    let Blocking {
        mc: row_block,
        kc: k_block,
    } = blocking;
    if shape.rows == 0 || shape.cols == 0 || shape.inner == 0 {
        return Ok(());
    }
    if shape.rows < MR {
        return skinny(a, a_op, b, b_op, shape, out);
    }
    // Packing buffers sized for the largest block this product uses.
    let k_max = k_block.min(shape.inner);
    let rows_max = row_block.min(shape.rows).next_multiple_of(MR);
    let mut a_pack = zeroed_f32(rows_max * k_max)?;
    let mut b_pack = zeroed_f32(k_max * NR)?;
    for k0 in (0..shape.inner).step_by(k_block) {
        let kc = k_block.min(shape.inner - k0);
        for r0 in (0..shape.rows).step_by(row_block) {
            let mc = row_block.min(shape.rows - r0);
            pack_a(a, a_op, shape, (r0, mc), (k0, kc), &mut a_pack);
            for c0 in (0..shape.cols).step_by(NR) {
                let nc = NR.min(shape.cols - c0);
                pack_b(b, b_op, shape, (k0, kc), (c0, nc), &mut b_pack);
                for i0 in (0..mc).step_by(MR) {
                    let mr = MR.min(mc - i0);
                    let panel = &a_pack[i0 * kc..(i0 + MR) * kc];
                    let at = Tile {
                        row: r0 + i0,
                        col: c0,
                        mr,
                        nr: nc,
                    };
                    micro(panel, &b_pack[..kc * NR], at, shape.cols, out);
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

/// Pack `nc` columns of `B` over `kc` values of `k`, `k`-major:
/// `pack[k * NR + c]`. Columns past `nc` are zero.
fn pack_b(
    b: &[f32],
    op: Transpose,
    shape: MatmulShape,
    (k0, kc): (usize, usize),
    (c0, nc): (usize, usize),
    pack: &mut [f32],
) {
    for (k, lane) in pack.chunks_exact_mut(NR).take(kc).enumerate() {
        for (c, slot) in lane.iter_mut().enumerate() {
            *slot = if c < nc {
                b_at(b, op, shape, k0 + k, c0 + c)
            } else {
                0.0
            };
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
    for (a_lane, b_lane) in a_lanes.iter().zip(b_lanes) {
        for (line, &a_value) in acc.iter_mut().zip(a_lane) {
            for (sum, &b_value) in line.iter_mut().zip(b_lane) {
                *sum += a_value * b_value;
            }
        }
    }
    for (r, line) in acc.iter().enumerate().take(at.mr) {
        let from = (at.row + r) * ld + at.col;
        out[from..from + at.nr].copy_from_slice(&line[..at.nr]);
    }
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
