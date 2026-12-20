//! Explicit CPU backend.
//!
//! CPU is never selected silently: a caller must construct a [`CpuDevice`]
//! deliberately. It is the reference that GPU kernels are checked against and
//! the device for user-chosen CPU inference.

mod blocked;
mod matvec;

pub use matvec::{MatvecShape, matvec_t_f32};

use hmmly_compute::{ComputeBackend, ComputeDevice, DType, DeviceInfo};

/// Errors from the reference operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpError {
    /// A slice length does not match the given shape.
    ShapeMismatch,
    /// A shape product overflows `usize`.
    Overflow,
    /// The output buffer could not be allocated.
    Allocation,
}

impl std::fmt::Display for OpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ShapeMismatch => write!(f, "slice length does not match shape"),
            Self::Overflow => write!(f, "shape product overflows"),
            Self::Allocation => write!(f, "output buffer allocation failed"),
        }
    }
}

impl std::error::Error for OpError {}

/// The CPU as an explicitly chosen compute device.
#[derive(Debug, Clone)]
pub struct CpuDevice {
    info: DeviceInfo,
}

impl CpuDevice {
    /// Create the CPU device. Memory is reported as unknown, so a runtime
    /// requirement with a minimum memory cannot be satisfied by this device.
    #[must_use]
    pub fn new() -> Self {
        Self {
            info: DeviceInfo {
                backend: ComputeBackend::Cpu,
                ordinal: 0,
                name: "cpu".to_string(),
                total_memory_bytes: None,
            },
        }
    }
}

impl Default for CpuDevice {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputeDevice for CpuDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn dtypes(&self) -> &[DType] {
        &[DType::F32]
    }
}

/// An empty `f32` vector with room for exactly `len` elements, or
/// [`OpError::Allocation`] if that memory cannot be had. The one fallible
/// allocation helper of the workspace: callers that need `len` zeros use
/// [`zeroed_f32`].
///
/// # Errors
/// [`OpError::Allocation`] if the capacity cannot be reserved.
pub fn reserve_f32(len: usize) -> Result<Vec<f32>, OpError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| OpError::Allocation)?;
    Ok(v)
}

/// `len` zeros as an `f32` vector, or [`OpError::Allocation`]. Built on
/// [`reserve_f32`].
///
/// # Errors
/// [`OpError::Allocation`] if the buffer cannot be allocated.
pub fn zeroed_f32(len: usize) -> Result<Vec<f32>, OpError> {
    let mut v = reserve_f32(len)?;
    v.resize(len, 0.0);
    Ok(v)
}

/// Whether a matrix operand is used as stored or transposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transpose {
    /// Use the matrix as stored.
    No,
    /// Use the transpose of the stored matrix.
    Yes,
}

/// The shape of a product `C[rows, cols] = A[rows, inner] * B[inner, cols]`,
/// as the product sees its operands (after any transpose).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulShape {
    /// Rows of `A` and of the result.
    pub rows: usize,
    /// Columns of `A` and rows of `B`: the length of every dot product.
    pub inner: usize,
    /// Columns of `B` and of the result.
    pub cols: usize,
}

/// Reference row-major matrix product `C = op(a) * op(b)` where `op` is the
/// identity or the transpose, chosen per operand. This is the only matrix
/// product in the workspace, apart from the one-row decode step
/// [`matvec_t_f32`], which says in its own docs how its sums differ.
///
/// With `shape` = `rows x inner x cols`, `a` is stored row-major as
/// `rows x inner` for [`Transpose::No`] and as `inner x rows` for
/// [`Transpose::Yes`]; `b` is stored as `inner x cols` for `No` and as
/// `cols x inner` for `Yes`. The result is `rows x cols`.
///
/// Every output element is the sum over `inner` in ascending order with one
/// accumulator, whatever the transpose flags, so the four flag combinations
/// give bit-identical results for the same logical operands. The kernel is
/// blocked and packed (register tiles, vector lanes across output columns,
/// never across `inner`), which changes the speed and not one bit of the
/// result. Products of about a million multiply-adds or more also run on
/// several threads (up to the machine's parallelism, none on `wasm32`):
/// each output row belongs to exactly one thread, which does the same
/// operations in the same order, so the result is bit-identical for every
/// thread count. A thread that cannot be started only means fewer workers.
///
/// # Errors
/// [`OpError::ShapeMismatch`] if a slice does not match its shape;
/// [`OpError::Overflow`] if a shape product overflows;
/// [`OpError::Allocation`] if the output buffer cannot be allocated.
pub fn matmul_f32(
    a: &[f32],
    a_op: Transpose,
    b: &[f32],
    b_op: Transpose,
    shape: MatmulShape,
) -> Result<Vec<f32>, OpError> {
    let MatmulShape { rows, inner, cols } = shape;
    let a_len = rows.checked_mul(inner).ok_or(OpError::Overflow)?;
    let b_len = inner.checked_mul(cols).ok_or(OpError::Overflow)?;
    let out_len = rows.checked_mul(cols).ok_or(OpError::Overflow)?;
    if a.len() != a_len || b.len() != b_len {
        return Err(OpError::ShapeMismatch);
    }
    let mut out = zeroed_f32(out_len)?;
    blocked::multiply(
        blocked::Operands {
            a,
            a_op,
            b,
            b_op,
            shape,
        },
        blocked::Tuning {
            blocking: blocked::Blocking::PRODUCTION,
            threads: blocked::Threads::production(),
        },
        &mut out,
    )?;
    Ok(out)
}

/// Reference element-wise addition.
///
/// # Errors
/// [`OpError::ShapeMismatch`] if the slices differ in length.
pub fn add_f32(lhs: &[f32], rhs: &[f32]) -> Result<Vec<f32>, OpError> {
    if lhs.len() != rhs.len() {
        return Err(OpError::ShapeMismatch);
    }
    Ok(lhs.iter().zip(rhs).map(|(x, y)| x + y).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_is_explicit_cpu_with_f32() {
        let d = CpuDevice::new();
        assert_eq!(d.info().backend, ComputeBackend::Cpu);
        assert_eq!(d.dtypes(), &[DType::F32]);
        assert!(d.info().total_memory_bytes.is_none());
    }

    const fn shape(rows: usize, inner: usize, cols: usize) -> MatmulShape {
        MatmulShape { rows, inner, cols }
    }

    fn transposed(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut t = Vec::new();
        for c in 0..cols {
            for r in 0..rows {
                t.push(m[r * cols + c]);
            }
        }
        t
    }

    #[test]
    fn matmul_known_result() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]; // 3x2
        assert_eq!(
            matmul_f32(&a, Transpose::No, &b, Transpose::No, shape(2, 3, 2)).unwrap(),
            vec![58.0, 64.0, 139.0, 154.0]
        );
    }

    #[test]
    fn all_four_flag_combinations_agree_bit_for_bit() {
        let (rows, inner, cols) = (3, 5, 4);
        let a: Vec<f32> = (0..rows * inner)
            .map(|i| f32::from(u8::try_from(i).unwrap()) * 0.37 - 2.0)
            .collect();
        let b: Vec<f32> = (0..inner * cols)
            .map(|i| 1.5 - f32::from(u8::try_from(i).unwrap()) * 0.21)
            .collect();
        let a_t = transposed(&a, rows, inner);
        let b_t = transposed(&b, inner, cols);
        let s = shape(rows, inner, cols);
        let nn = matmul_f32(&a, Transpose::No, &b, Transpose::No, s).unwrap();
        let nt = matmul_f32(&a, Transpose::No, &b_t, Transpose::Yes, s).unwrap();
        let tn = matmul_f32(&a_t, Transpose::Yes, &b, Transpose::No, s).unwrap();
        let tt = matmul_f32(&a_t, Transpose::Yes, &b_t, Transpose::Yes, s).unwrap();
        assert_eq!(nn.len(), rows * cols);
        assert_eq!(nn, nt);
        assert_eq!(nn, tn);
        assert_eq!(nn, tt);
    }

    #[test]
    fn transposed_operands_use_their_stored_layout() {
        // A stored 3x2 used as its 2x3 transpose; B stored 2x3 used as 3x2.
        let a_stored = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        let b_stored = [7.0, 9.0, 11.0, 8.0, 10.0, 12.0];
        assert_eq!(
            matmul_f32(
                &a_stored,
                Transpose::Yes,
                &b_stored,
                Transpose::Yes,
                shape(2, 3, 2)
            )
            .unwrap(),
            vec![58.0, 64.0, 139.0, 154.0]
        );
    }

    #[test]
    fn matmul_rejects_bad_shapes_and_overflow() {
        for (ta, tb) in [
            (Transpose::No, Transpose::No),
            (Transpose::No, Transpose::Yes),
            (Transpose::Yes, Transpose::No),
            (Transpose::Yes, Transpose::Yes),
        ] {
            assert_eq!(
                matmul_f32(&[1.0], ta, &[1.0, 2.0], tb, shape(1, 1, 1)),
                Err(OpError::ShapeMismatch)
            );
            assert_eq!(
                matmul_f32(&[], ta, &[], tb, shape(usize::MAX, 2, 1)),
                Err(OpError::Overflow)
            );
        }
    }

    #[test]
    fn matmul_huge_empty_product_fails_instead_of_aborting() {
        // inner = 0: both inputs are empty, so the shape checks pass, but the
        // output would be 2^62 elements.
        let huge = 1_usize << 31;
        assert_eq!(
            matmul_f32(
                &[],
                Transpose::No,
                &[],
                Transpose::Yes,
                shape(huge, 0, huge)
            ),
            Err(OpError::Allocation)
        );
    }

    /// The plain triple loop the blocked kernel must equal bit for bit.
    fn reference(
        a: &[f32],
        a_op: Transpose,
        b: &[f32],
        b_op: Transpose,
        shape: MatmulShape,
    ) -> Vec<f32> {
        let MatmulShape { rows, inner, cols } = shape;
        let mut out = vec![0.0f32; rows * cols];
        for row in 0..rows {
            for k in 0..inner {
                let value = match a_op {
                    Transpose::No => a[row * inner + k],
                    Transpose::Yes => a[k * rows + row],
                };
                for col in 0..cols {
                    let b_value = match b_op {
                        Transpose::No => b[k * cols + col],
                        Transpose::Yes => b[col * inner + k],
                    };
                    out[row * cols + col] += value * b_value;
                }
            }
        }
        out
    }

    /// Values of mixed sign and magnitude, so a changed summation order shows
    /// up in the low bits.
    fn mixed(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = f32::from(u16::try_from(state >> 16).unwrap()) / 65_536.0 - 0.5;
                let scale = f32::from(u8::try_from((state >> 8) & 3).unwrap()) * 8.0 + 0.25;
                unit * scale
            })
            .collect()
    }

    /// Equal bit for bit; two NaNs count as equal (Miri varies NaN payloads).
    fn same_bits(want: &[f32], got: &[f32]) -> bool {
        want.len() == got.len()
            && want
                .iter()
                .zip(got)
                .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
    }

    /// Small block sizes so a few rows and values already cross the borders.
    const SMALL: blocked::Blocking = blocked::Blocking::new(8, 6);

    /// The blocked kernel with explicit block sizes and thread limits.
    fn product_with(
        (a, a_op): (&[f32], Transpose),
        (b, b_op): (&[f32], Transpose),
        shape: MatmulShape,
        blocking: blocked::Blocking,
        threads: blocked::Threads,
    ) -> Vec<f32> {
        let mut out = zeroed_f32(shape.rows * shape.cols).unwrap();
        let operands = blocked::Operands {
            a,
            a_op,
            b,
            b_op,
            shape,
        };
        blocked::multiply(operands, blocked::Tuning { blocking, threads }, &mut out).unwrap();
        out
    }

    /// The blocked kernel with explicit block sizes, on one thread.
    fn blocked_product(
        a: &[f32],
        a_op: Transpose,
        b: &[f32],
        b_op: Transpose,
        shape: MatmulShape,
        blocking: blocked::Blocking,
    ) -> Vec<f32> {
        product_with(
            (a, a_op),
            (b, b_op),
            shape,
            blocking,
            blocked::Threads::SINGLE,
        )
    }

    #[test]
    fn small_blocking_equals_the_plain_loop_bit_for_bit() {
        let ops = [Transpose::No, Transpose::Yes];
        // Rows below, at and above the register tile and the row block; inner
        // below, at and above the k block; columns around the lane count.
        // Miri runs a smaller grid of the same kinds of shapes: it is slow.
        let (all_rows, all_inner, all_cols): (&[usize], &[usize], &[usize]) = if cfg!(miri) {
            (&[1, 5, 9], &[7, 13], &[1, 9, 19])
        } else {
            (
                &[1, 2, 3, 4, 5, 8, 9, 17],
                &[1, 2, 5, 6, 7, 12, 13, 25],
                &[1, 3, 7, 8, 9, 16, 19],
            )
        };
        for &rows in all_rows {
            for &inner in all_inner {
                for &cols in all_cols {
                    let s = shape(rows, inner, cols);
                    let a = mixed(rows * inner, 1 + u32::try_from(rows * inner).unwrap());
                    let b = mixed(inner * cols, 7 + u32::try_from(inner * cols).unwrap());
                    for a_op in ops {
                        for b_op in ops {
                            let want = reference(&a, a_op, &b, b_op, s);
                            let got = blocked_product(&a, a_op, &b, b_op, s, SMALL);
                            assert!(
                                same_bits(&want, &got),
                                "{rows}x{inner}x{cols} {a_op:?} {b_op:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Several threads, down to one band of a single tile row each, give the
    /// plain loop's bits for every flag pair, including rows that do not fill
    /// the last tile and thread counts above the number of tile rows.
    #[test]
    fn threaded_products_equal_the_plain_loop_bit_for_bit() {
        let ops = [Transpose::No, Transpose::Yes];
        let (all_rows, all_inner, all_cols): (&[usize], &[usize], &[usize]) = if cfg!(miri) {
            (&[4, 9, 13], &[7], &[9])
        } else {
            (&[4, 5, 8, 9, 17, 33, 37], &[1, 7, 13], &[1, 9, 19])
        };
        for &rows in all_rows {
            for &inner in all_inner {
                for &cols in all_cols {
                    let s = shape(rows, inner, cols);
                    let a = mixed(rows * inner, 21 + u32::try_from(rows * inner).unwrap());
                    let b = mixed(inner * cols, 27 + u32::try_from(inner * cols).unwrap());
                    for a_op in ops {
                        for b_op in ops {
                            let want = reference(&a, a_op, &b, b_op, s);
                            for threads in [2, 3, 16] {
                                let limit = blocked::Threads::new(threads, 1);
                                let got = product_with((&a, a_op), (&b, b_op), s, SMALL, limit);
                                assert!(
                                    same_bits(&want, &got),
                                    "{rows}x{inner}x{cols} {a_op:?} {b_op:?} {threads} threads"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_thread_count_follows_the_work_and_the_tile_rows() {
        let limit = blocked::Threads::new(8, 1 << 20);
        // Below one thread's worth of work: the calling thread alone.
        assert_eq!(limit.for_product(shape(64, 64, 64)), 1);
        // 4 million multiply-adds are worth four threads.
        assert_eq!(limit.for_product(shape(256, 128, 128)), 4);
        // Never more than the limit, nor more than there are tile rows.
        assert_eq!(limit.for_product(shape(4096, 4096, 4096)), 8);
        assert_eq!(limit.for_product(shape(8, 1 << 20, 64)), 2);
        assert_eq!(
            blocked::Threads::SINGLE.for_product(shape(4096, 4096, 4096)),
            1
        );
    }

    /// The production block sizes (128 rows, 256 values of `inner`) on shapes
    /// that cross both borders, and on few rows with `inner` above 256. Not
    /// run under Miri (time); the small blocking above is.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn production_blocking_equals_the_plain_loop_bit_for_bit() {
        let ops = [Transpose::No, Transpose::Yes];
        for (rows, inner, cols) in [(130, 258, 9), (1, 300, 19), (3, 513, 8), (257, 7, 17)] {
            let s = shape(rows, inner, cols);
            let a = mixed(rows * inner, 11);
            let b = mixed(inner * cols, 12);
            for a_op in ops {
                for b_op in ops {
                    let want = reference(&a, a_op, &b, b_op, s);
                    let got = matmul_f32(&a, a_op, &b, b_op, s).unwrap();
                    assert!(
                        same_bits(&want, &got),
                        "{rows}x{inner}x{cols} {a_op:?} {b_op:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn blocked_kernel_keeps_non_finite_values_in_their_own_elements() {
        let (rows, inner, cols) = (5, 7, 9);
        let mut a = mixed(rows * inner, 3);
        let mut b = mixed(inner * cols, 4);
        a[inner + 2] = f32::INFINITY; // row 1
        b[3 * cols + 4] = f32::NAN; // k = 3, column 4
        let s = shape(rows, inner, cols);
        let want = reference(&a, Transpose::No, &b, Transpose::No, s);
        let got = blocked_product(&a, Transpose::No, &b, Transpose::No, s, SMALL);
        assert!(same_bits(&want, &got));
        // Only the element that sees the NaN in column 4 is NaN in row 0.
        assert!(got[4].is_nan());
        assert!(got[3].is_finite());
    }

    #[test]
    fn allocation_helpers_give_empty_capacity_and_zeros() {
        let empty = reserve_f32(5).unwrap();
        assert!(empty.is_empty() && empty.capacity() >= 5);
        assert_eq!(zeroed_f32(3).unwrap(), vec![0.0; 3]);
        assert_eq!(zeroed_f32(0).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn allocation_helpers_refuse_what_cannot_be_allocated() {
        assert_eq!(reserve_f32(usize::MAX), Err(OpError::Allocation));
        assert_eq!(zeroed_f32(usize::MAX), Err(OpError::Allocation));
    }

    #[test]
    fn add_checks_length() {
        assert_eq!(add_f32(&[1.0, 2.0], &[3.0, 4.0]).unwrap(), vec![4.0, 6.0]);
        assert_eq!(add_f32(&[1.0], &[]), Err(OpError::ShapeMismatch));
    }
}
