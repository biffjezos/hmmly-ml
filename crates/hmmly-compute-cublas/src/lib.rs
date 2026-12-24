//! cuBLAS matrix product as an optional kernel provider: fp32 factors (summed
//! in fp32 or, on tensor cores, in TF32), or fp16 and bf16 factors with an
//! fp32 result.
//!
//! [`OPTION_ID`] is the option id a benchmark result carries for this
//! provider. It is used only when stored results show it wins and matches the
//! reference; nothing here runs a benchmark or chooses for the caller.
//!
//! The library is loaded at run time. [`CublasGemm::new`] returns `Ok(None)`
//! when cuBLAS is not installed: the provider is then simply not offered. It
//! never falls back to another backend and never reports a missing library
//! as an error.
//!
//! cuBLAS picks its own algorithm, so its sums are not bit-identical to the
//! CPU reference or across cuBLAS versions and cards; it must pass the
//! benchmark's parity tolerance like any other option.
//!
//! This is the only crate in the workspace that is allowed `unsafe`: the
//! cuBLAS call is `unsafe` in `cudarc`. It is made from one function after
//! the safe code has checked every length, dimension and context.

use std::sync::Arc;

use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys::{
    cublasComputeType_t, cublasGemmAlgo_t, cublasGemmEx, cublasOperation_t, cudaDataType,
};
use cudarc::driver::{
    CudaContext, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut, DeviceSlice,
};
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::{CudaRuntime, guarded};

/// The types of a product's arguments, the CPU reference's own.
pub use hmmly_compute_cpu::{MatmulShape, Transpose};

/// The option id of this provider in benchmark results.
pub const OPTION_ID: &str = "cublas";

/// The two factors of a product, which share one number format. The half
/// formats are passed as their bit patterns.
#[derive(Debug)]
pub enum Factors<'a> {
    /// 32-bit floats.
    F32(CudaView<'a, f32>, CudaView<'a, f32>),
    /// 32-bit floats that the tensor cores round to TF32 (a 10-bit
    /// mantissa). Ampere and newer.
    Tf32(CudaView<'a, f32>, CudaView<'a, f32>),
    /// 16-bit floats. cuBLAS uses tensor cores from Volta.
    F16(CudaView<'a, u16>, CudaView<'a, u16>),
    /// bfloat16. Ampere and newer.
    Bf16(CudaView<'a, u16>, CudaView<'a, u16>),
}

/// A cuBLAS handle bound to one CUDA runtime's default stream.
pub struct CublasGemm {
    blas: CudaBlas,
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
}

/// `cuBLAS` arguments for a row-major product, all in cuBLAS's column-major
/// terms: `(op of first, op of second, m, n, k, ld of first, ld of second,
/// ld of result)`. The row-major `C = op(A) * op(B)` is computed as
/// `Cᵀ = op(B)ᵀ * op(A)ᵀ`, so `B` is the first operand.
#[derive(Debug, PartialEq, Eq)]
struct Call {
    first_op: Transpose,
    second_op: Transpose,
    m: i32,
    n: i32,
    k: i32,
    ld_first: i32,
    ld_second: i32,
    ld_out: i32,
}

fn to_c_int(value: usize) -> Result<i32, ComputeError> {
    i32::try_from(value).map_err(|_| {
        ComputeError::Unsupported("a matrix dimension exceeds cuBLAS's int range".into())
    })
}

/// Translates a row-major product into cuBLAS arguments. A row-major
/// `r x c` buffer is the column-major `c x r` matrix with leading dimension
/// `c`, so each operand keeps its own transpose flag and its leading
/// dimension is its stored width.
fn call_for(a_op: Transpose, b_op: Transpose, shape: MatmulShape) -> Result<Call, ComputeError> {
    let MatmulShape { rows, inner, cols } = shape;
    let width = |op: Transpose, plain: usize, transposed: usize| match op {
        Transpose::No => plain,
        Transpose::Yes => transposed,
    };
    Ok(Call {
        first_op: b_op,
        second_op: a_op,
        m: to_c_int(cols)?,
        n: to_c_int(rows)?,
        k: to_c_int(inner)?,
        ld_first: to_c_int(width(b_op, cols, inner))?,
        ld_second: to_c_int(width(a_op, inner, rows))?,
        ld_out: to_c_int(cols)?,
    })
}

/// Validates a product and returns the cuBLAS arguments: the whole set of
/// preconditions of the `unsafe` call except the context check, which needs
/// device buffers. Pure, so it runs under Miri.
///
/// Refused: any dimension of zero (zero never benchmarks, and a zero
/// leading dimension must not reach cuBLAS); a size product that overflows;
/// a buffer length that is not exactly its shape; a dimension beyond cuBLAS's
/// `int`. When this returns `Ok`, `m`, `n`, `k` and all three leading
/// dimensions are at least 1 and fit in `i32`.
fn plan(
    a_op: Transpose,
    b_op: Transpose,
    shape: MatmulShape,
    a_len: usize,
    b_len: usize,
    out_len: usize,
) -> Result<Call, ComputeError> {
    let MatmulShape { rows, inner, cols } = shape;
    if rows == 0 || inner == 0 || cols == 0 {
        return Err(ComputeError::Unsupported(
            "a matrix dimension is zero".into(),
        ));
    }
    let overflow = || ComputeError::Unsupported("a matrix size overflows".into());
    let a_need = rows.checked_mul(inner).ok_or_else(overflow)?;
    let b_need = inner.checked_mul(cols).ok_or_else(overflow)?;
    let out_need = rows.checked_mul(cols).ok_or_else(overflow)?;
    if a_len != a_need || b_len != b_need || out_len != out_need {
        return Err(ComputeError::Unsupported(
            "a matrix buffer does not match its shape".into(),
        ));
    }
    call_for(a_op, b_op, shape)
}

fn operation(op: Transpose) -> cublasOperation_t {
    match op {
        Transpose::No => cublasOperation_t::CUBLAS_OP_N,
        Transpose::Yes => cublasOperation_t::CUBLAS_OP_T,
    }
}

impl CublasGemm {
    /// Binds cuBLAS to `runtime`'s default stream. `Ok(None)` when creating
    /// the handle panics, which is what cudarc does when the cuBLAS library
    /// cannot be loaded (any panic during this step is treated the same
    /// way): the option is then not offered.
    pub fn new(runtime: &CudaRuntime) -> Result<Option<Self>, ComputeError> {
        let stream = runtime.default_stream();
        let Ok(created) = guarded("cuBLAS", || CudaBlas::new(stream.clone())) else {
            return Ok(None);
        };
        let blas = created.map_err(|error| ComputeError::Initialization(error.to_string()))?;
        Ok(Some(Self {
            blas,
            context: runtime.context().clone(),
            stream,
        }))
    }

    /// `out = op(a) * op(b)` in row-major f32 on the device, with the layout
    /// of [`hmmly_compute_cpu::matmul_f32`]. As [`Self::multiply`].
    pub fn matmul(
        &self,
        a: &CudaSlice<f32>,
        a_op: Transpose,
        b: &CudaSlice<f32>,
        b_op: Transpose,
        shape: MatmulShape,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), ComputeError> {
        let factors = Factors::F32(a.as_view(), b.as_view());
        self.multiply(factors, [a_op, b_op], shape, &mut out.as_view_mut())
    }

    /// `out = op(a) * op(b)`, row-major, with an f32 result. `out` is
    /// overwritten. A zero dimension, a size overflow, a buffer whose length
    /// is not exactly its shape, a dimension beyond `i32` and a buffer from
    /// another CUDA context are all refused before cuBLAS is called (see
    /// `plan`). A card without a format is refused by cuBLAS itself.
    pub fn multiply(
        &self,
        factors: Factors<'_>,
        [a_op, b_op]: [Transpose; 2],
        shape: MatmulShape,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), ComputeError> {
        use cublasComputeType_t::{CUBLAS_COMPUTE_32F as PLAIN, CUBLAS_COMPUTE_32F_FAST_TF32};
        use cudaDataType::{CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F};
        let ops = [a_op, b_op];
        match factors {
            Factors::F32(a, b) => self.gemm(CUDA_R_32F, PLAIN, [&a, &b], ops, shape, out),
            Factors::Tf32(a, b) => self.gemm(
                CUDA_R_32F,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                [&a, &b],
                ops,
                shape,
                out,
            ),
            Factors::F16(a, b) => self.gemm(CUDA_R_16F, PLAIN, [&a, &b], ops, shape, out),
            Factors::Bf16(a, b) => self.gemm(CUDA_R_16BF, PLAIN, [&a, &b], ops, shape, out),
        }
    }

    /// `format` must be the format of the elements of `a` and `b`: each
    /// caller is one arm of [`Self::multiply`], which pairs them.
    #[expect(
        unsafe_code,
        reason = "cuBLAS is unsafe to call; the arguments are checked by `plan` and here first"
    )]
    fn gemm<T>(
        &self,
        format: cudaDataType,
        compute: cublasComputeType_t,
        [a, b]: [&CudaView<'_, T>; 2],
        [a_op, b_op]: [Transpose; 2],
        shape: MatmulShape,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), ComputeError> {
        let call = plan(a_op, b_op, shape, a.len(), b.len(), out.len())?;
        for stream in [a.stream(), b.stream(), out.stream()] {
            if !Arc::ptr_eq(stream.context(), &self.context) {
                return Err(ComputeError::Unsupported(
                    "a matrix buffer belongs to another CUDA context".into(),
                ));
            }
        }
        self.context
            .bind_to_thread()
            .map_err(|error| ComputeError::Launch(error.to_string()))?;
        let (alpha, beta) = (1.0_f32, 0.0_f32);
        let (a_ptr, _a_read) = a.device_ptr(&self.stream);
        let (b_ptr, _b_read) = b.device_ptr(&self.stream);
        let (out_ptr, _out_write) = out.device_ptr_mut(&self.stream);
        // SAFETY: `plan` has checked that `a`, `b` and `out` hold exactly
        // rows*inner, inner*cols and rows*cols elements, and that m, n, k
        // and all three leading dimensions are at least 1 and fit in `i32`;
        // the loop above has checked that all three belong to this handle's
        // context. `format` is the type of the elements of `a` and `b`, so
        // with those leading dimensions cuBLAS reads and writes only inside
        // the three buffers. `out` is a distinct `&mut`, so it does not alias
        // `a` or `b`. `alpha` and `beta` are f32 host values that live for
        // the call, as both f32 compute types (plain and TF32) need; beta is 0,
        // so `out` is not read.
        let status = unsafe {
            cublasGemmEx(
                *self.blas.handle(),
                operation(call.first_op),
                operation(call.second_op),
                call.m,
                call.n,
                call.k,
                (&raw const alpha).cast(),
                b_ptr as *const _,
                format,
                call.ld_first,
                a_ptr as *const _,
                format,
                call.ld_second,
                (&raw const beta).cast(),
                out_ptr as *mut _,
                cudaDataType::CUDA_R_32F,
                call.ld_out,
                compute,
                cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
            )
        };
        status
            .result()
            .map_err(|error| ComputeError::Launch(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: MatmulShape = MatmulShape {
        rows: 2,
        inner: 3,
        cols: 4,
    };

    #[test]
    fn a_plain_product_swaps_the_operands_and_keeps_stored_widths() {
        let call = call_for(Transpose::No, Transpose::No, SHAPE).unwrap();
        assert_eq!(
            call,
            Call {
                first_op: Transpose::No,
                second_op: Transpose::No,
                m: 4,
                n: 2,
                k: 3,
                ld_first: 4,
                ld_second: 3,
                ld_out: 4,
            }
        );
    }

    #[test]
    fn transposed_operands_use_their_stored_widths() {
        // a is stored inner x rows (3 x 2), b is stored cols x inner (4 x 3).
        let call = call_for(Transpose::Yes, Transpose::Yes, SHAPE).unwrap();
        assert_eq!(call.first_op, Transpose::Yes);
        assert_eq!(call.second_op, Transpose::Yes);
        assert_eq!((call.ld_first, call.ld_second), (3, 2));
        // The result is always rows x cols row-major.
        assert_eq!((call.m, call.n, call.ld_out), (4, 2, 4));
    }

    #[test]
    fn mixed_flags_pick_each_operand_independently() {
        let call = call_for(Transpose::Yes, Transpose::No, SHAPE).unwrap();
        assert_eq!(
            (call.first_op, call.second_op),
            (Transpose::No, Transpose::Yes)
        );
        assert_eq!((call.ld_first, call.ld_second), (4, 2));
    }

    fn planned(
        rows: usize,
        inner: usize,
        cols: usize,
        lens: [usize; 3],
    ) -> Result<Call, ComputeError> {
        let shape = MatmulShape { rows, inner, cols };
        plan(
            Transpose::No,
            Transpose::Yes,
            shape,
            lens[0],
            lens[1],
            lens[2],
        )
    }

    fn refused(result: &Result<Call, ComputeError>, what: &str) -> bool {
        matches!(result, Err(ComputeError::Unsupported(m)) if m.contains(what))
    }

    #[test]
    fn a_valid_product_is_planned() {
        let call = planned(2, 3, 4, [6, 12, 8]).unwrap();
        assert_eq!(
            call,
            call_for(Transpose::No, Transpose::Yes, SHAPE).unwrap()
        );
        assert!(call.m >= 1 && call.n >= 1 && call.k >= 1);
        assert!(call.ld_first >= 1 && call.ld_second >= 1 && call.ld_out >= 1);
    }

    #[test]
    fn each_buffer_one_element_too_long_or_too_short_is_refused() {
        let good = [6, 12, 8];
        for index in 0..3 {
            for len in [good[index] - 1, good[index] + 1] {
                let mut lens = good;
                lens[index] = len;
                assert!(
                    refused(&planned(2, 3, 4, lens), "does not match"),
                    "buffer {index} with {len} elements"
                );
            }
        }
    }

    #[test]
    fn every_size_product_that_overflows_is_refused() {
        let big = usize::MAX;
        assert!(refused(&planned(big, 2, 1, [0, 0, 0]), "overflows"));
        assert!(refused(&planned(1, big, 2, [0, 0, 0]), "overflows"));
        assert!(refused(&planned(big, 1, 2, [0, 0, 0]), "overflows"));
    }

    #[test]
    fn a_dimension_beyond_int_range_is_refused_with_exact_lengths() {
        let huge = usize::try_from(i32::MAX).unwrap() + 1;
        let result = planned(1, 1, huge, [1, huge, huge]);
        assert!(refused(&result, "int range"));
    }

    #[test]
    fn a_zero_dimension_is_refused() {
        assert!(refused(&planned(0, 3, 4, [0, 12, 0]), "is zero"));
        assert!(refused(&planned(2, 0, 4, [0, 0, 8]), "is zero"));
        assert!(refused(&planned(2, 3, 0, [6, 0, 0]), "is zero"));
    }

    /// A column-major reference `C = op(first) * op(second)` with cuBLAS's
    /// argument meaning, to check [`call_for`] against the row-major CPU
    /// product without a device.
    fn column_major_gemm(call: &Call, first: &[f32], second: &[f32]) -> Vec<f32> {
        let (m, n, k) = (
            usize::try_from(call.m).unwrap(),
            usize::try_from(call.n).unwrap(),
            usize::try_from(call.k).unwrap(),
        );
        let (ld_first, ld_second, ld_out) = (
            usize::try_from(call.ld_first).unwrap(),
            usize::try_from(call.ld_second).unwrap(),
            usize::try_from(call.ld_out).unwrap(),
        );
        // Element (row, col) of a column-major matrix, optionally transposed.
        let at = |data: &[f32], ld: usize, op: Transpose, row: usize, col: usize| match op {
            Transpose::No => data[row + col * ld],
            Transpose::Yes => data[col + row * ld],
        };
        let mut out = vec![0.0; ld_out * n];
        for col in 0..n {
            for row in 0..m {
                let mut sum = 0.0;
                for i in 0..k {
                    sum += at(first, ld_first, call.first_op, row, i)
                        * at(second, ld_second, call.second_op, i, col);
                }
                out[row + col * ld_out] = sum;
            }
        }
        out
    }

    // The products of the test data are exact in f32 and each element sums
    // `inner` terms in ascending order with one accumulator, as `matmul_f32`
    // does; multiplication is commutative, so `assert_eq` is exact.
    #[test]
    fn the_cublas_arguments_reproduce_the_cpu_product_for_every_flag_pair() {
        let a: Vec<f32> = (0..6u8).map(|i| f32::from(i) * 0.5 - 1.0).collect();
        let b: Vec<f32> = (0..12u8).map(|i| 1.0 - f32::from(i) * 0.25).collect();
        for a_op in [Transpose::No, Transpose::Yes] {
            for b_op in [Transpose::No, Transpose::Yes] {
                let expected = hmmly_compute_cpu::matmul_f32(&a, a_op, &b, b_op, SHAPE).unwrap();
                let call = call_for(a_op, b_op, SHAPE).unwrap();
                // cuBLAS is given b first and a second.
                let got = column_major_gemm(&call, &b, &a);
                assert_eq!(got, expected, "{a_op:?} {b_op:?}");
            }
        }
    }

    /// Requires an NVIDIA device and libcublas.
    #[test]
    #[ignore = "requires a CUDA-capable host with cuBLAS"]
    fn matches_the_cpu_reference_for_every_flag_combination() {
        let runtime = CudaRuntime::new(0).expect("CUDA device 0");
        let Some(blas) = CublasGemm::new(&runtime).expect("cuBLAS init") else {
            panic!("libcublas is not installed on this host");
        };
        let stream = runtime.default_stream();
        let a: Vec<f32> = (0..6u8).map(|i| f32::from(i) * 0.5 - 1.0).collect();
        let b: Vec<f32> = (0..12u8).map(|i| 1.0 - f32::from(i) * 0.25).collect();
        let (a_dev, b_dev) = (
            stream.clone_htod(&a).unwrap(),
            stream.clone_htod(&b).unwrap(),
        );
        for a_op in [Transpose::No, Transpose::Yes] {
            for b_op in [Transpose::No, Transpose::Yes] {
                let expected = hmmly_compute_cpu::matmul_f32(&a, a_op, &b, b_op, SHAPE).unwrap();
                let mut out = stream.alloc_zeros::<f32>(8).unwrap();
                blas.matmul(&a_dev, a_op, &b_dev, b_op, SHAPE, &mut out)
                    .unwrap();
                let got = stream.clone_dtoh(&out).unwrap();
                for (g, e) in got.iter().zip(&expected) {
                    assert!((g - e).abs() < 1e-4, "{a_op:?} {b_op:?}: {g} vs {e}");
                }
            }
        }
    }
}
