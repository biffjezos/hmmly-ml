//! Who computes the matrix products, and in which number format. Everything
//! else, including the master weights of training and the model files, is
//! f32.

use std::cell::RefCell;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, CudaViewMut};
use hmmly_compute::{ComputeDevice, ComputeError, DType};
use hmmly_compute_cublas::{CublasGemm, Factors, MatmulShape, Transpose};
use hmmly_compute_cuda::CudaRuntime;

/// Who computes the matrix products of the music Transformer and `EnCodec`. The sums are
/// f32 in every case.
///
/// The cuBLAS choices are NVIDIA's own routines, which use tensor cores where
/// the card has them. cuBLAS sums in another order than the CPU reference, and
/// the half formats round their factors, so results differ slightly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Matmul {
    /// The crate's own kernel, fp32, every card.
    #[default]
    Kernel,
    /// cuBLAS, fp32, every card.
    CublasF32,
    /// cuBLAS with fp32 factors rounded to TF32 by the tensor cores, Ampere
    /// and newer.
    CublasTf32,
    /// cuBLAS with fp16 factors, Volta and newer.
    CublasF16,
    /// cuBLAS with bfloat16 factors, Ampere and newer.
    CublasBf16,
}

impl Matmul {
    /// The choices on the card of `runtime`, [`Self::Kernel`] first. Without
    /// cuBLAS on the machine that is the only one.
    ///
    /// # Errors
    /// [`ComputeError`] if cuBLAS is installed and fails to start.
    pub fn available(runtime: &CudaRuntime) -> Result<Vec<Self>, ComputeError> {
        let mut choices = vec![Self::Kernel];
        if CublasGemm::new(runtime)?.is_some() {
            // In the order `best` wants them: the last one wins.
            let has = |dtype| runtime.dtypes().contains(&dtype);
            choices.push(Self::CublasF32);
            // TF32 came with bfloat16, in Ampere's tensor cores.
            if has(DType::Bf16) {
                choices.push(Self::CublasTf32);
            }
            if has(DType::F16) {
                choices.push(Self::CublasF16);
            }
            if has(DType::Bf16) {
                choices.push(Self::CublasBf16);
            }
        }
        Ok(choices)
    }

    /// The choice expected to be fastest: cuBLAS in the narrowest format the
    /// card offers (bf16 over fp16), [`Self::Kernel`] without cuBLAS. The
    /// check of the cards measures whether it is.
    ///
    /// # Errors
    /// As [`Self::available`].
    pub fn best(runtime: &CudaRuntime) -> Result<Self, ComputeError> {
        Ok(Self::available(runtime)?.pop().unwrap_or_default())
    }

    /// For example `"cuBLAS fp16"`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Kernel => "own kernel fp32",
            Self::CublasF32 => "cuBLAS fp32",
            Self::CublasTf32 => "cuBLAS tf32",
            Self::CublasF16 => "cuBLAS fp16",
            Self::CublasBf16 => "cuBLAS bf16",
        }
    }

    /// Whether the factors are rounded to 16 bits.
    pub(crate) fn is_half(self) -> bool {
        matches!(self, Self::CublasF16 | Self::CublasBf16)
    }

    /// What the trainer multiplies the loss by, so that small gradients keep
    /// their digits. Only fp16 has too narrow an exponent without it.
    pub(crate) fn loss_scale(self) -> f32 {
        if self == Self::CublasF16 { 1024.0 } else { 1.0 }
    }
}

/// cuBLAS and the half buffers the two factors of a product are converted
/// into, which grow to the largest product seen.
pub(crate) struct Cublas {
    pub(crate) matmul: Matmul,
    pub(crate) gemm: CublasGemm,
    stream: Arc<CudaStream>,
    halves: RefCell<[CudaSlice<u16>; 2]>,
    /// The per-head matrices of attention.
    pub(crate) heads: RefCell<Heads>,
}

/// One head's matrices during attention, grown to the largest seen: `q`, `k`,
/// `v`, an output-shaped pair and two `[rows, seen]` score matrices.
pub(crate) struct Heads {
    pub(crate) split: [CudaSlice<f32>; 3],
    pub(crate) narrow: [CudaSlice<f32>; 2],
    pub(crate) scores: [CudaSlice<f32>; 2],
}

impl Cublas {
    /// `None` for [`Matmul::Kernel`]. A format the card lacks, or a machine
    /// without cuBLAS, is refused: nothing falls back to another choice.
    pub(crate) fn new(runtime: &CudaRuntime, matmul: Matmul) -> Result<Option<Self>, ComputeError> {
        if matmul == Matmul::Kernel {
            return Ok(None);
        }
        let refused = || ComputeError::Unsupported(format!("no {} here", matmul.name()));
        if !Matmul::available(runtime)?.contains(&matmul) {
            return Err(refused());
        }
        let gemm = CublasGemm::new(runtime)?.ok_or_else(refused)?;
        let stream = runtime.default_stream();
        let empty = || {
            stream
                .alloc_zeros::<u16>(1)
                .map_err(|error| ComputeError::Launch(error.to_string()))
        };
        let halves = RefCell::new([empty()?, empty()?]);
        let none = || {
            stream
                .alloc_zeros::<f32>(1)
                .map_err(|error| ComputeError::Launch(error.to_string()))
        };
        let heads = RefCell::new(Heads {
            split: [none()?, none()?, none()?],
            narrow: [none()?, none()?],
            scores: [none()?, none()?],
        });
        Ok(Some(Self {
            matmul,
            gemm,
            stream,
            halves,
            heads,
        }))
    }

    /// Grows `buffer` to at least `len` elements.
    pub(crate) fn grow(&self, buffer: &mut CudaSlice<f32>, len: usize) -> Result<(), ComputeError> {
        if buffer.len() < len {
            *buffer = self
                .stream
                .alloc_zeros(len)
                .map_err(|error| ComputeError::Launch(error.to_string()))?;
        }
        Ok(())
    }

    /// The two half buffers, each at least as long as `lens`.
    pub(crate) fn halves(
        &self,
        lens: [usize; 2],
    ) -> Result<std::cell::RefMut<'_, [CudaSlice<u16>; 2]>, ComputeError> {
        let mut halves = self.halves.borrow_mut();
        for (half, len) in halves.iter_mut().zip(lens) {
            if half.len() < len {
                *half = self
                    .stream
                    .alloc_zeros(len)
                    .map_err(|error| ComputeError::Launch(error.to_string()))?;
            }
        }
        Ok(halves)
    }

    /// The product of the first `lens` elements of `halves`.
    pub(crate) fn multiply_halves(
        &self,
        [a, b]: &[CudaSlice<u16>; 2],
        lens: [usize; 2],
        ops: [Transpose; 2],
        shape: MatmulShape,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), ComputeError> {
        let (a, b) = (a.slice(0..lens[0]), b.slice(0..lens[1]));
        let factors = if self.matmul == Matmul::CublasBf16 {
            Factors::Bf16(a, b)
        } else {
            Factors::F16(a, b)
        };
        self.gemm.multiply(factors, ops, shape, out)
    }
}
