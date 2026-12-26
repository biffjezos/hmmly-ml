//! Who computes the matrix products, and in which number format. Everything
//! else, including the master weights of training and the model files, is
//! f32.

use std::cell::RefCell;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, CudaView, CudaViewMut, DeviceRepr, ValidAsZeroBits};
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
        let cublas = CublasGemm::new(runtime)?.is_some();
        Ok(Self::offered(cublas, runtime.dtypes()))
    }

    /// The choices of a card that computes with `dtypes`, in the order
    /// [`Self::best`] wants them: the last one wins.
    #[must_use]
    pub fn offered(cublas: bool, dtypes: &[DType]) -> Vec<Self> {
        let mut choices = vec![Self::Kernel];
        if cublas {
            let has = |dtype| dtypes.contains(&dtype);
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
        choices
    }

    /// The choice expected to be fastest on all of `cards`: cuBLAS in the
    /// narrowest format they all offer (bf16 over fp16), [`Self::Kernel`]
    /// without cuBLAS. The check of the cards measures whether it is.
    ///
    /// # Errors
    /// As [`Self::available`].
    pub fn best(cards: &[CudaRuntime]) -> Result<Self, ComputeError> {
        let mut choices: Option<Vec<Self>> = None;
        for card in cards {
            let offered = Self::available(card)?;
            match &mut choices {
                Some(choices) => choices.retain(|choice| offered.contains(choice)),
                None => choices = Some(offered),
            }
        }
        Ok(choices.and_then(|mut c| c.pop()).unwrap_or_default())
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

    #[must_use]
    /// The half format its factors are in, if they are in one.
    pub fn half_format(self) -> Option<DType> {
        match self {
            Self::CublasF16 => Some(DType::F16),
            Self::CublasBf16 => Some(DType::Bf16),
            Self::Kernel | Self::CublasF32 | Self::CublasTf32 => None,
        }
    }

    #[must_use]
    /// Whether the factors are rounded to 16 bits.
    pub fn is_half(self) -> bool {
        matches!(self, Self::CublasF16 | Self::CublasBf16)
    }
}

/// What the card holds a model of `model`'s format as: its own half format,
/// with the crate's kernels or cuBLAS in that format; `f32` for a model in
/// `f32` and for a choice that asks for other arithmetic.
#[must_use]
pub fn storage(model: DType, matmul: Matmul) -> DType {
    if matmul == Matmul::Kernel || matmul.half_format() == Some(model) {
        model
    } else {
        DType::F32
    }
}

/// One of the two storages a model runs in.
pub enum Held<F, H> {
    /// Stored as `f32`.
    Full(Box<F>),
    /// Stored as a 16-bit float.
    Half(Box<H>),
}

/// Calls `$call` on what is held, whatever it stores.
#[macro_export]
macro_rules! held {
    ($held:expr, $it:ident => $call:expr) => {
        match $held {
            $crate::Held::Full($it) => $call,
            $crate::Held::Half($it) => $call,
        }
    };
}

/// cuBLAS and the half buffers the two factors of a product are converted
/// into, which grow to the largest product seen.
pub struct Cublas {
    /// The choice.
    pub matmul: Matmul,
    /// The library's matrix products.
    pub gemm: CublasGemm,
    stream: Arc<CudaStream>,
    halves: RefCell<[CudaSlice<u16>; 2]>,
    /// The f32 result of a product whose caller stores halves.
    pub product: RefCell<CudaSlice<f32>>,
    /// The per-head matrices of attention.
    pub heads: RefCell<Heads>,
}

/// One head's matrices during attention, grown to the largest seen: `q`, `k`,
/// `v`, an output-shaped pair and two `[rows, seen]` score matrices.
pub struct Heads {
    /// `q`, `k` and `v` of one head.
    pub split: [CudaSlice<f32>; 3],
    /// An output-shaped pair.
    pub narrow: [CudaSlice<f32>; 2],
    /// Two `[rows, seen]` score matrices.
    pub scores: [CudaSlice<f32>; 2],
}

impl Cublas {
    /// `None` for [`Matmul::Kernel`]. A format the card lacks, or a machine
    /// without cuBLAS, is refused: nothing falls back to another choice.
    pub fn new(runtime: &CudaRuntime, matmul: Matmul) -> Result<Option<Self>, ComputeError> {
        if matmul == Matmul::Kernel {
            return Ok(None);
        }
        let refused = || ComputeError::Unsupported(format!("no {} here", matmul.name()));
        if !Matmul::available(runtime)?.contains(&matmul) {
            return Err(refused());
        }
        let gemm = CublasGemm::new(runtime)?.ok_or_else(refused)?;
        let stream = runtime.default_stream();
        let halves = RefCell::new([empty(&stream)?, empty(&stream)?]);
        let product = RefCell::new(empty(&stream)?);
        let heads = RefCell::new(Heads {
            split: [empty(&stream)?, empty(&stream)?, empty(&stream)?],
            narrow: [empty(&stream)?, empty(&stream)?],
            scores: [empty(&stream)?, empty(&stream)?],
        });
        Ok(Some(Self {
            matmul,
            gemm,
            stream,
            halves,
            product,
            heads,
        }))
    }

    /// Grows `buffer` to at least `len` elements.
    pub fn grow<T: DeviceRepr + ValidAsZeroBits>(
        &self,
        buffer: &mut CudaSlice<T>,
        len: usize,
    ) -> Result<(), ComputeError> {
        if buffer.len() < len {
            *buffer = zeros(&self.stream, len)?;
        }
        Ok(())
    }

    /// The two half buffers, each at least as long as `lens`.
    pub fn halves(
        &self,
        lens: [usize; 2],
    ) -> Result<std::cell::RefMut<'_, [CudaSlice<u16>; 2]>, ComputeError> {
        let mut halves = self.halves.borrow_mut();
        for (half, len) in halves.iter_mut().zip(lens) {
            self.grow(half, len)?;
        }
        Ok(halves)
    }

    /// The product of two factors in the choice's half format, which the
    /// caller has stored them in.
    pub fn multiply_halves(
        &self,
        [a, b]: [CudaView<'_, u16>; 2],
        ops: [Transpose; 2],
        shape: MatmulShape,
        out: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), ComputeError> {
        let factors = if self.matmul == Matmul::CublasBf16 {
            Factors::Bf16(a, b)
        } else {
            Factors::F16(a, b)
        };
        self.gemm.multiply(factors, ops, shape, out)
    }
}

fn zeros<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<CudaSlice<T>, ComputeError> {
    stream
        .alloc_zeros(len)
        .map_err(|error| ComputeError::Launch(error.to_string()))
}

/// A buffer of one element, to be grown.
fn empty<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
) -> Result<CudaSlice<T>, ComputeError> {
    zeros(stream, 1)
}
