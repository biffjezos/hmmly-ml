//! The shared kernels and the one place that launches them.

use std::borrow::Cow;
use std::marker::PhantomData;
use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, DeviceRepr, LaunchArgs, PushKernelArg,
    ValidAsZeroBits,
};
use hmmly_compute::{ComputeError, DType};
use hmmly_compute_cublas::{Factors, MatmulShape, Transpose};
use hmmly_compute_cuda::{CudaRuntime, Grid, KernelSources, SourceFile, launched};
use hmmly_ml_ops::number::{from_bits16, to_bits16};
use hmmly_ml_ops::{ADAM_BETA1, ADAM_EPS};

use crate::precision::{Cublas, Matmul};
use crate::shape::{self, BadShape};
use crate::tiles::{ALTERNATIVES, ENTRIES, tile_of, variants_for};

/// The block reductions, for a kernel file to include.
pub const REDUCE: SourceFile = SourceFile {
    name: "reduce.cuh",
    text: include_str!("../kernels/reduce.cuh"),
};

/// The headers that type a kernel file's stored buffers as `real`: `real.cuh`
/// for `f32`, `f16` and `bf16`.
pub const REAL_F32: SourceFile = SourceFile {
    name: "real.cuh",
    text: include_str!("../kernels/real.cuh"),
};
/// See [`REAL_F32`].
pub const REAL_F16: SourceFile = SourceFile {
    name: "real.cuh",
    text: concat!("#define REAL_F16\n", include_str!("../kernels/real.cuh")),
};
/// See [`REAL_F32`].
pub const REAL_BF16: SourceFile = SourceFile {
    name: "real.cuh",
    text: concat!("#define REAL_BF16\n", include_str!("../kernels/real.cuh")),
};

/// The shared kernels with one of those headers, in every tile.
macro_rules! sources {
    ($real:ident) => {
        KernelSources {
            entries: ENTRIES,
            options: ALTERNATIVES,
            headers: &[$real, REDUCE, MATMUL, SHARED],
        }
    };
}

const MATMUL: SourceFile = SourceFile {
    name: "matmul.cuh",
    text: include_str!("../kernels/matmul.cuh"),
};
const SHARED: SourceFile = SourceFile {
    name: "shared.cu",
    text: include_str!("../kernels/shared.cu"),
};

const SOURCES_F32: KernelSources = sources!(REAL_F32);
const SOURCES_F16: KernelSources = sources!(REAL_F16);
const SOURCES_BF16: KernelSources = sources!(REAL_BF16);

/// A buffer a kernel reads.
pub type In<'a, T = f32> = CudaView<'a, T>;
/// A buffer a kernel writes.
pub type Out<'a, T = f32> = CudaViewMut<'a, T>;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for u16 {}
}

/// What weights, rows and caches are stored as on the card: `f32`, or the bits
/// of a 16-bit float. Kernels compute in `f32` either way.
pub trait Real:
    sealed::Sealed + DeviceRepr + ValidAsZeroBits + Copy + Send + Sized + 'static
{
    /// Whether this type holds `dtype`.
    fn holds(dtype: DType) -> bool;

    /// `values` as stored in `dtype`.
    fn store(dtype: DType, values: &[f32]) -> Cow<'_, [Self]>;

    /// The values of `stored`.
    fn load(dtype: DType, stored: Vec<Self>) -> Vec<f32>;

    /// See [`Kernels::matmul`].
    fn matmul(
        kernels: &Kernels<Self>,
        x: &In<'_, Self>,
        w: &In<'_, Self>,
        y: &mut Out<'_, Self>,
        sizes: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError>;
}

impl Real for f32 {
    fn holds(dtype: DType) -> bool {
        dtype == DType::F32
    }

    fn store(_: DType, values: &[f32]) -> Cow<'_, [Self]> {
        Cow::Borrowed(values)
    }

    fn load(_: DType, stored: Vec<Self>) -> Vec<f32> {
        stored
    }

    fn matmul(
        kernels: &Kernels<Self>,
        x: &In<'_>,
        w: &In<'_>,
        y: &mut Out<'_>,
        sizes: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError> {
        let Some(cublas) = &kernels.cublas else {
            return kernels.own_matmul(x, w, y, sizes, stored);
        };
        // The same bounds as for the own kernel.
        kernels
            .check_product([x.len(), w.len(), y.len()], sizes)
            .map_err(refused)?;
        kernels.cublas_matmul(cublas, x, w, y, sizes, stored)
    }
}

/// Half storage runs its matrix products on the crate's own kernels or on
/// cuBLAS in the stored format.
impl Real for u16 {
    fn holds(dtype: DType) -> bool {
        dtype != DType::F32
    }

    fn store(dtype: DType, values: &[f32]) -> Cow<'_, [Self]> {
        Cow::Owned(to_bits16(dtype, values))
    }

    fn load(dtype: DType, stored: Vec<Self>) -> Vec<f32> {
        from_bits16(dtype, &stored)
    }

    fn matmul(
        kernels: &Kernels<Self>,
        x: &In<'_, Self>,
        w: &In<'_, Self>,
        y: &mut Out<'_, Self>,
        sizes: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError> {
        let Some(cublas) = &kernels.cublas else {
            return kernels.own_matmul(x, w, y, sizes, stored);
        };
        kernels
            .check_product([x.len(), w.len(), y.len()], sizes)
            .map_err(refused)?;
        kernels.cublas_on_halves(cublas, x, w, y, sizes, stored)
    }
}

/// Why a launch is refused, as a compute error.
#[must_use]
pub fn refused(BadShape(why): BadShape) -> ComputeError {
    ComputeError::Unsupported(format!("kernel launch refused: {why}"))
}

/// How the two operands of a matrix product are stored.
#[derive(Clone, Copy)]
pub enum Stored {
    /// `x[rows, inner] * w[cols, inner]^T`: a layer's forward pass.
    Layer,
    /// `x[rows, inner] * w[inner, cols]`: the gradient at a layer's input.
    Plain,
    /// `x[inner, rows]^T * w[inner, cols]`: the gradient of a layer's matrix.
    Gradient,
}

impl Stored {
    /// Whether `x` and `w` are stored as the transpose of the factor they are.
    fn transposes(self) -> [Transpose; 2] {
        match self {
            Self::Layer => [Transpose::No, Transpose::Yes],
            Self::Plain => [Transpose::No, Transpose::No],
            Self::Gradient => [Transpose::Yes, Transpose::No],
        }
    }
}

/// The settings of one optimizer step.
#[derive(Clone, Copy)]
pub struct Step {
    /// The learning rate.
    pub rate: f32,
    /// What the gradient is multiplied by.
    pub clip: f32,
    /// The bias corrections of the two moments.
    pub correct: [f32; 2],
    /// The second moment's decay.
    pub beta2: f32,
    /// The weight decay of this buffer.
    pub decay: f32,
    /// The step's number, which seeds the rounding in half storage.
    pub number: u64,
}

/// The loaded kernels, typed by what they store, and the stream they run on.
pub struct Kernels<R = f32> {
    stored: PhantomData<R>,
    /// The stream every kernel runs on.
    pub stream: Arc<CudaStream>,
    matmul: CudaFunction,
    /// The `[rows, columns]` of its tile.
    tile: [u32; 2],
    variant: &'static str,
    rms_norm: CudaFunction,
    swiglu: CudaFunction,
    add: CudaFunction,
    rms_norm_bwd: CudaFunction,
    sum_rows: CudaFunction,
    swiglu_bwd: CudaFunction,
    cross_entropy: CudaFunction,
    squares: CudaFunction,
    adamw: CudaFunction,
    to_half: CudaFunction,
    scale: CudaFunction,
    /// cuBLAS, if the matrix products go through it.
    pub cublas: Option<Cublas>,
}

impl<R: Real> Kernels<R> {
    /// The kernels storing `dtype`, which must be a format `R` holds.
    pub fn load_storing(runtime: &CudaRuntime, dtype: DType) -> Result<Self, ComputeError> {
        Self::load_variant(runtime, dtype, None)
    }

    /// As [`Self::load_storing`], with the matrix product in the tile
    /// `variant` of [`variants_for`] the card's class, its default for `None`.
    /// A tile the class does not have is refused.
    pub fn load_variant(
        runtime: &CudaRuntime,
        dtype: DType,
        variant: Option<&str>,
    ) -> Result<Self, ComputeError> {
        if !R::holds(dtype) {
            return Err(ComputeError::Unsupported(format!(
                "these buffers do not hold {dtype:?}"
            )));
        }
        let sources = match dtype {
            DType::F32 => &SOURCES_F32,
            DType::F16 => &SOURCES_F16,
            DType::Bf16 => &SOURCES_BF16,
        };
        let class = runtime.class()?;
        let tiles = variants_for(class);
        let chosen = match variant {
            None => tiles.first(),
            Some(id) => tiles.iter().find(|&&tile| tile == id),
        };
        let chosen = *chosen.ok_or_else(|| {
            ComputeError::Unsupported(format!("this card has no kernel tile {variant:?}"))
        })?;
        // The default is the class's entry, not one of its options.
        let option = (Some(&chosen) != tiles.first()).then_some(chosen);
        let entry = match option {
            None => sources.entry_for(class)?.1,
            Some(id) => {
                let listed = sources.option(class, id);
                let listed = listed
                    .ok_or_else(|| ComputeError::Unsupported(format!("no kernel tile {id:?}")))?;
                listed.entry
            }
        };
        let tile = tile_of(entry)
            .ok_or_else(|| ComputeError::Compilation(format!("{chosen} defines no tile")))?;
        let module = runtime.compile_selected(sources, option)?.module;
        let load = |name| {
            module
                .load_function(name)
                .map_err(|error| ComputeError::Compilation(error.to_string()))
        };
        Ok(Self {
            stored: PhantomData,
            stream: runtime.default_stream(),
            matmul: load("matmul")?,
            tile,
            variant: chosen,
            rms_norm: load("rms_norm")?,
            swiglu: load("swiglu")?,
            add: load("add")?,
            rms_norm_bwd: load("rms_norm_bwd")?,
            sum_rows: load("sum_rows")?,
            swiglu_bwd: load("swiglu_bwd")?,
            cross_entropy: load("cross_entropy")?,
            squares: load("squares")?,
            adamw: load("adamw")?,
            to_half: load("to_half")?,
            scale: load("scale")?,
            cublas: None,
        })
    }

    /// The kernels storing `dtype`, with their matrix products computed as
    /// `matmul` says; a half `dtype` takes no cuBLAS format but its own.
    pub fn with_matmul_storing(
        runtime: &CudaRuntime,
        matmul: Matmul,
        dtype: DType,
    ) -> Result<Self, ComputeError> {
        if dtype != DType::F32 && matmul != Matmul::Kernel && matmul.half_format() != Some(dtype) {
            return Err(ComputeError::Unsupported(format!(
                "{} does not read the model's half format",
                matmul.name()
            )));
        }
        Ok(Self {
            cublas: Cublas::new(runtime, matmul)?,
            ..Self::load_storing(runtime, dtype)?
        })
    }

    /// `to[..len] = from[..len]` in the half format of `matmul`.
    fn to_half(
        &self,
        from: &In<'_>,
        to: &mut Out<'_, u16>,
        len: usize,
        matmul: Matmul,
    ) -> Result<(), ComputeError> {
        let (grid, len) = shape::elementwise(&[from.len(), to.len()], len).map_err(refused)?;
        let brain = i32::from(matmul == Matmul::CublasBf16);
        let mut call = self.stream.launch_builder(&self.to_half);
        call.arg(from);
        call.arg(to);
        call.arg(&len).arg(&brain);
        launch(&mut call, grid)
    }

    /// The product of stored halves through cuBLAS, which reads them as they
    /// are; its f32 result is then stored in half.
    fn cublas_on_halves(
        &self,
        cublas: &Cublas,
        x: &In<'_, u16>,
        w: &In<'_, u16>,
        y: &mut Out<'_, u16>,
        [rows, inner, cols]: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError> {
        let mut product = cublas.product.borrow_mut();
        cublas.grow(&mut product, rows * cols)?;
        cublas.multiply_halves(
            [x.slice(0..rows * inner), w.slice(0..inner * cols)],
            stored.transposes(),
            MatmulShape { rows, inner, cols },
            &mut product.slice_mut(0..rows * cols),
        )?;
        self.to_half(
            &product.slice(0..rows * cols),
            y,
            rows * cols,
            cublas.matmul,
        )
    }

    /// `y = x * w`, the operands stored as `stored` says.
    pub fn matmul(
        &self,
        x: &In<'_, R>,
        w: &In<'_, R>,
        y: &mut Out<'_, R>,
        sizes: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError> {
        R::matmul(self, x, w, y, sizes, stored)
    }

    /// The id of the tile the own matrix product runs.
    #[must_use]
    pub fn variant(&self) -> &'static str {
        self.variant
    }

    /// The bounds of a product, whoever computes it.
    fn check_product(&self, lens: [usize; 3], sizes: [usize; 3]) -> Result<(), BadShape> {
        let [rows, inner, cols] = sizes;
        shape::matmul(lens, rows, inner, cols, self.tile).map(|_| ())
    }

    fn own_matmul(
        &self,
        x: &In<'_, R>,
        w: &In<'_, R>,
        y: &mut Out<'_, R>,
        [rows, inner, cols]: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), w.len(), y.len()];
        let (grid, [rows, inner, cols]) =
            shape::matmul(lens, rows, inner, cols, self.tile).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.matmul);
        let [ta, tb] = stored
            .transposes()
            .map(|op| i32::from(op == Transpose::Yes));
        call.arg(x);
        call.arg(w);
        call.arg(y);
        call.arg(&rows);
        call.arg(&inner);
        call.arg(&cols);
        call.arg(&ta);
        call.arg(&tb);
        launch(&mut call, grid)
    }

    /// Root-mean-square norm of each row of `x[rows, dim]`, times `gain`.
    pub fn rms_norm(
        &self,
        x: &In<'_, R>,
        gain: &In<'_, R>,
        y: &mut Out<'_, R>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), gain.len(), y.len()];
        let (grid, [rows, dim]) = shape::rms_norm(lens, rows, dim).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.rms_norm);
        call.arg(x);
        call.arg(gain);
        call.arg(y);
        call.arg(&rows);
        call.arg(&dim);
        call.arg(&eps);
        launch(&mut call, grid)
    }

    /// `y = silu(gate) * up` over `len` values.
    pub fn swiglu(
        &self,
        gate: &In<'_, R>,
        up: &In<'_, R>,
        y: &mut Out<'_, R>,
        len: usize,
    ) -> Result<(), ComputeError> {
        let lens = [gate.len(), up.len(), y.len()];
        let (grid, len) = shape::elementwise(&lens, len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.swiglu);
        call.arg(gate);
        call.arg(up);
        call.arg(y);
        call.arg(&len);
        launch(&mut call, grid)
    }

    /// `x += y` over `len` values.
    pub fn add(&self, x: &mut Out<'_, R>, y: &In<'_, R>, len: usize) -> Result<(), ComputeError> {
        let lens = [x.len(), y.len()];
        let (grid, len) = shape::elementwise(&lens, len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.add);
        call.arg(x);
        call.arg(y);
        call.arg(&len);
        launch(&mut call, grid)
    }

    /// The gradient of [`Self::rms_norm`] at `x`, and in `per_row` each row's
    /// part of the gain's.
    pub fn rms_norm_bwd(
        &self,
        [dy, x, gain]: [&In<'_, R>; 3],
        dx: &mut Out<'_, R>,
        per_row: &mut Out<'_, R>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), ComputeError> {
        let lens = [dy.len(), x.len(), gain.len(), dx.len(), per_row.len()];
        let (grid, [rows, dim]) = shape::rms_norm_bwd(lens, rows, dim).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.rms_norm_bwd);
        call.arg(dy);
        call.arg(x);
        call.arg(gain);
        call.arg(dx);
        call.arg(per_row);
        call.arg(&rows);
        call.arg(&dim);
        call.arg(&eps);
        launch(&mut call, grid)
    }

    /// `y[c]` = the sum of column `c` of `x[rows, cols]`.
    pub fn sum_rows(
        &self,
        x: &In<'_, R>,
        y: &mut Out<'_, R>,
        rows: usize,
        cols: usize,
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), y.len()];
        let (grid, [rows, cols]) = shape::sum_rows(lens, rows, cols).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.sum_rows);
        call.arg(x);
        call.arg(y);
        call.arg(&rows);
        call.arg(&cols);
        launch(&mut call, grid)
    }

    /// The gradients of [`Self::swiglu`] at `gate` and `up`.
    pub fn swiglu_bwd(
        &self,
        [dy, gate, up]: [&In<'_, R>; 3],
        d_gate: &mut Out<'_, R>,
        d_up: &mut Out<'_, R>,
        len: usize,
    ) -> Result<(), ComputeError> {
        let lens = [dy.len(), gate.len(), up.len(), d_gate.len(), d_up.len()];
        let (grid, len) = shape::elementwise(&lens, len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.swiglu_bwd);
        call.arg(dy);
        call.arg(gate);
        call.arg(up);
        call.arg(d_gate);
        call.arg(d_up);
        call.arg(&len);
        launch(&mut call, grid)
    }

    /// Cross entropy of each row of `logits[rows, vocab]` against its target,
    /// times the row's weight: the losses and the gradient at the logits. A
    /// target outside the vocabulary reads as token 0.
    pub fn cross_entropy(
        &self,
        logits: &In<'_, R>,
        [targets, weights]: [&In<'_>; 2],
        d_logits: &mut Out<'_, R>,
        losses: &mut Out<'_>,
        rows: usize,
        vocab: usize,
    ) -> Result<(), ComputeError> {
        let lens = [
            logits.len(),
            targets.len(),
            weights.len(),
            d_logits.len(),
            losses.len(),
        ];
        let (grid, [rows, vocab]) = shape::cross_entropy(lens, rows, vocab).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.cross_entropy);
        call.arg(logits);
        call.arg(targets);
        call.arg(weights);
        call.arg(d_logits);
        call.arg(losses);
        call.arg(&rows);
        call.arg(&vocab);
        launch(&mut call, grid)
    }

    /// `partial[i]` = the sum of squares of the `i`th stretch of `x`;
    /// [`crate::shape::partial_sums`] says how many there are.
    pub fn squares(&self, x: &In<'_, R>, partial: &mut Out<'_>) -> Result<(), ComputeError> {
        let lens = [x.len(), partial.len()];
        let (grid, [len, stretch]) = shape::squares(lens).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.squares);
        call.arg(x);
        call.arg(partial);
        call.arg(&len);
        call.arg(&stretch);
        launch(&mut call, grid)
    }

    /// One `AdamW` step. `parameters` is `[weights, first moment, second
    /// moment]`.
    pub fn adamw(
        &self,
        [weights, first, second]: [&mut Out<'_, R>; 3],
        gradient: &In<'_, R>,
        step: Step,
    ) -> Result<(), ComputeError> {
        let lens = [weights.len(), gradient.len(), first.len(), second.len()];
        let (grid, len) = shape::elementwise(&lens, weights.len()).map_err(refused)?;
        let [c1, c2] = step.correct;
        let mut call = self.stream.launch_builder(&self.adamw);
        call.arg(weights).arg(gradient).arg(first).arg(second);
        call.arg(&len).arg(&step.rate).arg(&step.clip);
        call.arg(&c1).arg(&c2);
        call.arg(&ADAM_BETA1).arg(&step.beta2);
        call.arg(&ADAM_EPS).arg(&step.decay);
        call.arg(&step.number);
        launch(&mut call, grid)
    }
}

impl Kernels {
    /// The kernels with their matrix products computed as `matmul` says.
    pub fn with_matmul(runtime: &CudaRuntime, matmul: Matmul) -> Result<Self, ComputeError> {
        Self::with_matmul_storing(runtime, matmul, DType::F32)
    }

    /// The same product through cuBLAS, which wants buffers of exactly the
    /// product's sizes and, in the half formats, copies of the factors.
    fn cublas_matmul(
        &self,
        cublas: &Cublas,
        x: &In<'_>,
        w: &In<'_>,
        y: &mut Out<'_>,
        [rows, inner, cols]: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError> {
        let lens = [rows * inner, inner * cols];
        let ops = stored.transposes();
        let shape = MatmulShape { rows, inner, cols };
        let mut y = y.slice_mut(0..rows * cols);
        if !cublas.matmul.is_half() {
            let (x, w) = (x.slice(0..lens[0]), w.slice(0..lens[1]));
            let factors = if cublas.matmul == Matmul::CublasTf32 {
                Factors::Tf32(x, w)
            } else {
                Factors::F32(x, w)
            };
            return cublas.gemm.multiply(factors, ops, shape, &mut y);
        }
        let mut halves = cublas.halves(lens)?;
        for ((from, to), len) in [x, w].into_iter().zip(halves.iter_mut()).zip(lens) {
            self.to_half(from, &mut to.as_view_mut(), len, cublas.matmul)?;
        }
        let [first, second] = &*halves;
        let factors = [first.slice(0..lens[0]), second.slice(0..lens[1])];
        cublas.multiply_halves(factors, ops, shape, &mut y)
    }

    /// `y[..len] *= factor`
    pub fn scale(&self, y: &mut Out<'_>, len: usize, factor: f32) -> Result<(), ComputeError> {
        let (grid, len) = shape::elementwise(&[y.len()], len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.scale);
        call.arg(y);
        call.arg(&len).arg(&factor);
        launch(&mut call, grid)
    }
}

/// Launches one of this crate's kernels. Only the methods above call it, each
/// with the arguments of its kernel's signature.
#[expect(
    unsafe_code,
    reason = "cudarc's launch is unsafe; `shape` has checked every index bound first"
)]
fn launch(call: &mut LaunchArgs<'_>, grid: Grid) -> Result<(), ComputeError> {
    let config = grid.config();
    // SAFETY: the indexing contract of `shared.cu` and `matmul.cuh` is that a kernel reads and
    // writes only inside the sizes its `shape` function names: matrices of
    // [rows x inner] and [cols x inner], [rows x width] and [len] buffers and
    // one value per block of `squares`. `cross_entropy` indexes a row of
    // logits by its target only after checking it against the vocabulary.
    // Each method has passed the matching `shape` function, which refuses any
    // shorter buffer, any overflow and any size that does not fit the
    // kernel's `int`s, and it pushes exactly the kernel's parameters in order
    // with their C types; `load_storing` compiles `real` as the buffers'
    // element type. Shared memory is declared statically, within the block
    // sizes `shape` returns. Output buffers are distinct `&mut`s, so they
    // alias no input.
    launched(unsafe { call.launch(config) })
}

#[cfg(test)]
mod compile {
    use super::*;

    #[test]
    #[ignore = "requires NVRTC"]
    fn every_kernel_file_compiles() {
        hmmly_compute_cuda::check_every_class(&[SOURCES_F32, SOURCES_F16, SOURCES_BF16]).unwrap();
    }
}
