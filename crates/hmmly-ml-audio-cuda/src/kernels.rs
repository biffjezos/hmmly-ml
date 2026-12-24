//! The embedded kernels and the one place that launches them.

use std::borrow::Cow;
use std::marker::PhantomData;
use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DeviceRepr, LaunchArgs,
    LaunchConfig, PushKernelArg, ValidAsZeroBits,
};
use hmmly_compute::{ComputeError, DType};
use hmmly_compute_cublas::{Factors, MatmulShape, Transpose};
use hmmly_compute_cuda::{CudaRuntime, GpuClass, KernelSources, SourceFile};
use hmmly_ml_audio::model::{EPS, ROPE_THETA};
use hmmly_ml_llm_ops::number::{from_bits16, to_bits16};
use hmmly_ml_llm_ops::{ADAM_BETA1, ADAM_BETA2, ADAM_EPS, ADAM_WEIGHT_DECAY};

use crate::precision::{Cublas, Matmul};
use crate::shape::{self, BadShape, Grid};

/// The header both kernel files include.
pub(crate) const REDUCE: SourceFile = SourceFile {
    name: "reduce.cuh",
    text: include_str!("../kernels/reduce.cuh"),
};

/// The kernels with `real.cuh` typing their stored buffers as `$define` says.
macro_rules! sources {
    ($define:literal) => {
        KernelSources {
            entries: &[(
                GpuClass::Pascal,
                SourceFile {
                    name: "music_transformer.cu",
                    text: include_str!("../kernels/music_transformer.cu"),
                },
            )],
            options: &[],
            headers: &[
                SourceFile {
                    name: "real.cuh",
                    text: concat!($define, include_str!("../kernels/real.cuh")),
                },
                REDUCE,
            ],
        }
    };
}

const SOURCES_F32: KernelSources = sources!("");
const SOURCES_F16: KernelSources = sources!("#define REAL_F16\n");
const SOURCES_BF16: KernelSources = sources!("#define REAL_BF16\n");

pub(crate) type In<'a, T = f32> = CudaView<'a, T>;
pub(crate) type Out<'a, T = f32> = CudaViewMut<'a, T>;

/// What weights, rows and caches are stored as on the card: `f32`, or the bits
/// of a 16-bit float. Kernels compute in `f32` either way.
pub(crate) trait Real: DeviceRepr + ValidAsZeroBits + Copy + 'static {
    /// `values` as stored in `dtype`.
    fn store(dtype: DType, values: &[f32]) -> Cow<'_, [Self]>;

    /// The values of `stored`.
    fn load(dtype: DType, stored: Vec<Self>) -> Vec<f32>;

    /// See [`Kernels::attention_backward`].
    fn attention_backward(
        kernels: &Kernels<Self>,
        inputs: [&In<'_, Self>; 5],
        stats: &mut CudaSlice<f32>,
        gradients: [&mut Out<'_, Self>; 3],
        shape: [usize; 3],
    ) -> Result<(), ComputeError>;

    /// See [`Kernels::matmul`].
    fn matmul(
        kernels: &Kernels<Self>,
        x: &In<'_, Self>,
        w: &In<'_, Self>,
        y: &mut Out<'_, Self>,
        sizes: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError>;

    /// See [`Kernels::attention`].
    fn attention(
        kernels: &Kernels<Self>,
        qkv: [&In<'_, Self>; 3],
        out: &mut Out<'_, Self>,
        stats: &mut Out<'_>,
        shape: [usize; 4],
    ) -> Result<(), ComputeError>;
}

impl Real for f32 {
    fn attention_backward(
        kernels: &Kernels<Self>,
        inputs: [&In<'_>; 5],
        stats: &mut CudaSlice<f32>,
        gradients: [&mut Out<'_>; 3],
        shape: [usize; 3],
    ) -> Result<(), ComputeError> {
        match &kernels.cublas {
            Some(cublas) => kernels.matrix_attention_backward(cublas, inputs, gradients, shape),
            None => kernels.own_attention_backward(inputs, stats, gradients, shape),
        }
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
        shape::matmul([x.len(), w.len(), y.len()], sizes[0], sizes[1], sizes[2])
            .map_err(refused)?;
        kernels.cublas_matmul(cublas, x, w, y, sizes, stored)
    }

    fn attention(
        kernels: &Kernels<Self>,
        [queries, keys, values]: [&In<'_>; 3],
        out: &mut Out<'_>,
        stats: &mut Out<'_>,
        shape: [usize; 4],
    ) -> Result<(), ComputeError> {
        // Chunks run as matrix products; the single frames of generation
        // are too small for a cuBLAS call to pay off.
        if kernels.cublas.is_some() && shape[1] >= CUBLAS_ATTENTION_ROWS {
            return kernels.matrix_attention([queries, keys, values], out, shape);
        }
        kernels.own_attention([queries, keys, values], out, stats, shape)
    }
}

/// Half storage runs its matrix products on the crate's own kernels or on
/// cuBLAS in the stored format, and its attention on the own kernel.
impl Real for u16 {
    fn attention_backward(
        kernels: &Kernels<Self>,
        inputs: [&In<'_, Self>; 5],
        stats: &mut CudaSlice<f32>,
        gradients: [&mut Out<'_, Self>; 3],
        shape: [usize; 3],
    ) -> Result<(), ComputeError> {
        kernels.own_attention_backward(inputs, stats, gradients, shape)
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
        shape::matmul([x.len(), w.len(), y.len()], sizes[0], sizes[1], sizes[2])
            .map_err(refused)?;
        kernels.cublas_on_halves(cublas, x, w, y, sizes, stored)
    }

    fn attention(
        kernels: &Kernels<Self>,
        qkv: [&In<'_, Self>; 3],
        out: &mut Out<'_, Self>,
        stats: &mut Out<'_>,
        shape: [usize; 4],
    ) -> Result<(), ComputeError> {
        kernels.own_attention(qkv, out, stats, shape)
    }
}

pub(crate) fn refused(BadShape(why): BadShape) -> ComputeError {
    ComputeError::Unsupported(format!("kernel launch refused: {why}"))
}

/// How the two operands of a matrix product are stored.
#[derive(Clone, Copy)]
pub(crate) enum Stored {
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

/// The fewest rows attention gives to cuBLAS.
const CUBLAS_ATTENTION_ROWS: usize = 16;

/// The settings of one optimizer step.
#[derive(Clone, Copy)]
pub(crate) struct Step {
    pub(crate) rate: f32,
    pub(crate) clip: f32,
    /// The bias corrections of the two moments.
    pub(crate) correct: [f32; 2],
    /// The step's number, which seeds the rounding in half storage.
    pub(crate) number: u64,
}

/// The loaded kernels, typed by what they store, and the stream they run on.
pub(crate) struct Kernels<R = f32> {
    stored: PhantomData<R>,
    pub(crate) stream: Arc<CudaStream>,
    matmul: CudaFunction,
    rms_norm: CudaFunction,
    rope: CudaFunction,
    attention: CudaFunction,
    swiglu: CudaFunction,
    add: CudaFunction,
    attention_dq: CudaFunction,
    attention_dkv: CudaFunction,
    rms_norm_bwd: CudaFunction,
    sum_rows: CudaFunction,
    swiglu_bwd: CudaFunction,
    cross_entropy: CudaFunction,
    squares: CudaFunction,
    adamw: CudaFunction,
    to_half: CudaFunction,
    scale: CudaFunction,
    pub(crate) score_gradient: CudaFunction,
    pub(crate) softmax_causal: CudaFunction,
    pub(crate) head_columns: CudaFunction,
    pub(crate) cublas: Option<Cublas>,
}

impl<R: Real> Kernels<R> {
    /// The kernels storing `dtype`, which must be a format `R` holds.
    pub(crate) fn load_storing(runtime: &CudaRuntime, dtype: DType) -> Result<Self, ComputeError> {
        let sources = match dtype {
            DType::F32 => &SOURCES_F32,
            DType::F16 => &SOURCES_F16,
            DType::Bf16 => &SOURCES_BF16,
        };
        let module = runtime.compile_kernels(sources)?.module;
        let load = |name| {
            module
                .load_function(name)
                .map_err(|error| ComputeError::Compilation(error.to_string()))
        };
        Ok(Self {
            stored: PhantomData,
            stream: runtime.default_stream(),
            matmul: load("matmul")?,
            rms_norm: load("rms_norm")?,
            rope: load("rope")?,
            attention: load("attention")?,
            swiglu: load("swiglu")?,
            add: load("add")?,
            attention_dq: load("attention_dq")?,
            attention_dkv: load("attention_dkv")?,
            rms_norm_bwd: load("rms_norm_bwd")?,
            sum_rows: load("sum_rows")?,
            swiglu_bwd: load("swiglu_bwd")?,
            cross_entropy: load("cross_entropy")?,
            squares: load("squares")?,
            adamw: load("adamw")?,
            to_half: load("to_half")?,
            scale: load("scale")?,
            score_gradient: load("score_gradient")?,
            softmax_causal: load("softmax_causal")?,
            head_columns: load("head_columns")?,
            cublas: None,
        })
    }

    /// The kernels storing `dtype`, with their matrix products computed as
    /// `matmul` says; a half `dtype` takes no cuBLAS format but its own.
    pub(crate) fn with_matmul_storing(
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
    pub(crate) fn matmul(
        &self,
        x: &In<'_, R>,
        w: &In<'_, R>,
        y: &mut Out<'_, R>,
        sizes: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError> {
        R::matmul(self, x, w, y, sizes, stored)
    }

    /// Causal attention of the rows after `past` positions; `shape` is
    /// `[past, rows, heads, head_dim]`.
    pub(crate) fn attention(
        &self,
        queries: &In<'_, R>,
        keys: &In<'_, R>,
        values: &In<'_, R>,
        out: &mut Out<'_, R>,
        stats: &mut Out<'_>,
        shape: [usize; 4],
    ) -> Result<(), ComputeError> {
        R::attention(self, [queries, keys, values], out, stats, shape)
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
            shape::matmul(lens, rows, inner, cols).map_err(refused)?;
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

    fn own_attention(
        &self,
        [queries, keys, values]: [&In<'_, R>; 3],
        out: &mut Out<'_, R>,
        stats: &mut Out<'_>,
        [past, rows, heads, head_dim]: [usize; 4],
    ) -> Result<(), ComputeError> {
        let lens = [
            queries.len(),
            keys.len(),
            values.len(),
            out.len(),
            stats.len(),
        ];
        let (grid, [past, heads, head_dim]) =
            shape::attention(lens, past, rows, heads, head_dim).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.attention);
        call.arg(queries);
        call.arg(keys);
        call.arg(values);
        call.arg(out);
        call.arg(stats);
        call.arg(&past);
        call.arg(&heads);
        call.arg(&head_dim);
        launch(&mut call, grid)
    }

    pub(crate) fn rms_norm(
        &self,
        x: &In<'_, R>,
        gain: &In<'_, R>,
        y: &mut Out<'_, R>,
        rows: usize,
        dim: usize,
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), gain.len(), y.len()];
        let (grid, [rows, dim]) = shape::rms_norm(lens, rows, dim).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.rms_norm);
        call.arg(x);
        call.arg(gain);
        call.arg(y);
        call.arg(&rows);
        call.arg(&dim);
        call.arg(&EPS);
        launch(&mut call, grid)
    }

    pub(crate) fn rope(
        &self,
        values: &mut Out<'_, R>,
        [rows, heads, head_dim]: [usize; 3],
        pos0: usize,
        inverse: bool,
    ) -> Result<(), ComputeError> {
        let (grid, [rows, heads, head_dim, pos0]) =
            shape::rope(values.len(), rows, heads, head_dim, pos0).map_err(refused)?;
        let inverse = i32::from(inverse);
        let mut call = self.stream.launch_builder(&self.rope);
        call.arg(values);
        call.arg(&rows).arg(&heads).arg(&head_dim).arg(&pos0);
        call.arg(&ROPE_THETA).arg(&inverse);
        launch(&mut call, grid)
    }

    pub(crate) fn swiglu(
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

    pub(crate) fn add(
        &self,
        x: &mut Out<'_, R>,
        y: &In<'_, R>,
        len: usize,
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), y.len()];
        let (grid, len) = shape::elementwise(&lens, len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.add);
        call.arg(x);
        call.arg(y);
        call.arg(&len);
        launch(&mut call, grid)
    }

    /// The gradients at the queries, keys and values of rows that saw only
    /// each other. `inputs` are `q`, `k`, `v`, the output and its gradient.
    pub(crate) fn attention_backward(
        &self,
        inputs: [&In<'_, R>; 5],
        stats: &mut CudaSlice<f32>,
        gradients: [&mut Out<'_, R>; 3],
        shape: [usize; 3],
    ) -> Result<(), ComputeError> {
        R::attention_backward(self, inputs, stats, gradients, shape)
    }

    /// Who computes the matrix products.
    pub(crate) fn choice(&self) -> Matmul {
        self.cublas
            .as_ref()
            .map_or(Matmul::Kernel, |cublas| cublas.matmul)
    }

    pub(crate) fn own_attention_backward(
        &self,
        inputs: [&In<'_, R>; 5],
        stats: &mut CudaSlice<f32>,
        [dq, dk, dv]: [&mut Out<'_, R>; 3],
        shape: [usize; 3],
    ) -> Result<(), ComputeError> {
        let [q, k, v, _, d_out] = inputs;
        self.attention_dq(inputs, &mut stats.as_view_mut(), dq, shape)?;
        self.attention_dkv([q, k, v, d_out], &stats.as_view(), dk, dv, shape)
    }

    pub(crate) fn attention_dq(
        &self,
        [queries, keys, values, out, d_out]: [&In<'_, R>; 5],
        stats: &mut Out<'_>,
        dq: &mut Out<'_, R>,
        [rows, heads, head_dim]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let lens = [
            queries.len(),
            keys.len(),
            values.len(),
            out.len(),
            d_out.len(),
            dq.len(),
            stats.len(),
        ];
        let (grid, [_, heads, head_dim]) =
            shape::attention_backward(&lens, rows, heads, head_dim).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.attention_dq);
        call.arg(queries);
        call.arg(keys);
        call.arg(values);
        call.arg(out);
        call.arg(d_out);
        call.arg(stats);
        call.arg(dq);
        call.arg(&heads);
        call.arg(&head_dim);
        launch(&mut call, grid)
    }

    pub(crate) fn attention_dkv(
        &self,
        [queries, keys, values, d_out]: [&In<'_, R>; 4],
        stats: &In<'_>,
        dk: &mut Out<'_, R>,
        dv: &mut Out<'_, R>,
        [rows, heads, head_dim]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let lens = [
            queries.len(),
            keys.len(),
            values.len(),
            d_out.len(),
            dk.len(),
            dv.len(),
            stats.len(),
        ];
        let (grid, [rows, heads, head_dim]) =
            shape::attention_backward(&lens, rows, heads, head_dim).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.attention_dkv);
        call.arg(queries);
        call.arg(keys);
        call.arg(values);
        call.arg(d_out);
        call.arg(stats);
        call.arg(dk);
        call.arg(dv);
        call.arg(&rows);
        call.arg(&heads);
        call.arg(&head_dim);
        launch(&mut call, grid)
    }

    pub(crate) fn rms_norm_bwd(
        &self,
        [dy, x, gain]: [&In<'_, R>; 3],
        dx: &mut Out<'_, R>,
        per_row: &mut Out<'_, R>,
        rows: usize,
        dim: usize,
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
        call.arg(&EPS);
        launch(&mut call, grid)
    }

    pub(crate) fn sum_rows(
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

    pub(crate) fn swiglu_bwd(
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

    pub(crate) fn cross_entropy(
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

    pub(crate) fn squares(&self, x: &In<'_, R>, partial: &mut Out<'_>) -> Result<(), ComputeError> {
        let lens = [x.len(), partial.len()];
        let (grid, [len, stretch]) = shape::squares(lens).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.squares);
        call.arg(x);
        call.arg(partial);
        call.arg(&len);
        call.arg(&stretch);
        launch(&mut call, grid)
    }

    /// `parameters` is `[weights, first moment, second moment]`. The targets of
    /// cross entropy are whole numbers below the vocabulary; see
    /// `cross_entropy`.
    pub(crate) fn adamw(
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
        call.arg(&ADAM_BETA1).arg(&ADAM_BETA2);
        call.arg(&ADAM_EPS).arg(&ADAM_WEIGHT_DECAY);
        call.arg(&step.number);
        launch(&mut call, grid)
    }
}

impl Kernels {
    /// The kernels with their matrix products computed as `matmul` says.
    pub(crate) fn with_matmul(runtime: &CudaRuntime, matmul: Matmul) -> Result<Self, ComputeError> {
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
    pub(crate) fn scale(
        &self,
        y: &mut Out<'_>,
        len: usize,
        factor: f32,
    ) -> Result<(), ComputeError> {
        let (grid, len) = shape::elementwise(&[y.len()], len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.scale);
        call.arg(y);
        call.arg(&len).arg(&factor);
        launch(&mut call, grid)
    }
}

/// Launches one of this crate's kernels. Only the methods above and those of
/// `codec_kernels` call it, each with the arguments of its kernel's signature.
#[expect(
    unsafe_code,
    reason = "cudarc's launch is unsafe; `shape` has checked every index bound first"
)]
pub(crate) fn launch(
    call: &mut LaunchArgs<'_>,
    Grid { grid, block }: Grid,
) -> Result<(), ComputeError> {
    let config = LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: 0,
    };
    // SAFETY: the indexing contract of `music_transformer.cu` and `encodec.cu` is
    // that a kernel reads and writes only inside the sizes its `shape`
    // function names: matrices of [rows x inner] and [cols x inner],
    // [rows x width] and [len] buffers, keys and values of positions up to
    // past + rows, three stats per row and head, one value per block of
    // `squares` and two per block of `moments`, and signals of
    // [channels x time]. `cross_entropy` indexes a row of logits by its
    // target, which the trainer takes from codes it has checked to be below
    // the vocabulary. `gather` indexes the signal only below `time`. Each
    // caller has passed the matching `shape` function, which refuses any
    // shorter buffer, any overflow and any size that does not fit the
    // kernel's `int`s, and it pushes exactly the kernel's parameters in order
    // with their C types. Shared memory is declared statically, within the
    // block sizes `shape` returns. Output buffers are distinct `&mut`s, so
    // they alias no input.
    unsafe { call.launch(config) }
        .map(drop)
        .map_err(|error| ComputeError::Launch(error.to_string()))
}
