//! The embedded kernels and the one place that launches them.

use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaStream, CudaView, CudaViewMut, LaunchArgs, LaunchConfig, PushKernelArg,
};
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::{CudaRuntime, GpuClass, KernelSources, SourceFile};
use hmmly_ml_audio::model::{EPS, ROPE_THETA};
use hmmly_ml_llm_ops::{ADAM_BETA1, ADAM_BETA2, ADAM_EPS, ADAM_WEIGHT_DECAY};

use crate::shape::{self, BadShape, Grid};

const SOURCES: KernelSources = KernelSources {
    entries: &[(
        GpuClass::Pascal,
        SourceFile {
            name: "music_transformer.cu",
            text: include_str!("../kernels/music_transformer.cu"),
        },
    )],
    options: &[],
    headers: &[],
};

pub(crate) type In<'a> = CudaView<'a, f32>;
pub(crate) type Out<'a> = CudaViewMut<'a, f32>;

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

/// The settings of one optimizer step.
#[derive(Clone, Copy)]
pub(crate) struct Step {
    pub(crate) rate: f32,
    pub(crate) clip: f32,
    /// The bias corrections of the two moments.
    pub(crate) correct: [f32; 2],
}

/// The loaded kernels and the stream they run on.
pub(crate) struct Kernels {
    stream: Arc<CudaStream>,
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
}

impl Kernels {
    pub(crate) fn load(runtime: &CudaRuntime) -> Result<Self, ComputeError> {
        let module = runtime.compile_kernels(&SOURCES)?.module;
        let load = |name| {
            module
                .load_function(name)
                .map_err(|error| ComputeError::Compilation(error.to_string()))
        };
        Ok(Self {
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
        })
    }

    pub(crate) fn matmul(
        &self,
        x: &In<'_>,
        w: &In<'_>,
        y: &mut Out<'_>,
        [rows, inner, cols]: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), w.len(), y.len()];
        let (grid, [rows, inner, cols]) =
            shape::matmul(lens, rows, inner, cols).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.matmul);
        let (ta, tb): (i32, i32) = match stored {
            Stored::Layer => (0, 1),
            Stored::Plain => (0, 0),
            Stored::Gradient => (1, 0),
        };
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

    pub(crate) fn rms_norm(
        &self,
        x: &In<'_>,
        gain: &In<'_>,
        y: &mut Out<'_>,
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
        values: &mut Out<'_>,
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

    pub(crate) fn attention(
        &self,
        queries: &In<'_>,
        keys: &In<'_>,
        values: &In<'_>,
        out: &mut Out<'_>,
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

    pub(crate) fn swiglu(
        &self,
        gate: &In<'_>,
        up: &In<'_>,
        y: &mut Out<'_>,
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

    pub(crate) fn add(&self, x: &mut Out<'_>, y: &In<'_>, len: usize) -> Result<(), ComputeError> {
        let lens = [x.len(), y.len()];
        let (grid, len) = shape::elementwise(&lens, len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.add);
        call.arg(x);
        call.arg(y);
        call.arg(&len);
        launch(&mut call, grid)
    }

    pub(crate) fn attention_dq(
        &self,
        [queries, keys, values, out, d_out]: [&In<'_>; 5],
        stats: &mut Out<'_>,
        dq: &mut Out<'_>,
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
        [queries, keys, values, d_out, stats]: [&In<'_>; 5],
        dk: &mut Out<'_>,
        dv: &mut Out<'_>,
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
        [dy, x, gain]: [&In<'_>; 3],
        dx: &mut Out<'_>,
        per_row: &mut Out<'_>,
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
        x: &In<'_>,
        y: &mut Out<'_>,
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
        [dy, gate, up]: [&In<'_>; 3],
        d_gate: &mut Out<'_>,
        d_up: &mut Out<'_>,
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
        [logits, targets, weights]: [&In<'_>; 3],
        d_logits: &mut Out<'_>,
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

    pub(crate) fn squares(&self, x: &In<'_>, partial: &mut Out<'_>) -> Result<(), ComputeError> {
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
        [weights, first, second]: [&mut Out<'_>; 3],
        gradient: &In<'_>,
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
