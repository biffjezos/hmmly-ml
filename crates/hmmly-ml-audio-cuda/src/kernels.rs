//! The kernels only the music models use, beside the shared ones of
//! `hmmly-ml-cuda`, and the one place that launches them.

use std::ops::{Deref, DerefMut};

use cudarc::driver::{CudaFunction, CudaSlice, LaunchArgs, PushKernelArg};
use hmmly_compute::{ComputeError, DType};
use hmmly_compute_cuda::{CudaRuntime, GpuClass, Grid, KernelSources, SourceFile, launched};
use hmmly_ml_audio::model::ROPE_THETA;
pub(crate) use hmmly_ml_cuda::{In, Out, REDUCE, Step, Stored, refused};
use hmmly_ml_cuda::{Kernels as Shared, Matmul, REAL_BF16, REAL_F16, REAL_F32};

use crate::shape;

/// The kernel file with `real.cuh` typing its stored buffers.
macro_rules! sources {
    ($real:ident) => {
        KernelSources {
            entries: &[(
                GpuClass::Pascal,
                SourceFile {
                    name: "music_transformer.cu",
                    text: include_str!("../kernels/music_transformer.cu"),
                },
            )],
            options: &[],
            headers: &[$real, REDUCE],
        }
    };
}

const SOURCES_F32: KernelSources = sources!(REAL_F32);
const SOURCES_F16: KernelSources = sources!(REAL_F16);
const SOURCES_BF16: KernelSources = sources!(REAL_BF16);

/// The storage of a music model's buffers, and the attention that goes with
/// it.
pub(crate) trait Real: hmmly_ml_cuda::Real {
    /// See [`Kernels::attention_backward`].
    fn attention_backward(
        kernels: &Kernels<Self>,
        inputs: [&In<'_, Self>; 5],
        stats: &mut CudaSlice<f32>,
        gradients: [&mut Out<'_, Self>; 3],
        shape: [usize; 3],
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

/// Half storage runs its attention on the own kernel.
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

/// The fewest rows attention gives to cuBLAS.
const CUBLAS_ATTENTION_ROWS: usize = 16;

/// The shared kernels and the music models' own, typed by what they store.
pub(crate) struct Kernels<R = f32> {
    shared: Shared<R>,
    rope: CudaFunction,
    attention: CudaFunction,
    attention_dq: CudaFunction,
    attention_dkv: CudaFunction,
    pub(crate) score_gradient: CudaFunction,
    pub(crate) softmax_causal: CudaFunction,
    pub(crate) head_columns: CudaFunction,
}

impl<R> Deref for Kernels<R> {
    type Target = Shared<R>;

    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}

impl<R> DerefMut for Kernels<R> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.shared
    }
}

impl<R: Real> Kernels<R> {
    /// The kernels storing `dtype`, which must be a format `R` holds, with
    /// their matrix products computed as `matmul` says.
    pub(crate) fn with_matmul_storing(
        runtime: &CudaRuntime,
        matmul: Matmul,
        dtype: DType,
    ) -> Result<Self, ComputeError> {
        // Refuses a `dtype` that `R` does not hold.
        let shared = Shared::with_matmul_storing(runtime, matmul, dtype)?;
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
            shared,
            rope: load("rope")?,
            attention: load("attention")?,
            attention_dq: load("attention_dq")?,
            attention_dkv: load("attention_dkv")?,
            score_gradient: load("score_gradient")?,
            softmax_causal: load("softmax_causal")?,
            head_columns: load("head_columns")?,
        })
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
}

impl Kernels {
    /// The kernels with their matrix products computed as `matmul` says.
    pub(crate) fn with_matmul(runtime: &CudaRuntime, matmul: Matmul) -> Result<Self, ComputeError> {
        Self::with_matmul_storing(runtime, matmul, DType::F32)
    }
}

/// Launches one of this crate's kernels. Only the methods above, `attention`,
/// `codec_kernels` and `spectral` call it, each with the arguments of its
/// kernel's signature.
#[expect(
    unsafe_code,
    reason = "cudarc's launch is unsafe; `shape` has checked every index bound first"
)]
pub(crate) fn launch(call: &mut LaunchArgs<'_>, grid: Grid) -> Result<(), ComputeError> {
    let config = grid.config();
    // SAFETY: the indexing contract of `music_transformer.cu`, `encodec.cu` and
    // `spectral.cu` is that a kernel reads and writes only inside the sizes its
    // `shape` function names: matrices of [rows x inner] and [cols x inner],
    // [rows x width] and [len] buffers, keys and values of positions up to
    // past + rows, three stats per row and head, two values per block of
    // `moments` and signals of [channels x time]. `gather` indexes the signal
    // only below `time`. Each caller has passed the matching `shape` function,
    // which refuses any shorter buffer, any overflow and any size that does not
    // fit the kernel's `int`s, and it pushes exactly the kernel's parameters in
    // order with their C types. Shared memory is declared statically, within
    // the block sizes `shape` returns. Output buffers are distinct `&mut`s, so
    // they alias no input.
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
