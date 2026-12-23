//! The embedded kernels and the one place that launches them.

use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaViewMut, LaunchArgs, LaunchConfig, PushKernelArg,
};
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::{CudaRuntime, GpuClass, KernelSources, SourceFile};

use crate::shape::{self, BadShape, Grid};

const SOURCES: KernelSources = KernelSources {
    entries: &[(
        GpuClass::Pascal,
        SourceFile {
            name: "full_song.cu",
            text: include_str!("../kernels/full_song.cu"),
        },
    )],
    options: &[],
    headers: &[],
};

/// Added to the mean square before the square root of a normalisation.
const EPS: f32 = 1e-6;
/// The base of the rotary frequencies.
const THETA: f32 = 10_000.0;

fn refused(BadShape(why): BadShape) -> ComputeError {
    ComputeError::Unsupported(format!("kernel launch refused: {why}"))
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
            matmul: load("matmul_t")?,
            rms_norm: load("rms_norm")?,
            rope: load("rope")?,
            attention: load("attention")?,
            swiglu: load("swiglu")?,
            add: load("add")?,
        })
    }

    pub(crate) fn matmul(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        y: &mut CudaViewMut<'_, f32>,
        [rows, inner, cols]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), w.len(), y.len()];
        let (grid, [rows, inner, cols]) =
            shape::matmul(lens, rows, inner, cols).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.matmul);
        call.arg(x).arg(w).arg(y);
        call.arg(&rows).arg(&inner).arg(&cols);
        launch(&mut call, grid)
    }

    pub(crate) fn rms_norm(
        &self,
        x: &CudaSlice<f32>,
        gain: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        dim: usize,
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), gain.len(), y.len()];
        let (grid, [rows, dim]) = shape::rms_norm(lens, rows, dim).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.rms_norm);
        call.arg(x).arg(gain).arg(y);
        call.arg(&rows).arg(&dim).arg(&EPS);
        launch(&mut call, grid)
    }

    pub(crate) fn rope(
        &self,
        values: &mut CudaViewMut<'_, f32>,
        rows: usize,
        heads: usize,
        head_dim: usize,
        pos0: usize,
    ) -> Result<(), ComputeError> {
        let (grid, [rows, heads, head_dim, pos0]) =
            shape::rope(values.len(), rows, heads, head_dim, pos0).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.rope);
        call.arg(values);
        call.arg(&rows)
            .arg(&heads)
            .arg(&head_dim)
            .arg(&pos0)
            .arg(&THETA);
        launch(&mut call, grid)
    }

    pub(crate) fn attention(
        &self,
        queries: &CudaSlice<f32>,
        keys: &CudaSlice<f32>,
        values: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        [past, rows, heads, head_dim]: [usize; 4],
    ) -> Result<(), ComputeError> {
        let lens = [queries.len(), keys.len(), values.len(), out.len()];
        let (grid, [past, heads, head_dim]) =
            shape::attention(lens, past, rows, heads, head_dim).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.attention);
        call.arg(queries).arg(keys).arg(values).arg(out);
        call.arg(&past).arg(&heads).arg(&head_dim);
        launch(&mut call, grid)
    }

    pub(crate) fn swiglu(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        len: usize,
    ) -> Result<(), ComputeError> {
        let (grid, len) =
            shape::elementwise(&[gate.len(), up.len(), y.len()], len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.swiglu);
        call.arg(gate).arg(up).arg(y);
        call.arg(&len);
        launch(&mut call, grid)
    }

    pub(crate) fn add(
        &self,
        x: &mut CudaSlice<f32>,
        y: &CudaSlice<f32>,
        len: usize,
    ) -> Result<(), ComputeError> {
        let (grid, len) = shape::elementwise(&[x.len(), y.len()], len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.add);
        call.arg(x).arg(y);
        call.arg(&len);
        launch(&mut call, grid)
    }
}

/// Launches one of this module's kernels. Private: only the methods above
/// call it, each with the arguments of its kernel's signature.
#[expect(
    unsafe_code,
    reason = "cudarc's launch is unsafe; `shape` has checked every index bound first"
)]
fn launch(call: &mut LaunchArgs<'_>, Grid { grid, block }: Grid) -> Result<(), ComputeError> {
    let config = LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: 0,
    };
    // SAFETY: the indexing contract of `full_song.cu` is that a kernel reads
    // and writes only inside [rows x inner], [cols x inner], [rows x width]
    // or [len] of its buffers, and keys and values of positions up to
    // past + rows. Each caller has passed the matching `shape` function,
    // which refuses any shorter buffer, any overflow and any size that does
    // not fit the kernel's `int`s, and it pushes exactly the kernel's
    // parameters in order with their C types. Shared memory is declared
    // statically, within the block sizes `shape` returns. Output buffers are
    // distinct `&mut`s, so they alias no input.
    unsafe { call.launch(config) }
        .map(drop)
        .map_err(|error| ComputeError::Launch(error.to_string()))
}
