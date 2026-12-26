//! The language model's own kernels, beside the shared ones of
//! `hmmly-ml-cuda`, and the one place that launches them.

use hmmly_ml_ops::wgsl::MAX_HEAD_DIM;
use std::ops::Deref;

use cudarc::driver::{CudaFunction, CudaSlice, LaunchArgs, PushKernelArg};
use hmmly_compute::{ComputeError, DType};
use hmmly_compute_cuda::{CudaRuntime, GpuClass, Grid, KernelSources, SourceFile, launched};
use hmmly_ml_cuda::{Cublas, Kernels as Shared, Matmul, refused};
use hmmly_ml_ops::Activation;

use crate::shape::{self, Attention, WARP};

/// Elements of a head each lane of an attention kernel holds, the
/// `MAX_LANE_ELEMS` of `llm.cu`.
macro_rules! max_lane_elems {
    () => {
        8
    };
}

/// The kernels drop whatever of a head is past what their lanes hold, so no
/// head that `hmmly_ml_llm::gpu` lets through may be.
const _: () = assert!(MAX_HEAD_DIM <= max_lane_elems!() * WARP);

const SOURCES: KernelSources = KernelSources {
    entries: &[(
        GpuClass::Pascal,
        SourceFile {
            name: "llm.cu",
            text: concat!(
                "#define MAX_LANE_ELEMS ",
                max_lane_elems!(),
                "\n",
                include_str!("../kernels/llm.cu")
            ),
        },
    )],
    options: &[],
    headers: &[],
};

/// A buffer on the card.
type Buffer = CudaSlice<f32>;

/// The shared kernels and the language model's own.
pub(crate) struct Kernels {
    shared: Shared,
    gather: CudaFunction,
    scatter_add: CudaFunction,
    rope: CudaFunction,
    geglu: CudaFunction,
    geglu_bwd: CudaFunction,
    squared_relu: CudaFunction,
    squared_relu_bwd: CudaFunction,
    attention_forward: CudaFunction,
    attention_backward_rows: CudaFunction,
    attention_backward_keys: CudaFunction,
}

impl Deref for Kernels {
    type Target = Shared;

    fn deref(&self) -> &Shared {
        &self.shared
    }
}

impl Kernels {
    /// Compiles everything. The matrix products are computed as `matmul` says,
    /// the own kernel in the tile `variant` of the card's class.
    pub(crate) fn new(
        runtime: &CudaRuntime,
        matmul: Matmul,
        variant: Option<&str>,
    ) -> Result<Self, ComputeError> {
        let mut shared = Shared::load_variant(runtime, DType::F32, variant)?;
        shared.cublas = Cublas::new(runtime, matmul)?;
        let module = runtime.compile_kernels(&SOURCES)?.module;
        let load = |name| {
            module
                .load_function(name)
                .map_err(|error| ComputeError::Compilation(error.to_string()))
        };
        Ok(Self {
            shared,
            gather: load("gather")?,
            scatter_add: load("scatter_add")?,
            rope: load("rope")?,
            geglu: load("geglu")?,
            geglu_bwd: load("geglu_bwd")?,
            squared_relu: load("squared_relu")?,
            squared_relu_bwd: load("squared_relu_bwd")?,
            attention_forward: load("attention_forward")?,
            attention_backward_rows: load("attention_backward_rows")?,
            attention_backward_keys: load("attention_backward_keys")?,
        })
    }

    /// The rows of `table[vocab, hidden]` that the first `rows` ids name.
    pub(crate) fn gather(
        &self,
        table: &Buffer,
        ids: &CudaSlice<u32>,
        out: &mut Buffer,
        [rows, vocab, hidden]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let lens = [table.len(), ids.len(), out.len()];
        let (grid, [rows, vocab, hidden]) =
            shape::lookup(lens, rows, vocab, hidden).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.gather);
        call.arg(table).arg(ids).arg(out);
        call.arg(&rows).arg(&vocab).arg(&hidden);
        launch(&mut call, grid)
    }

    /// Adds `gradient[rows, hidden]` to the rows of `table` its ids name.
    pub(crate) fn scatter_add(
        &self,
        ids: &CudaSlice<u32>,
        gradient: &Buffer,
        table: &mut Buffer,
        [rows, vocab, hidden]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let lens = [table.len(), ids.len(), gradient.len()];
        let (grid, [rows, vocab, hidden]) =
            shape::lookup(lens, rows, vocab, hidden).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.scatter_add);
        call.arg(ids).arg(gradient).arg(table);
        call.arg(&rows).arg(&vocab).arg(&hidden);
        launch(&mut call, grid)
    }

    /// Rotates `x[rows, heads, head_dim]` in place, or back.
    pub(crate) fn rope(
        &self,
        x: &mut Buffer,
        [rows, heads, head_dim]: [usize; 3],
        theta: f32,
        inverse: bool,
    ) -> Result<(), ComputeError> {
        let (grid, [rows, heads, head_dim]) =
            shape::rope(x.len(), rows, heads, head_dim).map_err(refused)?;
        let inverse = i32::from(inverse);
        let mut call = self.stream.launch_builder(&self.rope);
        call.arg(x);
        call.arg(&rows).arg(&heads).arg(&head_dim);
        call.arg(&theta).arg(&inverse);
        launch(&mut call, grid)
    }

    /// The feed-forward's activation over `len` values. `up` is read only by a
    /// gated one.
    pub(crate) fn activation(
        &self,
        activation: Activation,
        gate: &Buffer,
        up: Option<&Buffer>,
        out: &mut Buffer,
        len: usize,
    ) -> Result<(), ComputeError> {
        let needs_up = || ComputeError::Unsupported("a gated activation without up".into());
        match activation {
            Activation::SwiGlu => {
                let up = up.ok_or_else(needs_up)?;
                self.shared
                    .swiglu(&gate.as_view(), &up.as_view(), &mut out.as_view_mut(), len)
            }
            Activation::GeGlu => {
                let up = up.ok_or_else(needs_up)?;
                let lens = [gate.len(), up.len(), out.len()];
                let (grid, len) = hmmly_ml_cuda::shape::elementwise(&lens, len).map_err(refused)?;
                let mut call = self.stream.launch_builder(&self.geglu);
                call.arg(gate).arg(up).arg(out).arg(&len);
                launch(&mut call, grid)
            }
            Activation::SquaredRelu => {
                let lens = [gate.len(), out.len()];
                let (grid, len) = hmmly_ml_cuda::shape::elementwise(&lens, len).map_err(refused)?;
                let mut call = self.stream.launch_builder(&self.squared_relu);
                call.arg(gate).arg(out).arg(&len);
                launch(&mut call, grid)
            }
        }
    }

    /// The gradients of [`Self::activation`] at `gate` and, gated, at `up`.
    pub(crate) fn activation_backward(
        &self,
        activation: Activation,
        [dy, gate]: [&Buffer; 2],
        up: Option<&Buffer>,
        d_gate: &mut Buffer,
        d_up: Option<&mut Buffer>,
        len: usize,
    ) -> Result<(), ComputeError> {
        if activation == Activation::SquaredRelu {
            let lens = [dy.len(), gate.len(), d_gate.len()];
            let (grid, len) = hmmly_ml_cuda::shape::elementwise(&lens, len).map_err(refused)?;
            let mut call = self.stream.launch_builder(&self.squared_relu_bwd);
            call.arg(dy).arg(gate).arg(d_gate).arg(&len);
            return launch(&mut call, grid);
        }
        let (Some(up), Some(d_up)) = (up, d_up) else {
            return Err(ComputeError::Unsupported(
                "a gated activation without up".into(),
            ));
        };
        if activation == Activation::SwiGlu {
            return self.shared.swiglu_bwd(
                [&dy.as_view(), &gate.as_view(), &up.as_view()],
                &mut d_gate.as_view_mut(),
                &mut d_up.as_view_mut(),
                len,
            );
        }
        let lens = [dy.len(), gate.len(), up.len(), d_gate.len(), d_up.len()];
        let (grid, len) = hmmly_ml_cuda::shape::elementwise(&lens, len).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.geglu_bwd);
        call.arg(dy).arg(gate).arg(up);
        call.arg(d_gate).arg(d_up).arg(&len);
        launch(&mut call, grid)
    }

    /// Causal attention within a window of `shape.band`, keeping the weights
    /// in `table` for the backward pass.
    pub(crate) fn attention(
        &self,
        [q, k, v]: [&Buffer; 3],
        out: &mut Buffer,
        table: &mut Buffer,
        shape: Attention,
    ) -> Result<(), ComputeError> {
        let lens = [q.len(), k.len(), v.len(), out.len(), table.len()];
        let (grid, [rows, heads, kv_heads, head_dim, band]) =
            shape.forward(lens).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.attention_forward);
        call.arg(q).arg(k).arg(v).arg(out).arg(table);
        call.arg(&rows).arg(&heads).arg(&kv_heads);
        call.arg(&head_dim).arg(&band);
        launch(&mut call, grid)
    }

    /// The gradients at the queries, keys and values, from the output's.
    /// `per_row` holds one value per head and row between its two passes.
    pub(crate) fn attention_backward(
        &self,
        [d_out, q, k, v, table]: [&Buffer; 5],
        [dq, dk, dv]: [&mut Buffer; 3],
        per_row: &mut Buffer,
        shape: Attention,
    ) -> Result<(), ComputeError> {
        let lens = [
            d_out.len(),
            q.len(),
            k.len(),
            v.len(),
            table.len(),
            dq.len(),
            per_row.len(),
        ];
        let (grid, [rows, heads, kv_heads, head_dim, band]) =
            shape.backward_rows(lens).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.attention_backward_rows);
        call.arg(d_out).arg(q).arg(k).arg(v).arg(table);
        call.arg(dq).arg(&mut *per_row);
        call.arg(&rows).arg(&heads).arg(&kv_heads);
        call.arg(&head_dim).arg(&band);
        launch(&mut call, grid)?;

        let lens = [
            d_out.len(),
            q.len(),
            v.len(),
            table.len(),
            per_row.len(),
            dk.len(),
            dv.len(),
        ];
        let (grid, [rows, heads, kv_heads, head_dim, band]) =
            shape.backward_keys(lens).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.attention_backward_keys);
        call.arg(d_out).arg(q).arg(v).arg(table).arg(&*per_row);
        call.arg(dk).arg(dv);
        call.arg(&rows).arg(&heads).arg(&kv_heads);
        call.arg(&head_dim).arg(&band);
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
    // SAFETY: the indexing contract of `llm.cu` is that a kernel reads and
    // writes only inside the sizes its `shape` function names: tables of
    // [vocab x hidden] with ids checked against the vocabulary, [rows x width]
    // and [len] buffers, attention weights of [heads x rows x band] and one
    // value per head and row, with keys only of rows below `rows`. Each method
    // has passed the matching `shape` function, which refuses any shorter
    // buffer, any overflow and any size that does not fit the kernel's `int`s,
    // and heads wider than a lane's arrays; it pushes exactly the kernel's
    // parameters in order with their C types. No kernel declares shared memory.
    // Output buffers are distinct `&mut`s, so they alias no input.
    launched(unsafe { call.launch(config) })
}

#[cfg(test)]
mod compile {
    use super::*;

    #[test]
    #[ignore = "requires NVRTC"]
    fn every_kernel_file_compiles() {
        hmmly_compute_cuda::check_every_class(&[SOURCES]).unwrap();
    }
}
