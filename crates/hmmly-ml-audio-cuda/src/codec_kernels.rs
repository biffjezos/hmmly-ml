//! The embedded `EnCodec` kernels and their launches.

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, PushKernelArg};
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::{CudaRuntime, GpuClass, KernelSources, SourceFile};

use crate::kernels::{In, Out, REDUCE, launch, refused};
use crate::shape;

const SOURCES: KernelSources = KernelSources {
    entries: &[(
        GpuClass::Pascal,
        SourceFile {
            name: "encodec.cu",
            text: include_str!("../kernels/encodec.cu"),
        },
    )],
    options: &[],
    headers: &[REDUCE],
};

/// Values of the input one block of `moments` sums.
const STRETCH: usize = 4096;

pub(crate) struct CodecKernels {
    stream: Arc<CudaStream>,
    gather: CudaFunction,
    overlap: CudaFunction,
    add_rows: CudaFunction,
    moments: CudaFunction,
    group_norm: CudaFunction,
    trim: CudaFunction,
    elu: CudaFunction,
    lstm_step: CudaFunction,
}

impl CodecKernels {
    pub(crate) fn load(runtime: &CudaRuntime) -> Result<Self, ComputeError> {
        let module = runtime.compile_kernels(&SOURCES)?.module;
        let load = |name| {
            module
                .load_function(name)
                .map_err(|error| ComputeError::Compilation(error.to_string()))
        };
        Ok(Self {
            stream: runtime.default_stream(),
            gather: load("gather")?,
            overlap: load("overlap")?,
            add_rows: load("add_rows")?,
            moments: load("moments")?,
            group_norm: load("group_norm")?,
            trim: load("trim")?,
            elu: load("elu")?,
            lstm_step: load("lstm_step")?,
        })
    }

    pub(crate) fn gather(
        &self,
        x: &In<'_>,
        columns: &mut Out<'_>,
        signal: [usize; 4],
        padding: [usize; 3],
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), columns.len()];
        let (grid, args) = shape::gather(lens, signal, padding).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.gather);
        call.arg(x).arg(columns);
        for arg in &args {
            call.arg(arg);
        }
        launch(&mut call, grid)
    }

    pub(crate) fn overlap(
        &self,
        parts: &In<'_>,
        bias: &In<'_>,
        y: &mut Out<'_>,
        sizes: [usize; 5],
    ) -> Result<(), ComputeError> {
        let lens = [parts.len(), bias.len(), y.len()];
        let (grid, args) = shape::overlap(lens, sizes).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.overlap);
        call.arg(parts).arg(bias).arg(y);
        for arg in &args {
            call.arg(arg);
        }
        launch(&mut call, grid)
    }

    pub(crate) fn add_rows(
        &self,
        x: &mut Out<'_>,
        bias: &In<'_>,
        channels: usize,
        time: usize,
    ) -> Result<(), ComputeError> {
        let (grid, [channels, time]) =
            shape::per_channel(x.len(), &[bias.len()], channels, time).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.add_rows);
        call.arg(x).arg(bias);
        call.arg(&channels).arg(&time);
        launch(&mut call, grid)
    }

    /// The number of blocks `moments` sums `len` values in, two sums each.
    pub(crate) fn stretches(len: usize) -> usize {
        len.div_ceil(STRETCH)
    }

    pub(crate) fn moments(
        &self,
        x: &In<'_>,
        sums: &mut CudaSlice<f64>,
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), sums.len()];
        let (grid, [len, stretch]) = shape::moments(lens, STRETCH).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.moments);
        call.arg(x).arg(sums);
        call.arg(&len).arg(&stretch);
        launch(&mut call, grid)
    }

    pub(crate) fn group_norm(
        &self,
        x: &mut Out<'_>,
        [gain, shift]: [&In<'_>; 2],
        [channels, time]: [usize; 2],
        [mean, inverse]: [f32; 2],
    ) -> Result<(), ComputeError> {
        let rows = [gain.len(), shift.len()];
        let (grid, [channels, time]) =
            shape::per_channel(x.len(), &rows, channels, time).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.group_norm);
        call.arg(x).arg(gain).arg(shift);
        call.arg(&channels).arg(&time).arg(&mean).arg(&inverse);
        launch(&mut call, grid)
    }

    pub(crate) fn trim(
        &self,
        x: &In<'_>,
        y: &mut Out<'_>,
        sizes: [usize; 4],
    ) -> Result<(), ComputeError> {
        let lens = [x.len(), y.len()];
        let (grid, args) = shape::trim(lens, sizes).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.trim);
        call.arg(x).arg(y);
        for arg in &args {
            call.arg(arg);
        }
        launch(&mut call, grid)
    }

    pub(crate) fn elu(&self, x: &mut Out<'_>) -> Result<(), ComputeError> {
        let (grid, len) = shape::elementwise(&[x.len()], x.len()).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.elu);
        call.arg(x);
        call.arg(&len);
        launch(&mut call, grid)
    }

    /// `[from_input, hidden, bias]` are the layer's, `state` (the cell) and `out` its
    /// memory and output so far.
    pub(crate) fn lstm_step(
        &self,
        [from_input, hidden, bias]: [&In<'_>; 3],
        state: &mut Out<'_>,
        out: &mut Out<'_>,
        [size, time, t]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let lens = [
            from_input.len(),
            hidden.len(),
            bias.len(),
            state.len(),
            out.len(),
        ];
        let (grid, args) = shape::lstm_step(lens, size, time, t).map_err(refused)?;
        let mut call = self.stream.launch_builder(&self.lstm_step);
        call.arg(from_input).arg(hidden).arg(bias);
        call.arg(state).arg(out);
        for arg in &args {
            call.arg(arg);
        }
        launch(&mut call, grid)
    }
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
