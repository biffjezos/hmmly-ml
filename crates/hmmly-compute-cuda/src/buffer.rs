//! `f32` buffers on the device and transfers to and from them.

use cudarc::driver::{CudaSlice, CudaView, CudaViewMut};
use hmmly_compute::ComputeError;

use crate::CudaRuntime;

fn failed(error: cudarc::driver::DriverError) -> ComputeError {
    ComputeError::Launch(error.to_string())
}

impl CudaRuntime {
    /// A zeroed buffer of `len` values.
    ///
    /// # Errors
    /// [`ComputeError::Launch`] if the driver refuses, for example for lack
    /// of memory.
    pub fn zeros(&self, len: usize) -> Result<CudaSlice<f32>, ComputeError> {
        self.default_stream().alloc_zeros(len).map_err(failed)
    }

    /// A new buffer holding `data`.
    ///
    /// # Errors
    /// As [`CudaRuntime::zeros`].
    pub fn upload(&self, data: &[f32]) -> Result<CudaSlice<f32>, ComputeError> {
        self.default_stream().clone_htod(data).map_err(failed)
    }

    /// Copies `data` into `to`, which must have the same length.
    ///
    /// # Errors
    /// [`ComputeError::Unsupported`] if the lengths differ,
    /// [`ComputeError::Launch`] if the driver refuses.
    pub fn write(&self, data: &[f32], to: &mut CudaViewMut<'_, f32>) -> Result<(), ComputeError> {
        if data.len() != to.len() {
            return Err(ComputeError::Unsupported(
                "a transfer between buffers of different lengths".into(),
            ));
        }
        self.default_stream().memcpy_htod(data, to).map_err(failed)
    }

    /// The values of `from`.
    ///
    /// # Errors
    /// [`ComputeError::Launch`] if the driver refuses.
    pub fn read(&self, from: &CudaView<'_, f32>) -> Result<Vec<f32>, ComputeError> {
        self.default_stream().clone_dtoh(from).map_err(failed)
    }

    /// Sets every value of `buffer` to zero.
    ///
    /// # Errors
    /// [`ComputeError::Launch`] if the driver refuses.
    pub fn clear(&self, buffer: &mut CudaSlice<f32>) -> Result<(), ComputeError> {
        self.default_stream().memset_zeros(buffer).map_err(failed)
    }

    /// Copies `from` into `to` on the device; they must have the same length.
    ///
    /// # Errors
    /// As [`CudaRuntime::write`].
    pub fn copy(
        &self,
        from: &CudaView<'_, f32>,
        to: &mut CudaViewMut<'_, f32>,
    ) -> Result<(), ComputeError> {
        if from.len() != to.len() {
            return Err(ComputeError::Unsupported(
                "a transfer between buffers of different lengths".into(),
            ));
        }
        self.default_stream().memcpy_dtod(from, to).map_err(failed)
    }
}
