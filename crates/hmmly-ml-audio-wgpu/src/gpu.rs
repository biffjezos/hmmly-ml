//! Buffers, dispatches and reading back on one wgpu device.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

use hmmly_compute::{ComputeError, DType};
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_ops::number::{decode, encode, size};

use crate::shape;

fn failed(what: &str, error: impl std::fmt::Display) -> ComputeError {
    ComputeError::Launch(format!("{what}: {error}"))
}

/// The bytes of `values`, as every GPU wgpu runs on reads them.
fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The bytes of a kernel's parameters: up to seven integers, and a float in
/// the eighth word.
pub(crate) fn params(ints: &[usize], float: f32) -> Result<Vec<u8>, ComputeError> {
    let mut bytes = words(ints)?;
    bytes.resize(28.max(bytes.len()), 0);
    bytes.extend_from_slice(&float.to_le_bytes());
    Ok(padded(bytes))
}

/// Integers as a kernel's parameters.
pub(crate) fn words(ints: &[usize]) -> Result<Vec<u8>, ComputeError> {
    let mut bytes = Vec::with_capacity(48);
    for &value in ints {
        let value = u32::try_from(value)
            .map_err(|_| ComputeError::Unsupported("a size is too large".to_owned()))?;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

/// A uniform struct's size is a multiple of 16.
pub(crate) fn padded(mut bytes: Vec<u8>) -> Vec<u8> {
    bytes.resize(bytes.len().next_multiple_of(16), 0);
    bytes
}

/// A compute pipeline for `entry` of `source`.
pub(crate) fn pipeline(device: &wgpu::Device, source: &str, entry: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// The pieces of `rows` rows, each costing `cost` multiplications, that do
/// about `budget` of them.
pub(crate) fn pieces(rows: usize, cost: usize, budget: usize) -> impl Iterator<Item = [usize; 2]> {
    let step = (budget / cost.max(1)).max(1);
    (0..rows)
        .step_by(step)
        .map(move |first| [first, step.min(rows - first)])
}

/// Multiplications one dispatch does, about, so that a browser's watchdog
/// lets it finish.
pub(crate) const WORK_PER_DISPATCH: usize = 1 << 27;
/// Elements one elementwise dispatch changes.
pub(crate) const ELEMENTS_PER_DISPATCH: usize = 1 << 20;

/// Refuses `len` values from the `at`th on of a buffer of `held`.
fn within(held: usize, at: usize, len: usize) -> Result<(), ComputeError> {
    if at.checked_add(len).is_none_or(|end| end > held) {
        return Err(ComputeError::Unsupported(
            "a buffer is too short".to_owned(),
        ));
    }
    Ok(())
}

/// Values a buffer holds in the format of the model, packed as
/// [`wgsl::with_format`] reads them.
#[derive(Clone)]
pub(crate) struct Stored {
    /// The words that hold them.
    pub(crate) words: Values,
    /// How many there are.
    pub(crate) len: usize,
    pub(crate) dtype: DType,
}

/// The values of `dtype` one word holds.
pub(crate) fn per_word(dtype: DType) -> usize {
    4 / size(dtype)
}

/// The words that hold `len` values of `dtype`.
pub(crate) fn words_of(len: usize, dtype: DType) -> usize {
    len.div_ceil(per_word(dtype))
}

/// A device and its queue.
#[derive(Clone)]
pub(crate) struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    /// Bytes of the storage buffers made, for the memory estimates' test.
    #[cfg(test)]
    pub(crate) made: Arc<std::sync::atomic::AtomicU64>,
    /// Held until the last clone of a test's device is dropped.
    #[cfg(test)]
    pub(crate) _turn: Option<Arc<crate::test_device::Turn>>,
}

/// A storage buffer and the number of values it holds. A clone is the same
/// buffer.
#[derive(Clone)]
pub(crate) struct Values {
    buffer: wgpu::Buffer,
    pub(crate) len: usize,
}

impl Gpu {
    /// The device and queue of `device`.
    pub(crate) fn new(device: &WgpuDevice) -> Self {
        Self {
            device: device.device().clone(),
            queue: device.queue().clone(),
            #[cfg(test)]
            made: Arc::default(),
            #[cfg(test)]
            _turn: None,
        }
    }

    fn buffer(&self, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    }

    /// A storage buffer of `len` zeros, which the device must be able to
    /// bind whole.
    pub(crate) fn zeros(&self, len: usize) -> Result<Values, ComputeError> {
        let limits = self.device.limits();
        let bytes = len as u64 * 4;
        if len == 0
            || bytes > limits.max_storage_buffer_binding_size
            || bytes > limits.max_buffer_size
        {
            return Err(ComputeError::Unsupported(format!(
                "the device cannot hold a buffer of {bytes} bytes"
            )));
        }
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        #[cfg(test)]
        self.made
            .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        Ok(Values {
            buffer: self.buffer(bytes, usage),
            len,
        })
    }

    /// A storage buffer holding `values`.
    pub(crate) fn upload(&self, values: &[f32]) -> Result<Values, ComputeError> {
        let buffer = self.zeros(values.len())?;
        self.write(&buffer, values)?;
        Ok(buffer)
    }

    /// A buffer of zeros for `len` values of `dtype`.
    pub(crate) fn stored_zeros(&self, len: usize, dtype: DType) -> Result<Stored, ComputeError> {
        Ok(Stored {
            words: self.zeros(words_of(len, dtype))?,
            len,
            dtype,
        })
    }

    /// A buffer holding `values` rounded to `dtype`.
    pub(crate) fn upload_stored(
        &self,
        values: &[f32],
        dtype: DType,
    ) -> Result<Stored, ComputeError> {
        let stored = self.stored_zeros(values.len(), dtype)?;
        let mut bytes = Vec::with_capacity(stored.words.len * 4);
        for &value in values {
            encode(dtype, value, &mut bytes);
        }
        bytes.resize(stored.words.len * 4, 0);
        self.queue.write_buffer(&stored.words.buffer, 0, &bytes);
        Ok(stored)
    }

    /// A buffer of integers.
    pub(crate) fn upload_words(&self, values: &[usize]) -> Result<Values, ComputeError> {
        let buffer = self.zeros(values.len())?;
        self.queue.write_buffer(&buffer.buffer, 0, &words(values)?);
        Ok(buffer)
    }

    /// The values of `stored`, widened.
    pub(crate) async fn download_stored(&self, stored: &Stored) -> Result<Vec<f32>, ComputeError> {
        // The words' bits arrive unchanged through the floats.
        let words = self.download(&stored.words).await?;
        let bytes = bytes_of(&words);
        Ok(bytes
            .chunks_exact(size(stored.dtype))
            .take(stored.len)
            .map(|value| decode(stored.dtype, value))
            .collect())
    }

    /// Writes `values` to the start of `to`.
    pub(crate) fn write(&self, to: &Values, values: &[f32]) -> Result<(), ComputeError> {
        self.write_at(to, 0, values)
    }

    /// Writes `values` to `to`, from its `at`th on.
    pub(crate) fn write_at(
        &self,
        to: &Values,
        at: usize,
        values: &[f32],
    ) -> Result<(), ComputeError> {
        within(to.len, at, values.len())?;
        self.queue
            .write_buffer(&to.buffer, at as u64 * 4, &bytes_of(values));
        Ok(())
    }

    /// Copies the first `len` values of `from` to `to`, from its `at`th on.
    pub(crate) fn copy(
        &self,
        from: &Values,
        to: &Values,
        at: usize,
        len: usize,
    ) -> Result<(), ComputeError> {
        self.copy_range((from, 0), (to, at), len)
    }

    /// Copies `len` values from one place of a buffer to one of another.
    pub(crate) fn copy_range(
        &self,
        (from, start): (&Values, usize),
        (to, at): (&Values, usize),
        len: usize,
    ) -> Result<(), ComputeError> {
        within(from.len, start, len)?;
        within(to.len, at, len)?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(
            &from.buffer,
            start as u64 * 4,
            &to.buffer,
            at as u64 * 4,
            len as u64 * 4,
        );
        self.queue.submit([encoder.finish()]);
        Ok(())
    }

    /// Sets all of `values` to zero.
    pub(crate) fn clear(&self, values: &Values) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.clear_buffer(&values.buffer, 0, None);
        self.queue.submit([encoder.finish()]);
    }

    /// Runs `groups` workgroups of `pipeline` with the uniform `params` and
    /// the storage buffers, bound from binding 1 on.
    pub(crate) fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        params: &[u8],
        storage: &[(u32, &Values)],
        [x, y]: [u32; 2],
    ) {
        let uniform = self.buffer(
            params.len() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        self.queue.write_buffer(&uniform, 0, params);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }];
        entries.extend(
            storage
                .iter()
                .map(|&(binding, values)| wgpu::BindGroupEntry {
                    binding,
                    resource: values.buffer.as_entire_binding(),
                }),
        );
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        self.queue.submit([encoder.finish()]);
    }

    /// The values of `values`, once the device has computed them.
    pub(crate) async fn download(&self, values: &Values) -> Result<Vec<f32>, ComputeError> {
        self.download_first(values, values.len).await
    }

    /// The first `len` of `values`.
    pub(crate) async fn download_first(
        &self,
        values: &Values,
        len: usize,
    ) -> Result<Vec<f32>, ComputeError> {
        if len == 0 || len > values.len {
            return Err(ComputeError::Unsupported(
                "a buffer is too short".to_owned(),
            ));
        }
        let bytes = len as u64 * 4;
        let staging = self.buffer(
            bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&values.buffer, 0, &staging, 0, bytes);
        self.queue.submit([encoder.finish()]);

        let mapped = Signal::default();
        let signal = mapped.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| signal.set(result));
        // Natively this runs the callback. A browser refuses to wait: its
        // event loop runs the callback while the future is pending.
        #[cfg(not(target_arch = "wasm32"))]
        {
            // So that other devices get their work before this one is
            // waited for.
            yield_once().await;
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| failed("waiting for the device", error))?;
        }
        mapped
            .await
            .map_err(|error| failed("reading back", error))?;
        let view = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|error| failed("reading back", error))?;
        let out = view
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        drop(view);
        staging.unmap();
        Ok(out)
    }

    /// `y[rows, cols] = x[rows, inner] * w[cols, inner]^T` with the shared
    /// kernel `matmul`, in pieces of about `budget` multiplications.
    pub(crate) fn matmul(
        &self,
        matmul: &wgpu::ComputePipeline,
        budget: usize,
        [x, w, y]: [&Values; 3],
        sizes: [usize; 3],
    ) -> Result<(), ComputeError> {
        self.product(matmul, budget, [x, y], (w, w.len), sizes, [false, false])
    }

    /// [`Self::matmul`], reading `x` as `[inner, rows]` or `w` as
    /// `[inner, cols]` where `transposed` says so.
    pub(crate) fn product(
        &self,
        matmul: &wgpu::ComputePipeline,
        budget: usize,
        [x, y]: [&Values; 2],
        (w, w_len): (&Values, usize),
        [rows, inner, cols]: [usize; 3],
        [x_transposed, w_transposed]: [bool; 2],
    ) -> Result<(), ComputeError> {
        let (x_row, x_inner) = if x_transposed { (1, rows) } else { (inner, 1) };
        let (w_col, w_inner) = if w_transposed { (1, cols) } else { (inner, 1) };
        for [first, count] in pieces(rows, inner.saturating_mul(cols), budget) {
            let groups = shape::matmul([x.len, w_len, y.len], [first, count], inner, cols)?;
            let p = words(&[first, count, inner, cols, x_row, x_inner, w_col, w_inner])?;
            self.dispatch(matmul, &p, &[(1, x), (2, w), (3, y)], groups);
        }
        Ok(())
    }

    /// `x += y` over the first `len` values with the shared kernel `add`.
    pub(crate) fn add(
        &self,
        add: &wgpu::ComputePipeline,
        x: &Values,
        y: &Values,
        len: usize,
    ) -> Result<(), ComputeError> {
        for [first, count] in pieces(len, 1, ELEMENTS_PER_DISPATCH) {
            let groups = shape::elementwise(&[x.len, y.len], [first, count])?;
            let p = params(&[first, count], 0.0)?;
            self.dispatch(add, &p, &[(1, x), (2, y)], groups);
        }
        Ok(())
    }

    /// Runs `work` and turns a validation or memory error of the device into
    /// an error, instead of wgpu's panic.
    pub(crate) async fn guarded<T, E>(
        &self,
        device: impl FnOnce(ComputeError) -> E,
        work: impl Future<Output = Result<T, E>>,
    ) -> Result<T, E> {
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = work.await;
        let invalid = validation.pop().await;
        let exhausted = memory.pop().await;
        if let Some(error) = invalid.or(exhausted) {
            return Err(device(failed("the device refused", error)));
        }
        result
    }
}

/// Pending once, then ready.
#[cfg(not(target_arch = "wasm32"))]
async fn yield_once() {
    let mut yielded = false;
    std::future::poll_fn(|context| {
        if std::mem::replace(&mut yielded, true) {
            return Poll::Ready(());
        }
        context.waker().wake_by_ref();
        Poll::Pending
    })
    .await;
}

/// Runs `futures` at once, on the caller's thread, and returns their results
/// in order. Each is run to its end, whatever the others return.
pub(crate) async fn join_all<F: Future>(futures: impl IntoIterator<Item = F>) -> Vec<F::Output> {
    let mut running: Vec<_> = futures
        .into_iter()
        .map(|future| (Box::pin(future), None))
        .collect();
    std::future::poll_fn(|context| {
        let mut pending = false;
        for (future, output) in &mut running {
            if output.is_none() {
                match future.as_mut().poll(context) {
                    Poll::Ready(value) => *output = Some(value),
                    Poll::Pending => pending = true,
                }
            }
        }
        if pending {
            Poll::Pending
        } else {
            Poll::Ready(())
        }
    })
    .await;
    running
        .into_iter()
        .filter_map(|(_, output)| output)
        .collect()
}

type Outcome = Result<(), wgpu::BufferAsyncError>;

/// The result of a callback, awaited.
#[derive(Clone, Default)]
struct Signal(Arc<Mutex<(Option<Outcome>, Option<Waker>)>>);

impl Signal {
    fn set(&self, outcome: Outcome) {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        state.0 = Some(outcome);
        if let Some(waker) = state.1.take() {
            waker.wake();
        }
    }
}

impl Future for Signal {
    type Output = Outcome;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Outcome> {
        let mut state = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(outcome) = state.0.take() {
            return Poll::Ready(outcome);
        }
        state.1 = Some(context.waker().clone());
        Poll::Pending
    }
}

#[cfg(test)]
mod tests {
    use pollster::block_on;

    use super::*;
    use crate::test_device::gpu;

    #[test]
    fn an_odd_number_of_halves_comes_back() {
        let gpu = gpu();
        for dtype in [DType::F16, DType::Bf16] {
            let values = [1.0, -2.5, 0.0, 1024.0, -0.125];
            let stored = gpu.upload_stored(&values, dtype).unwrap();
            assert_eq!(stored.words.len, 3);
            let found = block_on(gpu.download_stored(&stored)).unwrap();
            assert_eq!(found.len(), values.len());
            assert!(
                found
                    .iter()
                    .zip(values)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}
