//! Buffers, dispatches and reading back on one wgpu device.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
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
pub fn params(ints: &[usize], float: f32) -> Result<Vec<u8>, ComputeError> {
    let mut bytes = words(ints)?;
    bytes.resize(28.max(bytes.len()), 0);
    bytes.extend_from_slice(&float.to_le_bytes());
    Ok(padded(bytes))
}

/// Integers as a kernel's parameters.
pub fn words(ints: &[usize]) -> Result<Vec<u8>, ComputeError> {
    let mut bytes = Vec::with_capacity(48);
    for &value in ints {
        let value = u32::try_from(value)
            .map_err(|_| ComputeError::Unsupported("a size is too large".to_owned()))?;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

/// A uniform struct's size is a multiple of 16.
#[must_use]
pub fn padded(mut bytes: Vec<u8>) -> Vec<u8> {
    bytes.resize(bytes.len().next_multiple_of(16), 0);
    bytes
}

/// A compute pipeline for `entry` of `source`.
#[must_use]
pub fn pipeline(device: &wgpu::Device, source: &str, entry: &str) -> wgpu::ComputePipeline {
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
pub fn pieces(rows: usize, cost: usize, budget: usize) -> impl Iterator<Item = [usize; 2]> {
    let step = (budget / cost.max(1)).max(1);
    (0..rows)
        .step_by(step)
        .map(move |first| [first, step.min(rows - first)])
}

/// Multiplications one dispatch does, about, so that a browser's watchdog
/// lets it finish.
pub const WORK_PER_DISPATCH: usize = 1 << 27;
/// Dispatches to hand to [`Gpu::set_batch`] for work of many small ones.
pub const DISPATCHES_PER_SUBMIT: usize = 32;
/// Elements one elementwise dispatch changes.
pub const ELEMENTS_PER_DISPATCH: usize = 1 << 20;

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
/// [`wgsl::with_format`](hmmly_ml_ops::wgsl::with_format) reads them.
#[derive(Clone)]
pub struct Stored {
    /// The words that hold them.
    pub words: Values,
    /// How many there are.
    pub len: usize,
    /// The format they are held in.
    pub dtype: DType,
}

/// The values of `dtype` one word holds.
#[must_use]
pub fn per_word(dtype: DType) -> usize {
    4 / size(dtype)
}

/// The words that hold `len` values of `dtype`.
#[must_use]
pub fn words_of(len: usize, dtype: DType) -> usize {
    len.div_ceil(per_word(dtype))
}

/// A device and its queue. Clones share both, and what is waiting to be
/// submitted.
#[derive(Clone)]
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    batch: Arc<Mutex<Batch>>,
    made: Arc<AtomicU64>,
    /// Dispatches encoded and command buffers submitted.
    run: Arc<[AtomicU64; 2]>,
    /// Kept until the last clone is dropped.
    _guard: Option<Guard>,
}

/// Something that lives as long as a [`Gpu`].
type Guard = Arc<dyn std::any::Any + Send + Sync>;

/// Commands not yet submitted, the uniform buffers they bind, which are
/// written again after the next submission, and the storage buffers to free
/// once it is done.
struct Batch {
    encoder: Option<wgpu::CommandEncoder>,
    dispatches: usize,
    limit: usize,
    uniforms: Vec<wgpu::Buffer>,
    dropped: Vec<wgpu::Buffer>,
}

/// A storage buffer, freed when its last [`Values`] goes. A browser's `wgpu`
/// does not free a dropped buffer itself: it stays on the card until the page
/// collects its garbage, which does not see the card's memory fill up.
struct Owned {
    buffer: wgpu::Buffer,
    batch: Arc<Mutex<Batch>>,
}

impl std::ops::Deref for Owned {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        let mut batch = self.batch.lock().unwrap_or_else(PoisonError::into_inner);
        // Commands that wait may still use it.
        if batch.encoder.is_none() {
            self.buffer.destroy();
        } else {
            batch.dropped.push(self.buffer.clone());
        }
    }
}

/// The bytes of a kernel's parameters, at most.
const UNIFORM_BYTES: u64 = 64;

/// A storage buffer and the number of values it holds. A clone is the same
/// buffer.
#[derive(Clone)]
pub struct Values {
    buffer: Arc<Owned>,
    /// The values it holds, as the checks of [`crate::shape`] count them.
    pub len: usize,
}

impl Gpu {
    /// The device and queue of `device`.
    #[must_use]
    pub fn new(device: &WgpuDevice) -> Self {
        Self::of(device.device().clone(), device.queue().clone(), None)
    }

    pub(crate) fn of(device: wgpu::Device, queue: wgpu::Queue, guard: Option<Guard>) -> Self {
        let batch = Batch {
            encoder: None,
            dispatches: 0,
            limit: 1,
            uniforms: Vec::new(),
            dropped: Vec::new(),
        };
        Self {
            device,
            queue,
            batch: Arc::new(Mutex::new(batch)),
            made: Arc::default(),
            run: Arc::default(),
            _guard: guard,
        }
    }

    /// Submits up to `dispatches` dispatches together instead of each by
    /// itself. A submission costs about as much as a small dispatch, and one
    /// that runs too long is stopped by the system.
    pub fn set_batch(&self, dispatches: usize) {
        let mut batch = self.batch();
        self.submit(&mut batch);
        batch.limit = dispatches.max(1);
    }

    /// The device, to compile pipelines on.
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Counts the bytes of the storage buffers made, for as long as it is
    /// held, whether the device still is or not.
    #[must_use]
    pub fn made(&self) -> Arc<AtomicU64> {
        self.made.clone()
    }

    /// The dispatches encoded and the command buffers submitted so far.
    #[must_use]
    pub fn counts(&self) -> [u64; 2] {
        [0, 1].map(|at| self.run[at].load(Ordering::Relaxed))
    }

    fn batch(&self) -> MutexGuard<'_, Batch> {
        self.batch.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn submit(&self, batch: &mut Batch) {
        if let Some(encoder) = batch.encoder.take() {
            self.queue.submit([encoder.finish()]);
            self.run[1].fetch_add(1, Ordering::Relaxed);
        }
        batch.dispatches = 0;
        for buffer in batch.dropped.drain(..) {
            buffer.destroy();
        }
    }

    /// Submits what is waiting.
    pub fn flush(&self) {
        self.submit(&mut self.batch());
    }

    fn encoder<'a>(&self, batch: &'a mut Batch) -> &'a mut wgpu::CommandEncoder {
        batch.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None })
        })
    }

    /// A write to the queue runs before the next submission, so what waits
    /// goes first.
    fn write_bytes(&self, to: &wgpu::Buffer, at: u64, bytes: &[u8]) {
        self.flush();
        self.queue.write_buffer(to, at, bytes);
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
    pub fn zeros(&self, len: usize) -> Result<Values, ComputeError> {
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
        self.made.fetch_add(bytes, Ordering::Relaxed);
        Ok(Values {
            buffer: Arc::new(Owned {
                buffer: self.buffer(bytes, usage),
                batch: self.batch.clone(),
            }),
            len,
        })
    }

    /// A storage buffer holding `values`.
    pub fn upload(&self, values: &[f32]) -> Result<Values, ComputeError> {
        let buffer = self.zeros(values.len())?;
        self.write(&buffer, values)?;
        Ok(buffer)
    }

    /// A buffer of zeros for `len` values of `dtype`.
    pub fn stored_zeros(&self, len: usize, dtype: DType) -> Result<Stored, ComputeError> {
        Ok(Stored {
            words: self.zeros(words_of(len, dtype))?,
            len,
            dtype,
        })
    }

    /// A buffer holding `values` rounded to `dtype`.
    pub fn upload_stored(&self, values: &[f32], dtype: DType) -> Result<Stored, ComputeError> {
        let stored = self.stored_zeros(values.len(), dtype)?;
        let mut bytes = Vec::with_capacity(stored.words.len * 4);
        for &value in values {
            encode(dtype, value, &mut bytes);
        }
        bytes.resize(stored.words.len * 4, 0);
        self.write_bytes(&stored.words.buffer, 0, &bytes);
        Ok(stored)
    }

    /// A buffer of integers.
    pub fn upload_words(&self, values: &[usize]) -> Result<Values, ComputeError> {
        let buffer = self.zeros(values.len())?;
        self.write_bytes(&buffer.buffer, 0, &words(values)?);
        Ok(buffer)
    }

    /// Writes integers to the start of `to`.
    pub fn write_words(&self, to: &Values, values: &[usize]) -> Result<(), ComputeError> {
        within(to.len, 0, values.len())?;
        self.write_bytes(&to.buffer, 0, &words(values)?);
        Ok(())
    }

    /// The values of `stored`, widened.
    pub async fn download_stored(&self, stored: &Stored) -> Result<Vec<f32>, ComputeError> {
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
    pub fn write(&self, to: &Values, values: &[f32]) -> Result<(), ComputeError> {
        self.write_at(to, 0, values)
    }

    /// Writes `values` to `to`, from its `at`th on.
    pub fn write_at(&self, to: &Values, at: usize, values: &[f32]) -> Result<(), ComputeError> {
        within(to.len, at, values.len())?;
        self.write_bytes(&to.buffer, at as u64 * 4, &bytes_of(values));
        Ok(())
    }

    /// Copies the first `len` values of `from` to `to`, from its `at`th on.
    pub fn copy(
        &self,
        from: &Values,
        to: &Values,
        at: usize,
        len: usize,
    ) -> Result<(), ComputeError> {
        self.copy_range((from, 0), (to, at), len)
    }

    /// Copies `len` values from one place of a buffer to one of another.
    pub fn copy_range(
        &self,
        (from, start): (&Values, usize),
        (to, at): (&Values, usize),
        len: usize,
    ) -> Result<(), ComputeError> {
        within(from.len, start, len)?;
        within(to.len, at, len)?;
        let mut batch = self.batch();
        self.encoder(&mut batch).copy_buffer_to_buffer(
            &from.buffer,
            start as u64 * 4,
            &to.buffer,
            at as u64 * 4,
            len as u64 * 4,
        );
        self.close(&mut batch);
        Ok(())
    }

    /// Sets all of `values` to zero.
    pub fn clear(&self, values: &Values) {
        let mut batch = self.batch();
        self.encoder(&mut batch)
            .clear_buffer(&values.buffer, 0, None);
        self.close(&mut batch);
    }

    /// Runs `groups` workgroups of `pipeline` with the uniform `params` and
    /// the storage buffers, bound from binding 1 on.
    pub fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        params: &[u8],
        storage: &[(u32, &Values)],
        [x, y]: [u32; 2],
    ) {
        let mut batch = self.batch();
        let slot = batch.dispatches;
        if slot == batch.uniforms.len() {
            let usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
            batch.uniforms.push(self.buffer(UNIFORM_BYTES, usage));
        }
        let uniform = batch.uniforms[slot].clone();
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
        {
            let encoder = self.encoder(&mut batch);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        batch.dispatches += 1;
        self.run[0].fetch_add(1, Ordering::Relaxed);
        self.close(&mut batch);
    }

    /// Submits the batch once it is full. A copy or a clear counts as none,
    /// and goes along with the dispatch after it.
    fn close(&self, batch: &mut Batch) {
        if batch.limit == 1 || batch.dispatches >= batch.limit {
            self.submit(batch);
        }
    }

    /// The values of `values`, once the device has computed them.
    pub async fn download(&self, values: &Values) -> Result<Vec<f32>, ComputeError> {
        self.download_first(values, values.len).await
    }

    /// The first `len` of `values`.
    pub async fn download_first(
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
        {
            let mut batch = self.batch();
            self.encoder(&mut batch)
                .copy_buffer_to_buffer(&values.buffer, 0, &staging, 0, bytes);
            self.submit(&mut batch);
        }

        let mapped = Signal::default();
        let signal = mapped.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| signal.set(result));
        // Natively this runs the callback. A browser refuses to wait: its
        // event loop runs the callback while the future is pending.
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| failed("waiting for the device", error))?;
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
        staging.destroy();
        Ok(out)
    }

    /// `y[rows, cols] = x[rows, inner] * w[cols, inner]^T` with the shared
    /// kernel `matmul`, in pieces of about `budget` multiplications.
    pub fn matmul(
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
    pub fn product(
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

    /// Runs `work` and turns a validation or memory error of the device into
    /// an error, instead of wgpu's panic.
    pub async fn guarded<T, E>(
        &self,
        device: impl FnOnce(ComputeError) -> E,
        work: impl Future<Output = Result<T, E>>,
    ) -> Result<T, E> {
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = work.await;
        self.flush();
        let invalid = validation.pop().await;
        let exhausted = memory.pop().await;
        if let Some(error) = invalid.or(exhausted) {
            return Err(device(failed("the device refused", error)));
        }
        result
    }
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

    #[test]
    fn a_dropped_buffer_is_freed_after_the_commands_that_use_it() {
        let gpu = gpu();
        gpu.set_batch(DISPATCHES_PER_SUBMIT);
        let from = gpu.upload(&[1.0, 2.0]).unwrap();
        let to = gpu.zeros(2).unwrap();
        gpu.copy(&from, &to, 0, 2).unwrap();
        drop(from);
        assert_eq!(gpu.batch().dropped.len(), 1);
        let found = block_on(gpu.guarded(|e| e, gpu.download(&to))).unwrap();
        assert_eq!(found, [1.0, 2.0]);
        assert!(gpu.batch().dropped.is_empty());
    }
}
