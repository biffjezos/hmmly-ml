//! Buffers, dispatches and reading back on one wgpu device.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

use hmmly_compute::ComputeError;

fn failed(what: &str, error: impl std::fmt::Display) -> ComputeError {
    ComputeError::Launch(format!("{what}: {error}"))
}

/// The bytes of `values`, as every GPU wgpu runs on reads them.
fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A device and its queue.
#[derive(Clone)]
pub(crate) struct Gpu {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
}

/// A storage buffer and the number of values it holds.
pub(crate) struct Values {
    buffer: wgpu::Buffer,
    pub(crate) len: usize,
}

impl Gpu {
    fn buffer(&self, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    }

    /// A storage buffer of `len` zeros.
    pub(crate) fn zeros(&self, len: usize) -> Values {
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        Values {
            buffer: self.buffer(len as u64 * 4, usage),
            len,
        }
    }

    /// A storage buffer holding `values`, which may not be empty.
    pub(crate) fn upload(&self, values: &[f32]) -> Values {
        let buffer = self.zeros(values.len());
        self.queue
            .write_buffer(&buffer.buffer, 0, &bytes_of(values));
        buffer
    }

    /// Runs `groups` workgroups of `pipeline` with the uniform `params` and
    /// the storage buffers, bound from binding 1 on.
    pub(crate) fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        params: &[u8],
        storage: &[(u32, &Values)],
        groups: u32,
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
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.queue.submit([encoder.finish()]);
    }

    /// The values of `values`, once the device has computed them.
    pub(crate) async fn download(&self, values: &Values) -> Result<Vec<f32>, ComputeError> {
        let bytes = values.len as u64 * 4;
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
        // Natively this runs the callback; in a browser it does nothing and
        // the event loop runs it while the future waits.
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
        staging.unmap();
        Ok(out)
    }

    /// Runs `work` and turns a validation or memory error of the device into
    /// an error, instead of wgpu's panic.
    pub(crate) async fn guarded<T, E: From<ComputeError>>(
        &self,
        work: impl Future<Output = Result<T, E>>,
    ) -> Result<T, E> {
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = work.await;
        let invalid = validation.pop().await;
        let exhausted = memory.pop().await;
        if let Some(error) = invalid.or(exhausted) {
            return Err(failed("the device refused", error).into());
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
