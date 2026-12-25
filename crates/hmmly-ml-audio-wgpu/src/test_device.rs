//! A device for tests, software rendering included, so that the kernels run
//! where there is no GPU. It exists only in this crate's own tests: the
//! library opens devices through `hmmly-compute-wgpu`, which refuses software
//! adapters.

use std::sync::{Arc, Condvar, Mutex, PoisonError};

use pollster::block_on;

use crate::gpu::Gpu;

static TAKEN: Mutex<bool> = Mutex::new(false);
static FREED: Condvar = Condvar::new();

/// The one test that may drive a device. Mesa's software Vulkan has crashed
/// with several devices at work at once, and uses every core for one anyway.
pub(crate) struct Turn(());

impl Turn {
    fn take() -> Self {
        let mut taken = TAKEN.lock().unwrap_or_else(PoisonError::into_inner);
        while *taken {
            taken = FREED.wait(taken).unwrap_or_else(PoisonError::into_inner);
        }
        *taken = true;
        Self(())
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        *TAKEN.lock().unwrap_or_else(PoisonError::into_inner) = false;
        FREED.notify_one();
    }
}

/// Any adapter there is: a GPU, or Mesa's software Vulkan (lavapipe).
///
/// # Panics
/// Without either; the tests do not pass by not running.
///
/// Waits until no other test holds a device, so a test must drop one before
/// it asks for the next.
pub(crate) fn gpu() -> Gpu {
    open(Arc::new(Turn::take()))
}

/// Two devices of that adapter, for a test that needs several cards.
///
/// # Panics
/// As [`gpu`].
pub(crate) fn two_gpus() -> Vec<Gpu> {
    let turn = Arc::new(Turn::take());
    vec![open(turn.clone()), open(turn)]
}

fn open(turn: Arc<Turn>) -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .expect("a Vulkan, Metal or DX12 adapter; on Linux, install mesa-vulkan-drivers");
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        .expect("a device of the adapter");
    Gpu {
        device,
        queue,
        made: Arc::default(),
        _turn: Some(turn),
    }
}
