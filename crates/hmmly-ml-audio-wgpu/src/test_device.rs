//! A device for tests, software rendering included, so that the kernels run
//! where there is no GPU. It exists only in this crate's own tests: the
//! library opens devices through `hmmly-compute-wgpu`, which refuses software
//! adapters.

use pollster::block_on;

use crate::gpu::Gpu;

/// Any adapter there is: a GPU, or Mesa's software Vulkan (lavapipe).
///
/// # Panics
/// Without either; the tests do not pass by not running.
pub(crate) fn gpu() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .expect("a Vulkan, Metal or DX12 adapter; on Linux, install mesa-vulkan-drivers");
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        .expect("a device of the adapter");
    Gpu {
        device,
        queue,
        made: std::sync::Arc::default(),
    }
}
