//! wgpu compute device for Vulkan, Metal and DX12.
//!
//! This crate owns adapter selection and device creation only. Model
//! plugins ship their own WGSL kernels and pipelines and borrow the
//! [`wgpu::Device`] and [`wgpu::Queue`] from [`WgpuDevice`].
//!
//! Fail closed: a software adapter (`SwiftShader`, `WARP`, `lavapipe`) is refused,
//! and there is no fallback to another backend. A caller that wants the CPU
//! uses `hmmly-compute-cpu` explicitly.

mod detect;

pub use detect::detect;

use hmmly_compute::{ComputeBackend, ComputeDevice, ComputeError, DType, DeviceInfo};

/// Why an adapter was refused, or `None` if it is a real GPU.
///
/// Software adapters are refused because "training works" on a rasterizer
/// is a silent performance cliff, not a GPU.
#[must_use]
pub fn refusal_reason(info: &wgpu::AdapterInfo) -> Option<String> {
    match info.device_type {
        wgpu::DeviceType::Cpu => Some(format!(
            "refusing software adapter {:?} ({:?}); a hardware GPU is required",
            info.name, info.backend
        )),
        // A browser says nothing about the kind of its adapter but whether it
        // is the software one, which arrives here as `Cpu`.
        wgpu::DeviceType::Other if info.backend == wgpu::Backend::BrowserWebGpu => None,
        wgpu::DeviceType::Other => Some(format!(
            "refusing adapter {:?} of unknown type ({:?})",
            info.name, info.backend
        )),
        wgpu::DeviceType::IntegratedGpu
        | wgpu::DeviceType::DiscreteGpu
        | wgpu::DeviceType::VirtualGpu => None,
    }
}

/// The data types for an adapter: f32 always, f16 when shaders support it.
#[must_use]
pub fn dtypes_for(features: wgpu::Features) -> Vec<DType> {
    let mut dtypes = vec![DType::F32];
    if features.contains(wgpu::Features::SHADER_F16) {
        dtypes.push(DType::F16);
    }
    dtypes
}

/// Refuses any adapter index but 0: this crate picks one adapter and never
/// substitutes another for the one asked for.
fn check_ordinal(ordinal: u32) -> Result<(), ComputeError> {
    if ordinal == 0 {
        Ok(())
    } else {
        Err(ComputeError::Unsupported(format!(
            "wgpu adapter {ordinal} requested; only adapter 0 (the high-performance adapter) is supported"
        )))
    }
}

/// The features to enable on the device: f16 shaders when the adapter has
/// them, so that a reported f16 dtype is one the device can compute with.
#[must_use]
pub fn features_to_request(adapter: wgpu::Features) -> wgpu::Features {
    adapter & wgpu::Features::SHADER_F16
}

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
}

/// The adapter [`WgpuDevice::request`] opens, before it is checked.
async fn default_adapter(
    instance: &wgpu::Instance,
) -> Result<wgpu::Adapter, wgpu::RequestAdapterError> {
    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })
        .await
}

/// One initialized wgpu device and queue.
///
/// Keep it inside the process's single-owner executor, like any device.
pub struct WgpuDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: DeviceInfo,
    adapter_info: wgpu::AdapterInfo,
    dtypes: Vec<DType>,
}

impl WgpuDevice {
    /// Requests the high-performance hardware adapter and a device with the
    /// adapter's own limits. Only `ordinal` 0 is supported: any other value is
    /// refused rather than answered with adapter 0. Fails if there is no
    /// adapter or it is a software or unknown-type adapter.
    pub async fn request(ordinal: u32) -> Result<Self, ComputeError> {
        check_ordinal(ordinal)?;
        let adapter = default_adapter(&instance())
            .await
            .map_err(|error| ComputeError::Initialization(format!("no wgpu adapter: {error}")))?;
        let adapter_info = adapter.get_info();
        if let Some(reason) = refusal_reason(&adapter_info) {
            return Err(ComputeError::Unsupported(reason));
        }
        // Echo the adapter's own limits: the defaults are WebGL2-sized and
        // would narrow compute workloads for no reason.
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("hmmly-compute-wgpu"),
                required_features: features_to_request(adapter.features()),
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .map_err(|error| ComputeError::Initialization(format!("wgpu device: {error}")))?;
        let info = DeviceInfo {
            backend: ComputeBackend::Wgpu,
            ordinal,
            name: adapter_info.name.clone(),
            // wgpu does not expose total device memory.
            total_memory_bytes: None,
        };
        let dtypes = dtypes_for(device.features());
        Ok(Self {
            device,
            queue,
            info,
            adapter_info,
            dtypes,
        })
    }

    /// The wgpu device.
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The wgpu queue.
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The adapter's own description (driver, backend, device type).
    #[must_use]
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }
}

impl ComputeDevice for WgpuDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(device_type: wgpu::DeviceType) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            device_type,
            ..wgpu::AdapterInfo::new(wgpu::DeviceType::Other, wgpu::Backend::Vulkan)
        }
    }

    #[test]
    fn software_and_unknown_adapters_are_refused() {
        assert!(refusal_reason(&adapter(wgpu::DeviceType::Cpu)).is_some());
        assert!(refusal_reason(&adapter(wgpu::DeviceType::Other)).is_some());
    }

    #[test]
    fn a_browsers_adapter_of_unknown_type_is_accepted_but_not_its_software_one() {
        let browser = |device_type| wgpu::AdapterInfo {
            device_type,
            ..wgpu::AdapterInfo::new(wgpu::DeviceType::Other, wgpu::Backend::BrowserWebGpu)
        };
        assert!(refusal_reason(&browser(wgpu::DeviceType::Other)).is_none());
        assert!(refusal_reason(&browser(wgpu::DeviceType::Cpu)).is_some());
    }

    #[test]
    fn hardware_adapters_are_accepted() {
        for kind in [
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::VirtualGpu,
        ] {
            assert!(refusal_reason(&adapter(kind)).is_none(), "{kind:?}");
        }
    }

    #[test]
    fn only_adapter_zero_is_accepted() {
        assert!(check_ordinal(0).is_ok());
        assert!(matches!(
            check_ordinal(1),
            Err(ComputeError::Unsupported(_))
        ));
    }

    #[test]
    fn f16_is_requested_exactly_when_the_adapter_has_it() {
        assert_eq!(
            features_to_request(wgpu::Features::empty()),
            wgpu::Features::empty()
        );
        let adapter = wgpu::Features::SHADER_F16 | wgpu::Features::TIMESTAMP_QUERY;
        assert_eq!(features_to_request(adapter), wgpu::Features::SHADER_F16);
    }

    #[test]
    fn f16_is_reported_only_when_the_adapter_has_it() {
        assert_eq!(dtypes_for(wgpu::Features::empty()), [DType::F32]);
        assert_eq!(
            dtypes_for(wgpu::Features::SHADER_F16),
            [DType::F32, DType::F16]
        );
    }
}
