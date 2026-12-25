//! What wgpu offers on this machine, for an application to show.

use hmmly_compute::{
    AdapterKind, BackendCaps, ComputeBackend, DeviceFeature, DeviceInfo, DeviceLimits,
    DeviceReport, ReasonCode, Role, common_dtypes,
};

use crate::{default_adapter, dtypes_for, instance, refusal_reason};

/// One adapter as wgpu describes it.
#[derive(Clone)]
struct Found {
    info: wgpu::AdapterInfo,
    features: wgpu::Features,
    limits: wgpu::Limits,
}

impl From<&wgpu::Adapter> for Found {
    fn from(adapter: &wgpu::Adapter) -> Self {
        Self {
            info: adapter.get_info(),
            features: adapter.features(),
            limits: adapter.limits(),
        }
    }
}

/// Every hardware adapter of the graphics API of the default adapter, in the
/// order of the ordinals [`crate::WgpuDevice::request`] takes: ordinal 0 is
/// the default, high-performance one. A browser shows only its one adapter.
/// Software adapters are not listed.
pub async fn detect() -> BackendCaps {
    let instance = instance();
    let opened = match default_adapter(&instance).await {
        Ok(adapter) => adapter,
        Err(error) => return unusable(ReasonCode::NoAdapter, error.to_string()),
    };
    let all = instance.enumerate_adapters(wgpu::Backends::all()).await;
    report(&Found::from(&opened), all.iter().map(Found::from).collect())
}

/// The adapters by ordinal: `opened`, the default one, then the other
/// hardware adapters of its graphics API.
pub(crate) fn listed<T>(
    opened: T,
    mut all: Vec<T>,
    info: impl Fn(&T) -> wgpu::AdapterInfo,
) -> Vec<T> {
    let first = info(&opened);
    // One graphics API, so that a card is not listed once for each.
    all.retain(|found| {
        let found = info(found);
        found.backend == first.backend && refusal_reason(&found).is_none()
    });
    // Two equal cards are two entries: only one stands for the opened one.
    if let Some(at) = all.iter().position(|found| info(found) == first) {
        all.remove(at);
    }
    all.insert(0, opened);
    all
}

fn unusable(code: ReasonCode, text: String) -> BackendCaps {
    BackendCaps {
        backend: ComputeBackend::Wgpu,
        train: Role::unsupported(code, text.clone()),
        infer: Role::unsupported(code, text),
        devices: Vec::new(),
        compute_class: None,
    }
}

/// The report for the adapter that would be opened among `all` there are.
fn report(opened: &Found, all: Vec<Found>) -> BackendCaps {
    if let Some(reason) = refusal_reason(&opened.info) {
        let code = if opened.info.device_type == wgpu::DeviceType::Cpu {
            ReasonCode::SoftwareAdapter
        } else {
            ReasonCode::Other
        };
        return unusable(code, reason);
    }
    let devices: Vec<DeviceReport> = (0..)
        .zip(&listed(opened.clone(), all, |found| found.info.clone()))
        .map(|(ordinal, found)| device(ordinal, found))
        .collect();
    let dtypes = common_dtypes(&devices);
    BackendCaps {
        backend: ComputeBackend::Wgpu,
        train: Role::supported(dtypes.clone()),
        infer: Role::supported(dtypes),
        devices,
        compute_class: None,
    }
}

/// The entry of one adapter.
fn device(ordinal: u32, found: &Found) -> DeviceReport {
    let mut features = Vec::new();
    if found.features.contains(wgpu::Features::SHADER_F16) {
        features.push(DeviceFeature::ShaderF16);
    }
    if found.features.contains(wgpu::Features::SUBGROUP) {
        features.push(DeviceFeature::Subgroups);
    }
    DeviceReport {
        info: DeviceInfo {
            backend: ComputeBackend::Wgpu,
            ordinal,
            name: found.info.name.clone(),
            // wgpu does not expose total device memory.
            total_memory_bytes: None,
        },
        adapter: Some(match found.info.device_type {
            wgpu::DeviceType::DiscreteGpu => AdapterKind::Discrete,
            wgpu::DeviceType::IntegratedGpu => AdapterKind::Integrated,
            wgpu::DeviceType::VirtualGpu => AdapterKind::Virtual,
            wgpu::DeviceType::Cpu => AdapterKind::Software,
            wgpu::DeviceType::Other => AdapterKind::Unknown,
        }),
        limits: Some(DeviceLimits {
            // A kernel's buffer is bound whole, so both limits hold.
            max_buffer_bytes: found
                .limits
                .max_buffer_size
                .min(found.limits.max_storage_buffer_binding_size),
            max_workgroup_storage_bytes: found.limits.max_compute_workgroup_storage_size,
        }),
        features,
        dtypes: dtypes_for(found.features),
        compute_class: None,
    }
}

#[cfg(test)]
mod tests {
    use hmmly_compute::DType;
    use pollster::block_on;

    use super::*;

    fn found(name: &str, device_type: wgpu::DeviceType, backend: wgpu::Backend) -> Found {
        Found {
            info: wgpu::AdapterInfo {
                name: name.to_owned(),
                ..wgpu::AdapterInfo::new(device_type, backend)
            },
            features: wgpu::Features::SHADER_F16,
            limits: wgpu::Limits::default(),
        }
    }

    #[test]
    fn the_opened_adapter_comes_first_and_each_has_its_formats() {
        let discrete = wgpu::DeviceType::DiscreteGpu;
        let card = found("card", discrete, wgpu::Backend::Vulkan);
        let all = vec![
            found(
                "built in",
                wgpu::DeviceType::IntegratedGpu,
                wgpu::Backend::Vulkan,
            ),
            card.clone(),
            card.clone(),
            found("card", discrete, wgpu::Backend::Dx12),
            found("raster", wgpu::DeviceType::Cpu, wgpu::Backend::Vulkan),
        ];
        let caps = report(&card, all);
        let listed: Vec<(u32, &str, usize)> = caps
            .devices
            .iter()
            .map(|d| (d.info.ordinal, d.info.name.as_str(), d.dtypes.len()))
            .collect();
        assert_eq!(listed, [(0, "card", 2), (1, "built in", 2), (2, "card", 2)]);
        assert_eq!(caps.train, Role::supported([DType::F32, DType::F16]));
        assert_eq!(caps.devices[0].features, [DeviceFeature::ShaderF16]);
    }

    #[test]
    fn a_software_adapter_supports_nothing_and_is_not_listed() {
        let raster = found("raster", wgpu::DeviceType::Cpu, wgpu::Backend::Vulkan);
        let caps = report(&raster, vec![raster.clone()]);
        assert!(caps.devices.is_empty());
        assert!(matches!(
            caps.infer,
            Role::Unsupported { reason } if reason.code == ReasonCode::SoftwareAdapter
        ));
    }

    /// Whatever this machine has.
    #[test]
    fn this_machine_is_reported_without_software_adapters() {
        let caps = block_on(detect());
        assert_eq!(caps.train.is_supported(), !caps.devices.is_empty());
        assert!(
            caps.devices
                .iter()
                .all(|d| d.adapter != Some(AdapterKind::Software))
        );
    }
}
