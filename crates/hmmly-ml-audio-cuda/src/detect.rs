//! What CUDA offers on this machine, for an application to show and let its
//! user choose from. No card is chosen here: the caller opens the ones it
//! wants with [`CudaRuntime::new`], creates a model in a format they share
//! ([`hmmly_compute::common_dtypes`]) and hands them to the trainer.

use hmmly_compute::{
    BackendCaps, ComputeBackend, ComputeDevice, DType, DeviceFeature, DeviceInfo, DeviceReport,
    ReasonCode, Role, common_dtypes,
};
use hmmly_compute_cuda::{CudaRuntime, device_count};

/// Every NVIDIA card, by the driver's number. A card that cannot be used is
/// listed without formats. The roles carry the formats all usable cards
/// share, and are unsupported without one.
#[must_use]
pub fn detect() -> BackendCaps {
    match device_count() {
        Ok(count) => report((0..count).map(card).collect()),
        Err(error) => unusable(ReasonCode::NoAdapter, error.to_string(), Vec::new()),
    }
}

fn card(ordinal: u32) -> DeviceReport {
    let mut report = DeviceReport {
        info: DeviceInfo {
            backend: ComputeBackend::Cuda,
            ordinal,
            name: format!("NVIDIA CUDA device {ordinal}"),
            total_memory_bytes: None,
        },
        adapter: None,
        limits: None,
        features: Vec::new(),
        dtypes: Vec::new(),
        compute_class: None,
    };
    let Ok(runtime) = CudaRuntime::new(ordinal) else {
        return report;
    };
    report.info = runtime.info().clone();
    if let Ok(class) = runtime.class() {
        report.compute_class = Some(class.name().to_owned());
        report.dtypes = runtime.dtypes().to_vec();
        if report.dtypes.contains(&DType::F16) {
            report.features.push(DeviceFeature::TensorCores);
        }
    }
    report
}

fn unusable(code: ReasonCode, text: String, devices: Vec<DeviceReport>) -> BackendCaps {
    BackendCaps {
        backend: ComputeBackend::Cuda,
        train: Role::unsupported(code, text.clone()),
        infer: Role::unsupported(code, text),
        devices,
        compute_class: None,
    }
}

fn report(devices: Vec<DeviceReport>) -> BackendCaps {
    let usable: Vec<&DeviceReport> = devices.iter().filter(|d| !d.dtypes.is_empty()).collect();
    let Some(first) = usable.first() else {
        let (code, text) = if devices.is_empty() {
            (ReasonCode::NoAdapter, "no NVIDIA card found")
        } else {
            (
                ReasonCode::BelowMinClass,
                "no card could be opened that is Pascal or newer",
            )
        };
        return unusable(code, text.to_owned(), devices);
    };
    let compute_class = first.compute_class.clone().filter(|class| {
        usable
            .iter()
            .all(|d| d.compute_class.as_ref() == Some(class))
    });
    let dtypes = common_dtypes(usable.iter().copied());
    BackendCaps {
        backend: ComputeBackend::Cuda,
        train: Role::supported(dtypes.clone()),
        infer: Role::supported(dtypes),
        devices,
        compute_class,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(ordinal: u32, class: Option<&str>, dtypes: &[DType]) -> DeviceReport {
        DeviceReport {
            info: DeviceInfo {
                backend: ComputeBackend::Cuda,
                ordinal,
                name: "card".to_owned(),
                total_memory_bytes: None,
            },
            adapter: None,
            limits: None,
            features: Vec::new(),
            dtypes: dtypes.to_vec(),
            compute_class: class.map(str::to_owned),
        }
    }

    #[test]
    fn mixed_cards_share_only_what_all_have() {
        let caps = report(vec![
            found(0, Some("ampere"), &[DType::F32, DType::F16, DType::Bf16]),
            found(1, Some("pascal"), &[DType::F32]),
            found(2, None, &[]),
        ]);
        assert_eq!(caps.train, Role::supported([DType::F32]));
        assert_eq!(caps.compute_class, None);
        assert_eq!(caps.devices.len(), 3);
    }

    #[test]
    fn without_a_usable_card_nothing_is_supported() {
        assert!(!report(Vec::new()).train.is_supported());
        assert!(!report(vec![found(0, None, &[])]).infer.is_supported());
    }
}
