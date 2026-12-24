//! What a machine can run: one serialisable report shape that every host
//! (a browser reporting WebGPU, a server reporting CUDA, wgpu or CPU)
//! fills, so an application can enable only supported backends.
//!
//! This is what a *machine* can run. `hmmly_ml_runtime::CapabilityReport`
//! is what a model *runtime* implements; an application intersects the two.
//!
//! The report identifies a machine (device names, memory sizes, adapter
//! kinds, host name and version). It must leave the machine only to the
//! server the user chose; never send it anywhere else and never log it.
//!
//! Unknown values are `None` or absent, never zero or an empty string.
//! Enums that a newer producer may extend deserialize unknown names into
//! their `Other`/`Unknown` variant instead of failing the whole report.

use serde::{Deserialize, Serialize};

use crate::{ComputeBackend, DType, DeviceInfo};

/// Why a role is not supported, in a form the UI can switch on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReasonCode {
    /// No adapter or device was found.
    NoAdapter,
    /// The device class is below the minimum.
    BelowMinClass,
    /// Not enough device memory.
    OutOfMemory,
    /// WebGPU is not available in this browser.
    WebgpuUnavailable,
    /// Only a software adapter was found.
    SoftwareAdapter,
    /// The backend has no implementation of this role yet.
    NotImplemented,
    /// Any other reason; read the text.
    #[serde(other)]
    Other,
}

/// A reason: a stable code for logic and a short text for display.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reason {
    /// What to switch on.
    pub code: ReasonCode,
    /// What to show.
    pub text: String,
}

/// Whether a backend can train or infer, and with which data types.
///
/// An unsupported role always has a reason and no data types, and a
/// supported one has data types and no reason, by construction. A
/// supported role with no data type is not usable: it fails closed and
/// [`Role::is_supported`] is false for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Role {
    /// The role works.
    Supported {
        /// Data types usable for this role. Empty means not usable.
        dtypes: Vec<DType>,
    },
    /// The role does not work.
    Unsupported {
        /// Why.
        reason: Reason,
    },
}

impl Role {
    /// A supported role with its data types.
    #[must_use]
    pub fn supported(dtypes: impl Into<Vec<DType>>) -> Self {
        Self::Supported {
            dtypes: dtypes.into(),
        }
    }

    /// An unsupported role with its reason.
    #[must_use]
    pub fn unsupported(code: ReasonCode, text: impl Into<String>) -> Self {
        Self::Unsupported {
            reason: Reason {
                code,
                text: text.into(),
            },
        }
    }

    /// Whether the role works: supported with at least one data type.
    #[must_use]
    pub fn is_supported(&self) -> bool {
        matches!(self, Self::Supported { dtypes } if !dtypes.is_empty())
    }
}

/// A device feature that decides which kernels can be used. Separate from
/// data types: on WebGPU `f16`, subgroups and subgroup matrices are
/// separate adapter features, and on CUDA the class decides tensor cores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DeviceFeature {
    /// 16-bit float in shaders.
    ShaderF16,
    /// Subgroup (warp) operations.
    Subgroups,
    /// Subgroup matrix multiply-accumulate.
    SubgroupMatrix,
    /// Tensor cores.
    TensorCores,
    /// A feature this version does not know.
    #[serde(other)]
    Other,
}

/// The kind of adapter behind a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AdapterKind {
    /// A discrete GPU.
    Discrete,
    /// A GPU integrated with the CPU.
    Integrated,
    /// A virtual GPU.
    Virtual,
    /// Software rendering: refuse it for real work.
    Software,
    /// The host does not say.
    #[serde(other)]
    Unknown,
}

/// Limits an application checks before it places a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceLimits {
    /// The largest single buffer in bytes.
    pub max_buffer_bytes: u64,
    /// The most workgroup (shared) storage in bytes.
    pub max_workgroup_storage_bytes: u32,
}

/// One device in a report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceReport {
    /// Name, ordinal and total memory.
    pub info: DeviceInfo,
    /// The adapter kind, if the host knows it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterKind>,
    /// Buffer and workgroup limits, if the host knows them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<DeviceLimits>,
    /// Features that decide kernel choice.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub features: Vec<DeviceFeature>,
    /// The data types this device computes with; empty if the host does not
    /// say, or the device cannot be used.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dtypes: Vec<DType>,
    /// This device's class, as [`BackendCaps::compute_class`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_class: Option<String>,
}

/// The data types every one of `devices` has; none for no device.
#[must_use]
pub fn common_dtypes<'a>(devices: impl IntoIterator<Item = &'a DeviceReport>) -> Vec<DType> {
    let mut devices = devices.into_iter();
    let mut common = devices.next().map_or_else(Vec::new, |d| d.dtypes.clone());
    for device in devices {
        common.retain(|dtype| device.dtypes.contains(dtype));
    }
    common
}

/// What one backend offers on this host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCaps {
    /// The backend (a browser's WebGPU is `Wgpu`).
    pub backend: ComputeBackend,
    /// Training.
    pub train: Role,
    /// Inference.
    pub infer: Role,
    /// Devices found; empty when there are none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub devices: Vec<DeviceReport>,
    /// The device class, if the backend has one: the string
    /// `GpuClass::name()` returns (for example `pascal`). It is a string
    /// because `GpuClass` lives in hmmly-compute-cuda, which depends on this
    /// crate; do not add a second class list here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_class: Option<String>,
}

/// Who produced the report. For diagnostics only: never branch on it. It
/// identifies the machine, so it leaves it only to the server the user chose
/// and is never logged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostInfo {
    /// For example `browser` or `server`.
    pub kind: String,
    /// For example a browser name or a server build name.
    pub name: String,
    /// The version, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// What a machine can run: one entry per backend the host knows about,
/// supported or not, so the UI can show why an option is disabled. It
/// identifies the machine: send it only to the server the user chose, and
/// never log it.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MachineReport {
    /// Diagnostics only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<HostInfo>,
    /// The backends.
    pub backends: Vec<BackendCaps>,
}

impl MachineReport {
    /// The entry for `backend`, if the host reported it.
    #[must_use]
    pub fn backend(&self, backend: ComputeBackend) -> Option<&BackendCaps> {
        self.backends.iter().find(|caps| caps.backend == backend)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn cuda() -> BackendCaps {
        BackendCaps {
            backend: ComputeBackend::Cuda,
            train: Role::supported([DType::F32]),
            infer: Role::supported([DType::F32, DType::F16]),
            devices: vec![DeviceReport {
                info: DeviceInfo {
                    backend: ComputeBackend::Cuda,
                    ordinal: 0,
                    name: "GTX 1080".to_owned(),
                    total_memory_bytes: Some(8_u64 << 30),
                },
                adapter: Some(AdapterKind::Discrete),
                limits: None,
                features: vec![],
                dtypes: vec![],
                compute_class: None,
            }],
            compute_class: Some("pascal".to_owned()),
        }
    }

    #[test]
    fn a_report_round_trips_and_leaves_unknowns_out() {
        let report = MachineReport {
            host: None,
            backends: vec![
                cuda(),
                BackendCaps {
                    backend: ComputeBackend::Wgpu,
                    train: Role::unsupported(ReasonCode::NoAdapter, "no adapter"),
                    infer: Role::unsupported(ReasonCode::NoAdapter, "no adapter"),
                    devices: vec![],
                    compute_class: None,
                },
            ],
        };
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(
            value["backends"][1],
            json!({
                "backend": "wgpu",
                "train": {"status": "unsupported", "reason": {"code": "no_adapter", "text": "no adapter"}},
                "infer": {"status": "unsupported", "reason": {"code": "no_adapter", "text": "no adapter"}}
            }),
            "no devices, class or host: nothing is padded"
        );
        assert!(value.get("host").is_none());
        assert_eq!(
            value["backends"][0]["devices"][0]["info"]["total_memory_bytes"],
            8_u64 << 30
        );
        assert!(value["backends"][0]["devices"][0].get("limits").is_none());
        let back: MachineReport = serde_json::from_value(value).unwrap();
        assert_eq!(back, report);
    }

    #[test]
    fn roles_carry_a_reason_or_types_never_both() {
        let ok = Role::supported([DType::F32]);
        assert!(ok.is_supported());
        assert_eq!(
            serde_json::to_value(&ok).unwrap(),
            json!({"status": "supported", "dtypes": ["f32"]})
        );
        let no = Role::unsupported(ReasonCode::BelowMinClass, "needs Pascal");
        assert!(!no.is_supported());
        // A role without its required field is refused, not defaulted.
        assert!(
            serde_json::from_value::<Role>(json!({"status": "unsupported"})).is_err(),
            "an unsupported role without a reason is refused"
        );
        assert!(
            serde_json::from_value::<Role>(json!({"status": "supported"})).is_err(),
            "a supported role without dtypes is refused"
        );
    }

    #[test]
    fn a_supported_role_without_a_data_type_is_not_supported() {
        assert!(!Role::supported([]).is_supported());
        let parsed: Role =
            serde_json::from_value(json!({"status": "supported", "dtypes": []})).unwrap();
        assert!(!parsed.is_supported(), "an empty list fails closed");
    }

    #[test]
    fn unknown_names_from_a_newer_host_do_not_break_the_report() {
        let feature: DeviceFeature = serde_json::from_value(json!("ray_tracing")).unwrap();
        assert_eq!(feature, DeviceFeature::Other);
        let reason: ReasonCode = serde_json::from_value(json!("battery_low")).unwrap();
        assert_eq!(reason, ReasonCode::Other);
        let adapter: AdapterKind = serde_json::from_value(json!("quantum")).unwrap();
        assert_eq!(adapter, AdapterKind::Unknown);
        // Backends and data types are closed: an unknown one is an error.
        assert!(serde_json::from_value::<ComputeBackend>(json!("tpu")).is_err());
        assert!(serde_json::from_value::<DType>(json!("f8")).is_err());
    }

    #[test]
    fn a_backend_is_found_by_name() {
        let report = MachineReport {
            host: Some(HostInfo {
                kind: "server".to_owned(),
                name: "llm-server".to_owned(),
                version: None,
            }),
            backends: vec![cuda()],
        };
        assert!(report.backend(ComputeBackend::Cuda).is_some());
        assert!(report.backend(ComputeBackend::Cpu).is_none());
    }
}
