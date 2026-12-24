//! Backend-neutral compute contracts.
//!
//! This crate deliberately does not depend on wgpu, CUDA, Burn, Candle,
//! Axum, or a particular model family. Concrete device adapters implement
//! these small contracts; model plugins keep their own kernels.

use std::fmt;

use serde::{Deserialize, Serialize};

mod bench;
mod machine;

pub use bench::{
    BenchConfig, BenchError, BenchResult, Benchmark, MAX_ID_BYTES, MAX_ITERATIONS, MAX_SHAPE_DIMS,
    Throughput, is_valid_id, median_ms,
};
pub use machine::{
    AdapterKind, BackendCaps, DeviceFeature, DeviceLimits, DeviceReport, HostInfo, MachineReport,
    Reason, ReasonCode, Role, common_dtypes,
};

/// The execution backend selected for a model operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeBackend {
    /// Native CUDA.
    Cuda,
    /// Vulkan, Metal, DX12 or WebGPU through wgpu.
    Wgpu,
    /// Explicitly chosen CPU execution (reference and user-selected work).
    /// Never selected silently as a fallback.
    Cpu,
}

/// Numeric data types a device can compute with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    /// 32-bit float.
    F32,
    /// 16-bit float.
    F16,
    /// bfloat16.
    Bf16,
}

/// The minimum capabilities a runtime needs from a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceRequirements {
    /// Required backend.
    pub backend: ComputeBackend,
    /// Minimum device memory in bytes, if any. A device with unknown memory
    /// cannot satisfy a requirement that sets a minimum.
    pub minimum_memory_bytes: Option<u64>,
    /// Whether the runtime computes in f32.
    pub supports_f32: bool,
}

impl DeviceRequirements {
    /// CUDA with f32 support and no memory minimum.
    #[must_use]
    pub const fn cuda_f32() -> Self {
        Self {
            backend: ComputeBackend::Cuda,
            minimum_memory_bytes: None,
            supports_f32: true,
        }
    }
}

/// Stable, model-independent information about an initialized device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceInfo {
    /// Backend implementing the device.
    pub backend: ComputeBackend,
    /// Device index within its backend.
    pub ordinal: u32,
    /// Human-readable device name.
    pub name: String,
    /// Total device memory in bytes, if known.
    pub total_memory_bytes: Option<u64>,
}

/// Errors shared by compute adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeError {
    /// Device or context initialization failed.
    Initialization(String),
    /// Kernel compilation failed.
    Compilation(String),
    /// Device allocation failed.
    Allocation(String),
    /// Host/device transfer failed.
    Transfer(String),
    /// Kernel launch failed.
    Launch(String),
    /// The request is not supported by this device.
    Unsupported(String),
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initialization(message) => write!(f, "device initialization failed: {message}"),
            Self::Compilation(message) => write!(f, "kernel compilation failed: {message}"),
            Self::Allocation(message) => write!(f, "device allocation failed: {message}"),
            Self::Transfer(message) => write!(f, "device transfer failed: {message}"),
            Self::Launch(message) => write!(f, "kernel launch failed: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported compute request: {message}"),
        }
    }
}

impl std::error::Error for ComputeError {}

/// Intentionally small: the model plugin owns its buffers and kernel
/// dispatch; the server owns scheduling and never receives vendor handles.
pub trait ComputeDevice: Send + Sync {
    /// Static information about the device.
    fn info(&self) -> &DeviceInfo;
    /// Data types this device can compute with. The default is empty, so a
    /// device that does not report its types fails closed.
    fn dtypes(&self) -> &[DType] {
        &[]
    }
    /// Free device memory in bytes right now, if the device can tell. It
    /// changes as work runs, so it is a query and not part of
    /// [`DeviceReport`]; ask just before a run to check that a model fits.
    /// The default is `None`: unknown is never reported as zero.
    fn free_memory_bytes(&self) -> Option<u64> {
        None
    }
    /// Whether this device is of the required backend. Memory and data types
    /// are checked by the caller (see `dtypes` and `DeviceInfo`).
    fn supports(&self, requirements: DeviceRequirements) -> bool {
        self.info().backend == requirements.backend
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_that_does_not_know_its_free_memory_says_none() {
        struct Unknown(DeviceInfo);
        impl ComputeDevice for Unknown {
            fn info(&self) -> &DeviceInfo {
                &self.0
            }
        }
        let device = Unknown(DeviceInfo {
            backend: ComputeBackend::Cpu,
            ordinal: 0,
            name: "test".to_owned(),
            total_memory_bytes: None,
        });
        assert_eq!(device.free_memory_bytes(), None);
        assert!(device.dtypes().is_empty());
    }

    #[test]
    fn cuda_requirements_are_backend_specific() {
        let requirements = DeviceRequirements::cuda_f32();
        assert_eq!(requirements.backend, ComputeBackend::Cuda);
        assert!(requirements.supports_f32);
    }
}
