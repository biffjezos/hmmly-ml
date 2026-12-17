//! Backend-neutral compute contracts.
//!
//! This crate deliberately does not depend on wgpu, CUDA, Burn, Candle,
//! Axum, or a particular model family. Concrete device adapters implement
//! these small contracts; model plugins keep their own kernels.

use std::fmt;

/// The execution backend selected for a model operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
    fn cuda_requirements_are_backend_specific() {
        let requirements = DeviceRequirements::cuda_f32();
        assert_eq!(requirements.backend, ComputeBackend::Cuda);
        assert!(requirements.supports_f32);
    }
}
