//! Runtime contracts that model plugins implement and servers host.
//!
//! Knows nothing about text, audio or video, and nothing about vendor GPU APIs.
//! `Trainer` and `InferenceEngine` use `async-trait` so they are object-safe
//! (`Box<dyn Trainer>`).

use async_trait::async_trait;
use hmmly_compute::{ComputeDevice, DType, DeviceRequirements};
use hmmly_ml_artifact::ModelArtifact;

/// Runtime errors.
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    /// Artifact does not belong to or is invalid for this runtime.
    #[error("invalid artifact: {0}")]
    InvalidArtifact(String),
    /// Device cannot satisfy the runtime's requirements. Never worked around silently.
    #[error("unsupported device: {0}")]
    UnsupportedDevice(String),
    /// Requested operation is not a declared capability.
    #[error("capability not supported: {0}")]
    Unsupported(&'static str),
    /// The job was cancelled.
    #[error("cancelled")]
    Cancelled,
    /// Plugin-defined failure.
    #[error("{0}")]
    Other(String),
}

/// Result alias.
pub type Result<T> = std::result::Result<T, RuntimeError>;

/// Static description of a model family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    /// Matches `ArtifactHeader::kind`.
    pub kind: String,
    /// Human-readable name.
    pub name: String,
}

/// Where an operation can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Placement {
    /// In a local client.
    pub local: bool,
    /// On a server.
    pub server: bool,
}

/// What a runtime really supports. Never advertise a capability that has no implementation.
///
/// This says what a model *runtime* implements. `hmmly_compute::MachineReport`
/// says what a *machine* can run; an application intersects the two.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CapabilityReport {
    /// Where training is implemented.
    pub train: Placement,
    /// Where inference is implemented.
    pub infer: Placement,
    /// Acceptable device requirements; a device must satisfy at least one.
    /// Empty means no device is acceptable.
    pub requirements: Vec<DeviceRequirements>,
}

/// Training configuration (plugin-defined payload).
#[derive(Debug, Clone, Default)]
pub struct TrainingConfig {
    /// Opaque, plugin-defined settings.
    pub params: Vec<u8>,
}

/// One batch of training data (plugin-defined payload).
#[derive(Debug, Clone, Default)]
pub struct TrainingBatch {
    /// Opaque batch data.
    pub data: Vec<u8>,
}

/// Metrics after a batch.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TrainMetrics {
    /// Loss value.
    pub loss: f32,
    /// Number of batches processed so far.
    pub step: u64,
}

/// Summary at the end of training.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TrainingSummary {
    /// Total steps.
    pub steps: u64,
    /// Last loss.
    pub final_loss: f32,
}

/// Inference input (plugin-defined payload).
#[derive(Debug, Clone, Default)]
pub struct InferenceRequest {
    /// Opaque request data.
    pub data: Vec<u8>,
}

/// Inference output (plugin-defined payload).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InferenceOutput {
    /// Opaque output data.
    pub data: Vec<u8>,
}

/// A trainable model instance bound to a device.
#[async_trait]
pub trait Trainer: Send {
    /// Train on one batch.
    async fn train_batch(&mut self, batch: TrainingBatch) -> Result<TrainMetrics>;
    /// Produce an immutable checkpoint.
    async fn checkpoint(&self) -> Result<ModelArtifact>;
    /// Finish training.
    async fn finish(&mut self) -> Result<TrainingSummary>;
    /// Cancel training.
    async fn cancel(&mut self) -> Result<()>;
}

/// An inference instance bound to a device.
#[async_trait]
pub trait InferenceEngine: Send {
    /// Run inference.
    async fn infer(&mut self, request: InferenceRequest) -> Result<InferenceOutput>;
}

/// A model family implementation, registered with a server.
pub trait ModelRuntime: Send + Sync {
    /// Static descriptor.
    fn descriptor(&self) -> ModelDescriptor;
    /// Truthful capability report.
    fn capabilities(&self) -> CapabilityReport;
    /// Validate that an artifact is acceptable for this runtime.
    fn validate_artifact(&self, artifact: &ModelArtifact) -> Result<()>;
    /// Create a trainer on the given device.
    fn create_trainer(
        &self,
        device: &dyn ComputeDevice,
        config: TrainingConfig,
    ) -> Result<Box<dyn Trainer>>;
    /// Create an inference engine for an artifact on the given device.
    fn create_inference(
        &self,
        device: &dyn ComputeDevice,
        artifact: &ModelArtifact,
    ) -> Result<Box<dyn InferenceEngine>>;
}

/// Check a device against a runtime's requirements. Returns an error, never falls back.
///
/// A device passes if it satisfies at least one entry. Anything that cannot be
/// verified from the device is refused, not passed: a required minimum memory
/// with unknown device memory, and `supports_f32` unless the device lists
/// [`DType::F32`] in [`ComputeDevice::dtypes`] (the default list is empty).
///
/// # Errors
/// [`RuntimeError::UnsupportedDevice`] when no requirement entry is met.
pub fn check_device(requirements: &[DeviceRequirements], device: &dyn ComputeDevice) -> Result<()> {
    let info = device.info();
    let ok = requirements.iter().any(|req| {
        (!req.supports_f32 || device.dtypes().contains(&DType::F32))
            && device.supports(*req)
            && req
                .minimum_memory_bytes
                .is_none_or(|min| info.total_memory_bytes.is_some_and(|have| have >= min))
    });
    if ok {
        Ok(())
    } else {
        Err(RuntimeError::UnsupportedDevice(format!(
            "device {} ({:?}) does not meet any verifiable requirement",
            info.name, info.backend
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hmmly_compute::{ComputeBackend, DeviceInfo};
    use std::collections::BTreeMap;

    struct Dev(DeviceInfo);
    fn dev(backend: ComputeBackend, mem: Option<u64>) -> Dev {
        Dev(DeviceInfo {
            backend,
            ordinal: 0,
            name: "test".into(),
            total_memory_bytes: mem,
        })
    }
    impl ComputeDevice for Dev {
        fn info(&self) -> &DeviceInfo {
            &self.0
        }
    }

    struct DevF32(Dev);
    impl ComputeDevice for DevF32 {
        fn info(&self) -> &DeviceInfo {
            self.0.info()
        }
        fn dtypes(&self) -> &[DType] {
            &[DType::F32]
        }
    }

    struct Echo;
    #[async_trait]
    impl InferenceEngine for Echo {
        async fn infer(&mut self, r: InferenceRequest) -> Result<InferenceOutput> {
            Ok(InferenceOutput { data: r.data })
        }
    }

    struct Rt;
    impl ModelRuntime for Rt {
        fn descriptor(&self) -> ModelDescriptor {
            ModelDescriptor {
                kind: "echo".into(),
                name: "Echo".into(),
            }
        }
        fn capabilities(&self) -> CapabilityReport {
            CapabilityReport {
                infer: Placement {
                    local: true,
                    server: false,
                },
                requirements: vec![DeviceRequirements {
                    backend: ComputeBackend::Cuda,
                    minimum_memory_bytes: Some(10),
                    supports_f32: false,
                }],
                ..Default::default()
            }
        }
        fn validate_artifact(&self, a: &ModelArtifact) -> Result<()> {
            if a.header().kind == "echo" {
                Ok(())
            } else {
                Err(RuntimeError::InvalidArtifact("wrong kind".into()))
            }
        }
        fn create_trainer(
            &self,
            _: &dyn ComputeDevice,
            _: TrainingConfig,
        ) -> Result<Box<dyn Trainer>> {
            Err(RuntimeError::Unsupported("train"))
        }
        fn create_inference(
            &self,
            d: &dyn ComputeDevice,
            a: &ModelArtifact,
        ) -> Result<Box<dyn InferenceEngine>> {
            self.validate_artifact(a)?;
            check_device(&self.capabilities().requirements, d)?;
            Ok(Box::new(Echo))
        }
    }

    fn art(kind: &str) -> ModelArtifact {
        ModelArtifact::new("x", 1, kind, BTreeMap::new(), vec![])
    }

    #[test]
    fn object_safe_end_to_end() {
        let rt: Box<dyn ModelRuntime> = Box::new(Rt);
        let mut e = rt
            .create_inference(&dev(ComputeBackend::Cuda, Some(100)), &art("echo"))
            .unwrap();
        let out = futures_executor::block_on(e.infer(InferenceRequest { data: vec![7] })).unwrap();
        assert_eq!(out.data, vec![7]);
    }

    #[test]
    fn wrong_backend_is_refused_not_fallen_back() {
        let r = Rt.create_inference(&dev(ComputeBackend::Wgpu, Some(100)), &art("echo"));
        assert!(matches!(r, Err(RuntimeError::UnsupportedDevice(_))));
    }

    #[test]
    fn unknown_memory_with_required_minimum_is_refused() {
        let r = Rt.create_inference(&dev(ComputeBackend::Cuda, None), &art("echo"));
        assert!(matches!(r, Err(RuntimeError::UnsupportedDevice(_))));
        let r = Rt.create_inference(&dev(ComputeBackend::Cuda, Some(5)), &art("echo"));
        assert!(matches!(r, Err(RuntimeError::UnsupportedDevice(_))));
    }

    #[test]
    fn unverifiable_f32_requirement_is_refused() {
        let r = [DeviceRequirements::cuda_f32()];
        assert!(check_device(&r, &dev(ComputeBackend::Cuda, Some(100))).is_err());
    }

    #[test]
    fn f32_requirement_passes_only_when_device_lists_f32() {
        let r = [DeviceRequirements::cuda_f32()];
        let listed = DevF32(dev(ComputeBackend::Cuda, Some(100)));
        assert!(check_device(&r, &listed).is_ok());
        let wrong_backend = DevF32(dev(ComputeBackend::Wgpu, Some(100)));
        assert!(check_device(&r, &wrong_backend).is_err());
    }

    #[test]
    fn no_requirements_means_no_device() {
        assert!(check_device(&[], &dev(ComputeBackend::Cuda, Some(100))).is_err());
    }

    #[test]
    fn wrong_artifact_and_undeclared_training() {
        assert!(
            Rt.create_inference(&dev(ComputeBackend::Cuda, Some(100)), &art("other"))
                .is_err()
        );
        assert!(matches!(
            Rt.create_trainer(
                &dev(ComputeBackend::Cuda, Some(100)),
                TrainingConfig::default()
            ),
            Err(RuntimeError::Unsupported(_))
        ));
        assert!(!Rt.capabilities().train.local);
    }
}
