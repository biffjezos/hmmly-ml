//! Backend-neutral compute contracts.
//!
//! This crate deliberately does not depend on wgpu, CUDA, Burn, Candle,
//! Axum, or a particular model family. Concrete device adapters implement
//! these small contracts; model plugins keep their own kernels.

use std::fmt;

/// The execution backend selected for a model operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackend {
    Cuda,
    Wgpu,
}

/// The minimum capabilities a runtime needs from a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceRequirements {
    pub backend: ComputeBackend,
    pub minimum_memory_bytes: Option<u64>,
    pub supports_f32: bool,
}

impl DeviceRequirements {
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
    pub backend: ComputeBackend,
    pub ordinal: u32,
    pub name: String,
    pub total_memory_bytes: Option<u64>,
}

/// Errors shared by compute adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeError {
    Initialization(String),
    Compilation(String),
    Allocation(String),
    Transfer(String),
    Launch(String),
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
    fn info(&self) -> &DeviceInfo;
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

/// Error returned when the shared compute owner stops accepting work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActorError {
    Startup(String),
    Stopped,
}

impl fmt::Display for ActorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Startup(message) => write!(f, "compute actor startup failed: {message}"),
            Self::Stopped => write!(f, "compute actor has stopped"),
        }
    }
}

impl std::error::Error for ActorError {}

type ActorJob<T> = Box<dyn FnOnce(&mut T) + Send + 'static>;

/// A single-owner thread for a device and all resources created from it.
///
/// Device handles stay inside the owner thread. Callers submit operations
/// and receive plain results; they never obtain mutable access to the
/// device itself. A long-running training operation naturally excludes
/// other work until it returns, preserving serialized GPU ownership.
pub struct ComputeActor<T: Send + 'static> {
    tx: std::sync::mpsc::Sender<ActorJob<T>>,
}

impl<T: Send + 'static> Clone for ComputeActor<T> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
        }
    }
}

impl<T: Send + 'static> ComputeActor<T> {
    pub fn spawn(
        name: impl Into<String>,
        initialize: impl FnOnce() -> Result<T, String> + Send + 'static,
    ) -> Result<Self, ActorError> {
        let (tx, rx) = std::sync::mpsc::channel::<ActorJob<T>>();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let mut device = match initialize() {
                    Ok(device) => {
                        let _ = ready_tx.send(Ok(()));
                        device
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                while let Ok(job) = rx.recv() {
                    job(&mut device);
                }
            })
            .map_err(|error| ActorError::Startup(error.to_string()))?;
        ready_rx
            .recv()
            .map_err(|_| ActorError::Stopped)?
            .map_err(ActorError::Startup)?;
        Ok(Self { tx })
    }

    pub fn call<R: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, ActorError> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .send(Box::new(move |device| {
                let _ = reply_tx.send(operation(device));
            }))
            .map_err(|_| ActorError::Stopped)?;
        reply_rx.recv().map_err(|_| ActorError::Stopped)
    }
}

#[cfg(test)]
mod actor_tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn actor_serializes_operations_on_its_owner_thread() {
        let owner = Arc::new(Mutex::new(None));
        let owner_for_init = Arc::clone(&owner);
        let actor = ComputeActor::spawn("compute-test-owner", move || {
            *owner_for_init.lock().unwrap() = Some(std::thread::current().id());
            Ok::<_, String>(0usize)
        })
        .unwrap();

        let owner_id = owner.lock().unwrap().unwrap();
        let first_owner = owner_id;
        let first = actor
            .call(move |value| {
                assert_eq!(std::thread::current().id(), first_owner);
                *value += 1;
                *value
            })
            .unwrap();
        let second_owner = owner_id;
        let second = actor
            .call(move |value| {
                assert_eq!(std::thread::current().id(), second_owner);
                *value += 1;
                *value
            })
            .unwrap();
        assert_eq!((first, second), (1, 2));
    }

    #[test]
    fn actor_propagates_initialization_failure() {
        let error = match ComputeActor::<()>::spawn("compute-test-failure", || {
            Err("no supported GPU".to_string())
        }) {
            Ok(_) => panic!("initialization should fail"),
            Err(error) => error,
        };
        assert_eq!(error, ActorError::Startup("no supported GPU".into()));
    }
}
