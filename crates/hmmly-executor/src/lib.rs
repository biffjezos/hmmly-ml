//! Single-owner executor thread for a device and all resources created from it.
//!
//! Generic scheduling only: no backend and no vendor types. Moved from
//! scriptonait's `hmmly-compute` (`ComputeActor`, `ActorError`), plus busy
//! accounting for every submitted operation and [`ComputeActor::try_call`],
//! which refuses new work while the owner is busy.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Error returned when the shared compute owner stops accepting work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActorError {
    /// The owner thread could not be started or its initializer failed.
    Startup(String),
    /// The owner thread has stopped.
    Stopped,
    /// Work was refused because the owner thread is busy ([`ComputeActor::try_call`]).
    Busy,
}

impl fmt::Display for ActorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Startup(message) => write!(f, "compute actor startup failed: {message}"),
            Self::Stopped => write!(f, "compute actor has stopped"),
            Self::Busy => write!(f, "compute actor is busy"),
        }
    }
}

impl std::error::Error for ActorError {}

/// Holds one unit of pending work; releases it on drop, so the slot is freed
/// when the job finishes, panics, or is dropped without ever running.
struct PendingSlot(Arc<AtomicUsize>);

impl Drop for PendingSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

type ActorJob<T> = Box<dyn FnOnce(&mut T) + Send + 'static>;

/// A single-owner thread for a device and all resources created from it.
///
/// Device handles stay inside the owner thread. Callers submit operations
/// and receive plain results; they never obtain mutable access to the
/// device itself. A long-running training operation naturally excludes
/// other work until it returns, preserving serialized GPU ownership.
pub struct ComputeActor<T: Send + 'static> {
    tx: std::sync::mpsc::Sender<ActorJob<T>>,
    pending: Arc<AtomicUsize>,
}

impl<T: Send + 'static> Clone for ComputeActor<T> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            pending: Arc::clone(&self.pending),
        }
    }
}

impl<T: Send + 'static> ComputeActor<T> {
    /// Start the owner thread. `initialize` runs on it and creates the owned
    /// value; its error is returned as [`ActorError::Startup`].
    pub fn spawn(
        name: impl Into<String>,
        initialize: impl FnOnce() -> Result<T, String> + Send + 'static,
    ) -> Result<Self, ActorError> {
        let (tx, rx) = std::sync::mpsc::channel::<ActorJob<T>>();
        let pending = Arc::new(AtomicUsize::new(0));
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
        Ok(Self { tx, pending })
    }

    /// Run `operation` on the owner thread and wait for its result. Calls are
    /// serialized: the operation waits for work already submitted.
    pub fn call<R: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, ActorError> {
        self.submit(operation)
    }

    /// Like [`ComputeActor::call`], but refuses with [`ActorError::Busy`] if any
    /// work is queued or running, instead of waiting for it.
    pub fn try_call<R: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, ActorError> {
        // Claim the idle slot atomically: only one caller can move 0 -> 1.
        if self
            .pending
            .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(ActorError::Busy);
        }
        self.send(operation)
    }

    fn submit<R: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, ActorError> {
        self.pending.fetch_add(1, Ordering::SeqCst);
        self.send(operation)
    }

    /// Sends a job whose pending slot is already counted. The slot is released
    /// by [`PendingSlot`] on every path.
    fn send<R: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, ActorError> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        let slot = PendingSlot(Arc::clone(&self.pending));
        let sent = self.tx.send(Box::new(move |device| {
            let result = operation(device);
            // Free the slot before replying, so a caller that has its result
            // never observes a stale busy state.
            drop(slot);
            let _ = reply_tx.send(result);
        }));
        if sent.is_err() {
            // The unsent job (and its slot) is dropped with the error.
            return Err(ActorError::Stopped);
        }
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
        let Err(error) = ComputeActor::<()>::spawn("compute-test-failure", || {
            Err("no supported GPU".to_string())
        }) else {
            panic!("initialization should fail");
        };
        assert_eq!(error, ActorError::Startup("no supported GPU".into()));
    }

    #[test]
    fn try_call_refuses_while_busy_and_recovers() {
        use std::sync::mpsc;
        let actor = ComputeActor::spawn("compute-test-busy", || Ok::<_, String>(0usize)).unwrap();
        let (started_tx, started_rx) = mpsc::sync_channel(0);
        let (release_tx, release_rx) = mpsc::sync_channel::<()>(0);
        let long = actor.clone();
        let handle = std::thread::spawn(move || {
            long.call(move |_| {
                started_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            })
            .unwrap();
        });
        started_rx.recv().unwrap();
        assert_eq!(actor.try_call(|v| *v).unwrap_err(), ActorError::Busy);
        release_tx.send(()).unwrap();
        handle.join().unwrap();
        assert_eq!(actor.try_call(|v| *v).unwrap(), 0);
    }

    #[test]
    fn panicking_operation_stops_the_actor_and_does_not_leave_it_busy() {
        let actor = ComputeActor::spawn("compute-test-panic", || Ok::<_, String>(0usize)).unwrap();
        let result = actor.call(|_| -> usize { panic!("operation failed") });
        assert_eq!(result.unwrap_err(), ActorError::Stopped);
        // Not Busy forever: the slot was released, the actor reports Stopped.
        assert_eq!(actor.try_call(|v| *v).unwrap_err(), ActorError::Stopped);
        assert_eq!(actor.call(|v| *v).unwrap_err(), ActorError::Stopped);
    }
}
