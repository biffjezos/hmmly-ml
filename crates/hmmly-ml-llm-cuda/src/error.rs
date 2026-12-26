use hmmly_compute::ComputeError;
use hmmly_ml_llm::model::ModelError;

/// Why the card did not do what was asked.
#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    /// What the CPU reference refuses too.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// The device refused, or a launch did not fit its buffers.
    #[error(transparent)]
    Device(#[from] ComputeError),
    /// A model these kernels do not compute.
    #[error("not supported on the GPU: {0}")]
    Unsupported(&'static str),
    /// An earlier update failed half way; the weights on the card are no
    /// model's.
    #[error("an earlier step failed; start again from a checkpoint")]
    Broken,
}
