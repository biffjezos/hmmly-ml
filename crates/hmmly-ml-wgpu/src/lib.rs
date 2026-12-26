//! What a model's wgpu crate runs the shared kernels of `hmmly-ml-ops` with:
//! buffers, dispatches whose sizes are checked first, and reading back.

mod gpu;
mod kernels;
pub mod shape;
#[cfg(feature = "test-device")]
pub mod test_device;

pub use gpu::{
    DISPATCHES_PER_SUBMIT, ELEMENTS_PER_DISPATCH, Gpu, Stored, Values, WORK_PER_DISPATCH, padded,
    params, per_word, pieces, pipeline, words, words_of,
};
pub use kernels::{Heads, STRETCH, Update, turns};
