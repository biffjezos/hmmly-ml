//! The CUDA kernels every model's Transformer uses: matrix products (its own
//! or cuBLAS), norms, the feed-forward, the loss and the optimizer, in `f32`
//! and 16-bit storage. A model's crate adds its own kernels beside them.

mod kernels;
mod precision;
pub mod shape;
mod tiles;

pub use kernels::{
    In, Kernels, Out, REAL_BF16, REAL_F16, REAL_F32, REDUCE, Real, Step, Stored, refused,
};
pub use precision::{Cublas, Heads, Held, Matmul, storage};
pub use tiles::variants_for;
