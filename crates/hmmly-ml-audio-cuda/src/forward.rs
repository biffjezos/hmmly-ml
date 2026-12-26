//! One block's forward pass, step for step the CPU reference's. Generation
//! and training run this same code.

use cudarc::driver::CudaSlice;
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::CudaRuntime;

use crate::kernels::{In, Kernels, Real, Stored};
use hmmly_ml_audio::layout::BlockRanges;
use hmmly_ml_audio::model::EPS;

/// The model's sizes a pass needs.
#[derive(Clone, Copy)]
pub(crate) struct Sizes {
    pub(crate) hidden: usize,
    pub(crate) ffn: usize,
    pub(crate) heads: usize,
    pub(crate) memory: usize,
    /// The most positions one chunk holds.
    pub(crate) positions: usize,
}

/// One block's weights on the device.
pub(crate) struct BlockWeights<'a, R = f32> {
    pub(crate) q: In<'a, R>,
    pub(crate) k: In<'a, R>,
    pub(crate) v: In<'a, R>,
    pub(crate) o: In<'a, R>,
    pub(crate) gate: In<'a, R>,
    pub(crate) up: In<'a, R>,
    pub(crate) down: In<'a, R>,
    pub(crate) norm1: In<'a, R>,
    pub(crate) norm2: In<'a, R>,
}

impl<'a, R> BlockWeights<'a, R> {
    pub(crate) fn of(weights: &'a CudaSlice<R>, r: &BlockRanges) -> Self {
        let part = |range: &std::ops::Range<usize>| weights.slice(range.clone());
        Self {
            q: part(&r.q),
            k: part(&r.k),
            v: part(&r.v),
            o: part(&r.o),
            gate: part(&r.gate),
            up: part(&r.up),
            down: part(&r.down),
            norm1: part(&r.norm1),
            norm2: part(&r.norm2),
        }
    }
}

/// Keys and values of one block since the chunk started.
pub(crate) struct BlockCache<R = f32> {
    pub(crate) keys: CudaSlice<R>,
    pub(crate) values: CudaSlice<R>,
}

impl<R: Real> BlockCache<R> {
    pub(crate) fn new(runtime: &CudaRuntime, len: usize) -> Result<Self, ComputeError> {
        Ok(Self {
            keys: runtime.zeros(len)?,
            values: runtime.zeros(len)?,
        })
    }
}

/// The rows of a pass and what a block computes from them on the way, sized
/// for the longest pass.
pub(crate) struct Work<R = f32> {
    pub(crate) x: CudaSlice<R>,
    /// The first normalisation of `x`.
    pub(crate) n1: CudaSlice<R>,
    pub(crate) queries: CudaSlice<R>,
    pub(crate) attended: CudaSlice<R>,
    /// The largest score and the sum of exponentials of each row and head.
    pub(crate) stats: CudaSlice<f32>,
    /// A product about to be added to `x`.
    pub(crate) out: CudaSlice<R>,
    /// The second normalisation.
    pub(crate) n2: CudaSlice<R>,
    pub(crate) gate: CudaSlice<R>,
    pub(crate) up: CudaSlice<R>,
    pub(crate) gated: CudaSlice<R>,
}

impl<R: Real> Work<R> {
    pub(crate) fn new(runtime: &CudaRuntime, sizes: Sizes) -> Result<Self, ComputeError> {
        let rows = sizes.positions.max(sizes.memory);
        let (wide, deep) = (rows * sizes.hidden, rows * sizes.ffn);
        Ok(Self {
            x: runtime.zeros(wide)?,
            n1: runtime.zeros(wide)?,
            queries: runtime.zeros(wide)?,
            attended: runtime.zeros(wide)?,
            stats: runtime.zeros(rows * sizes.heads * 3)?,
            out: runtime.zeros(wide)?,
            n2: runtime.zeros(wide)?,
            gate: runtime.zeros(deep)?,
            up: runtime.zeros(deep)?,
            gated: runtime.zeros(deep)?,
        })
    }
}

/// The first half: causal self-attention of the `rows` rows of `x`, which come
/// after `past` positions in `cache`, added back to `x`. The caller has
/// checked that `past + rows` positions fit.
pub(crate) fn attend<R: Real>(
    kernels: &Kernels<R>,
    sizes: Sizes,
    w: &BlockWeights<'_, R>,
    cache: &mut BlockCache<R>,
    s: &mut Work<R>,
    rows: usize,
    past: usize,
) -> Result<(), ComputeError> {
    let Sizes { hidden, heads, .. } = sizes;
    let shape = [rows, heads, hidden / heads];
    let square = [rows, hidden, hidden];
    let (wide, start) = (rows * hidden, past * hidden);
    let end = start + wide;

    kernels.rms_norm(
        &s.x.slice(0..wide),
        &w.norm1,
        &mut s.n1.slice_mut(0..wide),
        rows,
        hidden,
        EPS,
    )?;
    let n1 = s.n1.slice(0..wide);
    let mut queries = s.queries.slice_mut(0..wide);
    kernels.matmul(&n1, &w.q, &mut queries, square, Stored::Layer)?;
    kernels.rope(&mut queries, shape, past, false)?;
    let mut keys = cache.keys.slice_mut(start..end);
    kernels.matmul(&n1, &w.k, &mut keys, square, Stored::Layer)?;
    kernels.rope(&mut keys, shape, past, false)?;
    let mut values = cache.values.slice_mut(start..end);
    kernels.matmul(&n1, &w.v, &mut values, square, Stored::Layer)?;
    kernels.attention(
        &s.queries.slice(0..wide),
        &cache.keys.slice(0..end),
        &cache.values.slice(0..end),
        &mut s.attended.slice_mut(0..wide),
        &mut s.stats.as_view_mut(),
        [past, rows, heads, hidden / heads],
    )?;
    kernels.matmul(
        &s.attended.slice(0..wide),
        &w.o,
        &mut s.out.slice_mut(0..wide),
        square,
        Stored::Layer,
    )?;
    kernels.add(&mut s.x.slice_mut(0..wide), &s.out.slice(0..wide), wide)
}

/// The second half: the gated feed-forward on the normalised `x`, added back
/// to it.
pub(crate) fn feed_forward<R: Real>(
    kernels: &Kernels<R>,
    sizes: Sizes,
    w: &BlockWeights<'_, R>,
    s: &mut Work<R>,
    rows: usize,
) -> Result<(), ComputeError> {
    let Sizes { hidden, ffn, .. } = sizes;
    let (wide, deep) = (rows * hidden, rows * ffn);

    kernels.rms_norm(
        &s.x.slice(0..wide),
        &w.norm2,
        &mut s.n2.slice_mut(0..wide),
        rows,
        hidden,
        EPS,
    )?;
    let n2 = s.n2.slice(0..wide);
    let up_shape = [rows, hidden, ffn];
    let mut gate = s.gate.slice_mut(0..deep);
    kernels.matmul(&n2, &w.gate, &mut gate, up_shape, Stored::Layer)?;
    let mut up = s.up.slice_mut(0..deep);
    kernels.matmul(&n2, &w.up, &mut up, up_shape, Stored::Layer)?;
    kernels.swiglu(
        &s.gate.slice(0..deep),
        &s.up.slice(0..deep),
        &mut s.gated.slice_mut(0..deep),
        deep,
    )?;
    kernels.matmul(
        &s.gated.slice(0..deep),
        &w.down,
        &mut s.out.slice_mut(0..wide),
        [rows, ffn, hidden],
        Stored::Layer,
    )?;
    kernels.add(&mut s.x.slice_mut(0..wide), &s.out.slice(0..wide), wide)
}
