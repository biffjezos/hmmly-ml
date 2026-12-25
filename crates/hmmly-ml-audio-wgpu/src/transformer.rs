//! Generation with the music Transformer on a wgpu device, step for step the
//! CPU reference's. Embedding lookups and the memory state stay on the host.
//! The arithmetic is `f32`, as the reference's, whatever precision the model
//! is stored in.

use hmmly_compute::ComputeError;
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::artifact::MusicTransformer;
use hmmly_ml_audio::config::{CODEBOOK_SIZE, CODEBOOKS};
use hmmly_ml_audio::generate::{Engine, GenerateError, chunk_positions};
use hmmly_ml_audio::model::{Block, EPS, Frame, ROPE_THETA};
use hmmly_ml_llm_ops::{rope_apply_at, wgsl};

use crate::gpu::{self, Gpu, Values, params};
use crate::shape;

/// Multiplications one dispatch does, about, so that a browser's watchdog
/// lets it finish.
const WORK_PER_DISPATCH: usize = 1 << 27;
/// Elements one elementwise dispatch changes.
const ELEMENTS_PER_DISPATCH: usize = 1 << 20;

/// The pieces of `rows` rows, each costing `cost` multiplications, that do
/// about `budget` of them.
fn pieces(rows: usize, cost: usize, budget: usize) -> impl Iterator<Item = [usize; 2]> {
    let step = (budget / cost.max(1)).max(1);
    (0..rows)
        .step_by(step)
        .map(move |first| [first, step.min(rows - first)])
}

struct Kernels {
    matmul: wgpu::ComputePipeline,
    rms_norm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    swiglu: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(gpu: &Gpu) -> Self {
        let build = |source| gpu::pipeline(&gpu.device, source, "main");
        Self {
            matmul: build(wgsl::MATMUL),
            rms_norm: build(wgsl::RMS_NORM),
            rope: build(wgsl::ROPE),
            attention: build(wgsl::ATTENTION),
            swiglu: build(wgsl::SWIGLU),
            add: build(wgsl::ADD),
        }
    }
}

/// One block's weights on the device, each matrix in its own buffer, so that
/// none is larger than it must be.
struct Weights {
    q: Values,
    k: Values,
    v: Values,
    o: Values,
    gate: Values,
    up: Values,
    down: Values,
    norm1: Values,
    norm2: Values,
}

/// The rows of `matrix`, `[heads * head_dim, inner]`, so that each head of
/// its product comes out in the neighbouring pairs the rotation takes, as the
/// reference reorders it. Queries and keys are reordered alike, so their dot
/// products do not change.
fn paired_rows(matrix: &[f32], head_dim: usize, inner: usize) -> Vec<f32> {
    matrix
        .chunks_exact(head_dim * inner)
        .flat_map(|head| {
            let (first, second) = head.split_at(head_dim / 2 * inner);
            first
                .chunks_exact(inner)
                .zip(second.chunks_exact(inner))
                .flat_map(|(a, b)| a.iter().chain(b).copied())
        })
        .collect()
}

impl Weights {
    fn new(gpu: &Gpu, block: &Block<'_>, sizes: Sizes) -> Result<Self, ComputeError> {
        let head_dim = sizes.hidden / sizes.heads;
        let paired = |matrix| gpu.upload(&paired_rows(matrix, head_dim, sizes.hidden));
        Ok(Self {
            q: paired(block.q)?,
            k: paired(block.k)?,
            v: gpu.upload(block.v)?,
            o: gpu.upload(block.o)?,
            gate: gpu.upload(block.gate)?,
            up: gpu.upload(block.up)?,
            down: gpu.upload(block.down)?,
            norm1: gpu.upload(block.norm1)?,
            norm2: gpu.upload(block.norm2)?,
        })
    }
}

#[derive(Clone, Copy)]
struct Sizes {
    hidden: usize,
    ffn: usize,
    heads: usize,
    positions: usize,
}

/// Keys and values of one block since the chunk started.
struct Cache {
    keys: Values,
    values: Values,
}

/// The rows of a pass and what a block computes from them on the way, sized
/// for the longest pass.
struct Work {
    x: Values,
    normed: Values,
    queries: Values,
    /// New keys or values before they join the cache.
    fresh: Values,
    attended: Values,
    out: Values,
    gate: Values,
    up: Values,
    gated: Values,
}

/// Why the device did not do what was asked.
fn failed(error: impl std::fmt::Display) -> GenerateError {
    GenerateError::Engine(error.to_string())
}

/// What `guarded` needs: a generation error from a device error.
struct Failure(GenerateError);

impl From<ComputeError> for Failure {
    fn from(error: ComputeError) -> Self {
        Self(failed(error))
    }
}

/// The parts of a model on the device.
struct Core {
    gpu: Gpu,
    kernels: Kernels,
    sizes: Sizes,
    blocks: Vec<Weights>,
    memory_block: Weights,
    heads: Vec<Values>,
    /// Cosine and sine of every position and pair of a head.
    turns: Values,
    caches: Vec<Cache>,
    memory_cache: Cache,
    work: Work,
    row: Values,
    scores: Values,
    /// Positions in the caches.
    past: usize,
    /// Multiplications of one dispatch.
    budget: usize,
}

impl Core {
    fn new(gpu: Gpu, model: &MusicTransformer) -> Result<Self, ComputeError> {
        let config = model.config();
        let sizes = Sizes {
            hidden: config.hidden_size,
            ffn: config.feed_forward_size,
            heads: config.attention_heads,
            positions: chunk_positions(config),
        };
        let layout = model.layout();
        let cache = |positions: usize| -> Result<Cache, ComputeError> {
            Ok(Cache {
                keys: gpu.zeros(positions * sizes.hidden)?,
                values: gpu.zeros(positions * sizes.hidden)?,
            })
        };
        let rows = sizes.positions.max(config.memory_tokens);
        let (wide, deep) = (rows * sizes.hidden, rows * sizes.ffn);
        let head_dim = sizes.hidden / sizes.heads;
        // The reference's own rotation of (1, 0) pairs.
        let mut turns = [1.0, 0.0].repeat(rows * head_dim / 2);
        rope_apply_at(&mut turns, rows, 1, head_dim, ROPE_THETA, 0, false)
            .map_err(|error| ComputeError::Unsupported(error.to_string()))?;
        Ok(Self {
            kernels: Kernels::new(&gpu),
            sizes,
            blocks: layout
                .blocks
                .iter()
                .map(|block| Weights::new(&gpu, block, sizes))
                .collect::<Result<_, _>>()?,
            memory_block: Weights::new(&gpu, &layout.memory_block, sizes)?,
            heads: layout
                .heads
                .chunks_exact(CODEBOOK_SIZE * sizes.hidden)
                .map(|head| gpu.upload(head))
                .collect::<Result<_, _>>()?,
            turns: gpu.upload(&turns)?,
            caches: (0..config.layers)
                .map(|_| cache(sizes.positions))
                .collect::<Result<_, _>>()?,
            memory_cache: cache(config.memory_tokens)?,
            work: Work {
                x: gpu.zeros(wide)?,
                normed: gpu.zeros(wide)?,
                queries: gpu.zeros(wide)?,
                fresh: gpu.zeros(wide)?,
                attended: gpu.zeros(wide)?,
                out: gpu.zeros(wide)?,
                gate: gpu.zeros(deep)?,
                up: gpu.zeros(deep)?,
                gated: gpu.zeros(deep)?,
            },
            row: gpu.zeros(sizes.hidden)?,
            scores: gpu.zeros(CODEBOOK_SIZE)?,
            past: 0,
            budget: WORK_PER_DISPATCH,
            gpu,
        })
    }

    fn matmul(
        &self,
        x: &Values,
        w: &Values,
        y: &Values,
        [rows, inner, cols]: [usize; 3],
    ) -> Result<(), ComputeError> {
        for [first, count] in pieces(rows, inner.saturating_mul(cols), self.budget) {
            let groups = shape::matmul([x.len, w.len, y.len], [first, count], inner, cols)?;
            let p = params(&[first, count, inner, cols], 0.0)?;
            self.gpu
                .dispatch(&self.kernels.matmul, &p, &[(1, x), (2, w), (3, y)], groups);
        }
        Ok(())
    }

    fn norm(&self, x: &Values, gain: &Values, y: &Values, rows: usize) -> Result<(), ComputeError> {
        let dim = self.sizes.hidden;
        let groups = shape::rms_norm([x.len, gain.len, y.len], [0, rows], dim)?;
        let p = params(&[0, rows, dim], EPS)?;
        let storage = [(1, x), (2, gain), (3, y)];
        self.gpu
            .dispatch(&self.kernels.rms_norm, &p, &storage, groups);
        Ok(())
    }

    fn rotate(&self, x: &Values, rows: usize, past: usize) -> Result<(), ComputeError> {
        let Sizes { hidden, heads, .. } = self.sizes;
        let head_dim = hidden / heads;
        let turns = &self.turns;
        let groups = shape::rope([x.len, turns.len], [0, rows], [heads, head_dim], past)?;
        let p = params(&[0, rows, heads, head_dim, past, 0], 0.0)?;
        self.gpu
            .dispatch(&self.kernels.rope, &p, &[(1, x), (2, turns)], groups);
        Ok(())
    }

    fn attention(&self, cache: &Cache, rows: usize, past: usize) -> Result<(), ComputeError> {
        let Sizes { hidden, heads, .. } = self.sizes;
        let head_dim = hidden / heads;
        let (q, out) = (&self.work.queries, &self.work.attended);
        let (keys, values) = (&cache.keys, &cache.values);
        let cost = hidden.saturating_mul(2 * (past + rows));
        for [first, count] in pieces(rows, cost, self.budget) {
            let lens = [q.len, keys.len, values.len, out.len];
            let groups = shape::attention(lens, [first, count], past, [heads, head_dim])?;
            let p = params(&[first, count, past, heads, heads, head_dim], 0.0)?;
            let storage = [(1, q), (2, keys), (3, values), (4, out)];
            self.gpu
                .dispatch(&self.kernels.attention, &p, &storage, groups);
        }
        Ok(())
    }

    /// `x += y` over the first `len` values.
    fn add(&self, x: &Values, y: &Values, len: usize) -> Result<(), ComputeError> {
        for first in (0..len).step_by(ELEMENTS_PER_DISPATCH) {
            let count = ELEMENTS_PER_DISPATCH.min(len - first);
            let groups = shape::elementwise(&[x.len, y.len], [first, count])?;
            let p = params(&[first, count], 0.0)?;
            self.gpu
                .dispatch(&self.kernels.add, &p, &[(1, x), (2, y)], groups);
        }
        Ok(())
    }

    fn swiglu(&self, len: usize) -> Result<(), ComputeError> {
        let Work {
            gate, up, gated, ..
        } = &self.work;
        for first in (0..len).step_by(ELEMENTS_PER_DISPATCH) {
            let count = ELEMENTS_PER_DISPATCH.min(len - first);
            let groups = shape::elementwise(&[gate.len, up.len, gated.len], [first, count])?;
            let p = params(&[first, count], 0.0)?;
            let storage = [(1, gate), (2, up), (3, gated)];
            self.gpu
                .dispatch(&self.kernels.swiglu, &p, &storage, groups);
        }
        Ok(())
    }

    /// One block over the `rows` rows of `x`, which come after `past`
    /// positions in `cache`, which gains their keys and values.
    fn block(
        &self,
        w: &Weights,
        cache: &Cache,
        rows: usize,
        past: usize,
    ) -> Result<(), ComputeError> {
        let Sizes { hidden, ffn, .. } = self.sizes;
        let s = &self.work;
        let square = [rows, hidden, hidden];
        let (wide, at) = (rows * hidden, past * hidden);

        self.norm(&s.x, &w.norm1, &s.normed, rows)?;
        self.matmul(&s.normed, &w.q, &s.queries, square)?;
        self.rotate(&s.queries, rows, past)?;
        self.matmul(&s.normed, &w.k, &s.fresh, square)?;
        self.rotate(&s.fresh, rows, past)?;
        self.gpu.copy(&s.fresh, &cache.keys, at, wide)?;
        self.matmul(&s.normed, &w.v, &s.fresh, square)?;
        self.gpu.copy(&s.fresh, &cache.values, at, wide)?;
        self.attention(cache, rows, past)?;
        self.matmul(&s.attended, &w.o, &s.out, square)?;
        self.add(&s.x, &s.out, wide)?;

        self.norm(&s.x, &w.norm2, &s.normed, rows)?;
        self.matmul(&s.normed, &w.gate, &s.gate, [rows, hidden, ffn])?;
        self.matmul(&s.normed, &w.up, &s.up, [rows, hidden, ffn])?;
        self.swiglu(rows * ffn)?;
        self.matmul(&s.gated, &w.down, &s.out, [rows, ffn, hidden])?;
        self.add(&s.x, &s.out, wide)
    }

    async fn memory_tokens(&self, state: &[f32]) -> Result<Vec<f32>, Failure> {
        self.gpu.write(&self.work.x, state)?;
        let rows = state.len() / self.sizes.hidden;
        self.block(&self.memory_block, &self.memory_cache, rows, 0)?;
        Ok(self.gpu.download_first(&self.work.x, state.len()).await?)
    }

    /// Runs `input` through all blocks after the cached positions and returns
    /// the output rows.
    async fn run(&mut self, input: &[f32]) -> Result<Vec<f32>, Failure> {
        let rows = input.len() / self.sizes.hidden;
        if rows == 0 || rows > self.sizes.positions - self.past {
            return Err(Failure(GenerateError::Engine("the chunk is full".into())));
        }
        self.gpu.write(&self.work.x, input)?;
        for (weights, cache) in self.blocks.iter().zip(&self.caches) {
            self.block(weights, cache, rows, self.past)?;
        }
        let out = self.gpu.download_first(&self.work.x, input.len()).await?;
        self.past += rows;
        Ok(out)
    }

    async fn logits(&self, row: &[f32]) -> Result<[Vec<f32>; CODEBOOKS], Failure> {
        self.gpu.write(&self.row, row)?;
        let mut logits: [Vec<f32>; CODEBOOKS] = Default::default();
        for (head, out) in self.heads.iter().zip(&mut logits) {
            let shape = [1, self.sizes.hidden, CODEBOOK_SIZE];
            self.matmul(&self.row, head, &self.scores, shape)?;
            *out = self.gpu.download(&self.scores).await?;
        }
        Ok(logits)
    }
}

/// The music Transformer on a wgpu device, ready to generate.
pub struct WgpuEngine<'a> {
    model: &'a MusicTransformer,
    core: Core,
}

impl<'a> WgpuEngine<'a> {
    /// Builds the kernels and puts `model` on `device`, with the caches and
    /// buffers of the longest chunk.
    ///
    /// # Errors
    /// [`ComputeError`] if the attention heads are wider than 256 or the
    /// device cannot hold a buffer the model needs. Nothing falls back to the
    /// CPU.
    pub async fn new(
        device: &WgpuDevice,
        model: &'a MusicTransformer,
    ) -> Result<Self, ComputeError> {
        let gpu = Gpu {
            device: device.device().clone(),
            queue: device.queue().clone(),
        };
        Self::on(gpu, model).await
    }

    pub(crate) async fn on(gpu: Gpu, model: &'a MusicTransformer) -> Result<Self, ComputeError> {
        let core = gpu
            .clone()
            .guarded(async move { Core::new(gpu, model) })
            .await?;
        Ok(Self { model, core })
    }
}

impl Engine for WgpuEngine<'_> {
    fn model(&self) -> &MusicTransformer {
        self.model
    }

    async fn start(
        &mut self,
        state: Option<&[f32]>,
        frames: &[Frame],
    ) -> Result<Vec<f32>, GenerateError> {
        let core = &mut self.core;
        let model = self.model;
        let gpu = core.gpu.clone();
        gpu.guarded(async {
            let layout = model.layout();
            let mut input = match state {
                None => layout.memory_bank.to_vec(),
                Some(state) if state.len() == layout.memory_bank.len() => {
                    core.memory_tokens(state).await?
                }
                Some(_) => {
                    let message = "the state has the wrong length".into();
                    return Err(Failure(GenerateError::Engine(message)));
                }
            };
            model.embed(&mut input, frames);
            core.past = 0;
            core.run(&input).await
        })
        .await
        .map_err(|failure| failure.0)
    }

    async fn step(&mut self, frame: Frame) -> Result<Vec<f32>, GenerateError> {
        let mut input = Vec::new();
        self.model.embed(&mut input, &[frame]);
        let gpu = self.core.gpu.clone();
        gpu.guarded(self.core.run(&input))
            .await
            .map_err(|failure| failure.0)
    }

    async fn logits(&mut self, row: &[f32]) -> Result<[Vec<f32>; CODEBOOKS], GenerateError> {
        if row.len() != self.core.sizes.hidden {
            return Err(GenerateError::Engine("the row has the wrong length".into()));
        }
        let gpu = self.core.gpu.clone();
        gpu.guarded(self.core.logits(row))
            .await
            .map_err(|failure| failure.0)
    }
}

#[cfg(test)]
mod tests {
    use hmmly_ml_audio::check::{CASES, TOLERANCE, compare_inference, model};
    use hmmly_ml_audio::config::Precision;
    use pollster::block_on;

    use super::*;
    use crate::test_device::gpu;

    #[test]
    fn the_shared_kernels_are_valid_wgsl() {
        for source in [
            wgsl::MATMUL,
            wgsl::RMS_NORM,
            wgsl::ROPE,
            wgsl::ATTENTION,
            wgsl::SWIGLU,
            wgsl::ADD,
        ] {
            let module = naga::front::wgsl::parse_str(source).unwrap();
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap();
        }
    }

    /// A budget so small that every product and attention takes several
    /// dispatches.
    #[test]
    fn work_split_over_dispatches_agrees_with_the_cpu() {
        let case = &CASES[1];
        let model = model(case, Precision::Float32).unwrap();
        let mut engine = block_on(WgpuEngine::on(gpu(), &model)).unwrap();
        engine.core.budget = 1 << 14;
        let found = block_on(compare_inference(&mut engine, case)).unwrap();
        assert!(found <= TOLERANCE, "{found}");
    }

    #[test]
    fn generation_agrees_with_the_cpu() {
        for case in &CASES {
            let model = model(case, Precision::Float32).unwrap();
            let mut engine = block_on(WgpuEngine::on(gpu(), &model)).unwrap();
            let found = block_on(compare_inference(&mut engine, case)).unwrap();
            assert!(found <= TOLERANCE, "{}: {found}", case.name);
        }
    }
}
