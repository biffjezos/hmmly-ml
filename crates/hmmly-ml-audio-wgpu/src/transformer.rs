//! Generation with the music Transformer on a wgpu device, step for step the
//! CPU reference's. Embedding lookups and the memory state stay on the host.
//! The weights are held in the model's precision, packed two to a word in a
//! half format; the arithmetic, and the caches, are `f32`, as the
//! reference's.

use hmmly_compute::{ComputeError, DType};
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::artifact::MusicTransformer;
use hmmly_ml_audio::config::{CODEBOOK_SIZE, CODEBOOKS, GeneratorConfig};
use hmmly_ml_audio::generate::{Engine, GenerateError, chunk_positions};
use hmmly_ml_audio::model::{Block, EPS, Frame, ROPE_THETA, interleave};
use hmmly_ml_ops::{rope_apply_at, wgsl};

use crate::shape;
use hmmly_ml_wgpu::{
    self as gpu, ELEMENTS_PER_DISPATCH, Gpu, Stored, Values, WORK_PER_DISPATCH, params, pieces,
};

pub(crate) struct Kernels {
    /// Products with rows of the pass.
    pub(crate) matmul: wgpu::ComputePipeline,
    /// Products with a matrix of weights.
    pub(crate) weighted: wgpu::ComputePipeline,
    rms_norm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    swiglu: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(gpu: &Gpu, dtype: DType) -> Self {
        let build = |source| gpu::pipeline(gpu.device(), source, "main");
        let plain = wgsl::with_format(wgsl::MATMUL, DType::F32);
        Self {
            matmul: build(&plain),
            weighted: build(&wgsl::with_format(wgsl::MATMUL, dtype)),
            rms_norm: build(&wgsl::with_format(wgsl::RMS_NORM, dtype)),
            rope: build(wgsl::ROPE),
            attention: build(wgsl::ATTENTION),
            swiglu: build(wgsl::SWIGLU),
            add: build(wgsl::ADD),
        }
    }
}

/// One block's weights on the device, each matrix in its own buffer, so that
/// none is larger than it must be.
pub(crate) struct Weights<T = Stored> {
    pub(crate) q: T,
    pub(crate) k: T,
    pub(crate) v: T,
    pub(crate) o: T,
    pub(crate) gate: T,
    pub(crate) up: T,
    pub(crate) down: T,
    pub(crate) norm1: T,
    pub(crate) norm2: T,
}

impl<T> Weights<T> {
    /// The matrices in the order of the file; the first two hold their rows
    /// reordered.
    pub(crate) fn fields(&self) -> [&T; 9] {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.o,
            &self.gate,
            &self.up,
            &self.down,
            &self.norm1,
            &self.norm2,
        ]
    }
}

impl Weights<Values> {
    /// Buffers of zeros of the same sizes, for gradients.
    pub(crate) fn zeros(gpu: &Gpu, sizes: Sizes) -> Result<Self, ComputeError> {
        let Sizes { hidden, ffn, .. } = sizes;
        let square = || gpu.zeros(hidden * hidden);
        Ok(Self {
            q: square()?,
            k: square()?,
            v: square()?,
            o: square()?,
            gate: gpu.zeros(ffn * hidden)?,
            up: gpu.zeros(ffn * hidden)?,
            down: gpu.zeros(hidden * ffn)?,
            norm1: gpu.zeros(hidden)?,
            norm2: gpu.zeros(hidden)?,
        })
    }
}

impl Weights {
    pub(crate) fn new(
        gpu: &Gpu,
        block: &Block<'_>,
        sizes: Sizes,
        dtype: DType,
    ) -> Result<Self, ComputeError> {
        let head_dim = sizes.hidden / sizes.heads;
        let upload = |matrix: &[f32]| gpu.upload_stored(matrix, dtype);
        let paired = |matrix| upload(&interleave(matrix, head_dim, sizes.hidden));
        // The matrices' rows are reordered, so that the queries and keys come
        // out as the reference reorders them.
        Ok(Self {
            q: paired(block.q)?,
            k: paired(block.k)?,
            v: upload(block.v)?,
            o: upload(block.o)?,
            gate: upload(block.gate)?,
            up: upload(block.up)?,
            down: upload(block.down)?,
            norm1: upload(block.norm1)?,
            norm2: upload(block.norm2)?,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Sizes {
    pub(crate) hidden: usize,
    pub(crate) ffn: usize,
    pub(crate) heads: usize,
    pub(crate) positions: usize,
    /// Rows of the longest pass, over the frames or over the memory tokens.
    pub(crate) rows: usize,
}

impl Sizes {
    pub(crate) fn of(config: &GeneratorConfig) -> Self {
        let positions = chunk_positions(config);
        Self {
            hidden: config.hidden_size,
            ffn: config.feed_forward_size,
            heads: config.attention_heads,
            positions,
            rows: positions.max(config.memory_tokens),
        }
    }
}

/// Keys and values of one block since the chunk started.
pub(crate) struct Cache {
    pub(crate) keys: Values,
    pub(crate) values: Values,
}

impl Cache {
    pub(crate) fn new(gpu: &Gpu, len: usize) -> Result<Self, ComputeError> {
        Ok(Self {
            keys: gpu.zeros(len)?,
            values: gpu.zeros(len)?,
        })
    }
}

/// The rows of a pass and what a block computes from them on the way, sized
/// for the longest pass.
pub(crate) struct Work {
    pub(crate) x: Values,
    /// The normed rows before the attention.
    pub(crate) normed: Values,
    /// The normed rows before the feed-forward.
    pub(crate) normed2: Values,
    pub(crate) queries: Values,
    /// New keys or values before they join the cache.
    fresh: Values,
    pub(crate) attended: Values,
    out: Values,
    pub(crate) gate: Values,
    pub(crate) up: Values,
    pub(crate) gated: Values,
}

impl Work {
    fn new(gpu: &Gpu, sizes: Sizes) -> Result<Self, ComputeError> {
        let (wide, deep) = (sizes.rows * sizes.hidden, sizes.rows * sizes.ffn);
        Ok(Self {
            x: gpu.zeros(wide)?,
            normed: gpu.zeros(wide)?,
            normed2: gpu.zeros(wide)?,
            queries: gpu.zeros(wide)?,
            fresh: gpu.zeros(wide)?,
            attended: gpu.zeros(wide)?,
            out: gpu.zeros(wide)?,
            gate: gpu.zeros(deep)?,
            up: gpu.zeros(deep)?,
            gated: gpu.zeros(deep)?,
        })
    }
}

/// What a forward pass through the blocks runs with.
pub(crate) struct Pass {
    pub(crate) gpu: Gpu,
    pub(crate) kernels: Kernels,
    pub(crate) sizes: Sizes,
    /// Cosine and sine of every position and pair of a head.
    turns: Values,
    pub(crate) work: Work,
    /// Multiplications of one dispatch.
    pub(crate) budget: usize,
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

impl Pass {
    pub(crate) fn new(gpu: Gpu, config: &GeneratorConfig) -> Result<Self, ComputeError> {
        let dtype = config.precision.dtype();
        let sizes = Sizes::of(config);
        let head_dim = sizes.hidden / sizes.heads;
        // The reference's own rotation of (1, 0) pairs.
        let mut turns = [1.0, 0.0].repeat(sizes.rows * head_dim / 2);
        rope_apply_at(&mut turns, sizes.rows, 1, head_dim, ROPE_THETA, 0, false)
            .map_err(|error| ComputeError::Unsupported(error.to_string()))?;
        Ok(Self {
            kernels: Kernels::new(&gpu, dtype),
            sizes,
            turns: gpu.upload(&turns)?,
            work: Work::new(&gpu, sizes)?,
            budget: WORK_PER_DISPATCH,
            gpu,
        })
    }

    /// `y = x w^T` with a matrix of weights.
    pub(crate) fn matmul(
        &self,
        x: &Values,
        w: &Stored,
        y: &Values,
        sizes: [usize; 3],
    ) -> Result<(), ComputeError> {
        let kernel = &self.kernels.weighted;
        let weights = (&w.words, w.len);
        self.gpu
            .product(kernel, self.budget, [x, y], weights, sizes, [false, false])
    }

    fn norm(&self, x: &Values, gain: &Stored, y: &Values, rows: usize) -> Result<(), ComputeError> {
        let dim = self.sizes.hidden;
        let groups = shape::rms_norm([x.len, gain.len, y.len], [0, rows], dim)?;
        let p = params(&[0, rows, dim], EPS)?;
        let storage = [(1, x), (2, &gain.words), (3, y)];
        self.gpu
            .dispatch(&self.kernels.rms_norm, &p, &storage, groups);
        Ok(())
    }

    pub(crate) fn rotate(
        &self,
        x: &Values,
        rows: usize,
        past: usize,
        inverse: bool,
    ) -> Result<(), ComputeError> {
        let Sizes { hidden, heads, .. } = self.sizes;
        let head_dim = hidden / heads;
        let turns = &self.turns;
        let groups = shape::rope([x.len, turns.len], [0, rows], [heads, head_dim], past)?;
        let p = params(&[0, rows, heads, head_dim, past, usize::from(inverse)], 0.0)?;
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
            let p = params(
                &[first, count, past, heads, heads, head_dim, past + rows],
                0.0,
            )?;
            let storage = [(1, q), (2, keys), (3, values), (4, out)];
            self.gpu
                .dispatch(&self.kernels.attention, &p, &storage, groups);
        }
        Ok(())
    }

    pub(crate) fn add(&self, x: &Values, y: &Values, len: usize) -> Result<(), ComputeError> {
        self.gpu.add(&self.kernels.add, x, y, len)
    }

    fn swiglu(&self, len: usize) -> Result<(), ComputeError> {
        let Work {
            gate, up, gated, ..
        } = &self.work;
        for [first, count] in pieces(len, 1, ELEMENTS_PER_DISPATCH) {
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
    pub(crate) fn block(
        &self,
        w: &Weights,
        cache: &Cache,
        rows: usize,
        past: usize,
    ) -> Result<(), ComputeError> {
        self.attend(w, cache, rows, past)?;
        self.feed_forward(w, rows)
    }

    /// The first half of [`Self::block`]: `x` plus the attention.
    pub(crate) fn attend(
        &self,
        w: &Weights,
        cache: &Cache,
        rows: usize,
        past: usize,
    ) -> Result<(), ComputeError> {
        let hidden = self.sizes.hidden;
        let s = &self.work;
        let square = [rows, hidden, hidden];
        let (wide, at) = (rows * hidden, past * hidden);

        self.norm(&s.x, &w.norm1, &s.normed, rows)?;
        self.matmul(&s.normed, &w.q, &s.queries, square)?;
        self.rotate(&s.queries, rows, past, false)?;
        self.matmul(&s.normed, &w.k, &s.fresh, square)?;
        self.rotate(&s.fresh, rows, past, false)?;
        self.gpu.copy(&s.fresh, &cache.keys, at, wide)?;
        self.matmul(&s.normed, &w.v, &s.fresh, square)?;
        self.gpu.copy(&s.fresh, &cache.values, at, wide)?;
        self.attention(cache, rows, past)?;
        self.matmul(&s.attended, &w.o, &s.out, square)?;
        self.add(&s.x, &s.out, wide)
    }

    /// The second half of [`Self::block`]: `x` plus the feed-forward.
    pub(crate) fn feed_forward(&self, w: &Weights, rows: usize) -> Result<(), ComputeError> {
        let Sizes { hidden, ffn, .. } = self.sizes;
        let s = &self.work;
        self.norm(&s.x, &w.norm2, &s.normed2, rows)?;
        self.matmul(&s.normed2, &w.gate, &s.gate, [rows, hidden, ffn])?;
        self.matmul(&s.normed2, &w.up, &s.up, [rows, hidden, ffn])?;
        self.swiglu(rows * ffn)?;
        self.matmul(&s.gated, &w.down, &s.out, [rows, ffn, hidden])?;
        self.add(&s.x, &s.out, rows * hidden)
    }
}

/// The parts of a model on the device.
struct Core {
    pass: Pass,
    blocks: Vec<Weights>,
    memory_block: Weights,
    heads: Vec<Stored>,
    caches: Vec<Cache>,
    memory_cache: Cache,
    row: Values,
    scores: Values,
    /// Positions in the caches.
    past: usize,
}

impl Core {
    fn new(gpu: Gpu, model: &MusicTransformer) -> Result<Self, ComputeError> {
        let config = model.config();
        let pass = Pass::new(gpu, config)?;
        let (sizes, gpu) = (pass.sizes, &pass.gpu);
        let dtype = config.precision.dtype();
        let layout = model.layout();
        Ok(Self {
            blocks: layout
                .blocks
                .iter()
                .map(|block| Weights::new(gpu, block, sizes, dtype))
                .collect::<Result<_, _>>()?,
            memory_block: Weights::new(gpu, &layout.memory_block, sizes, dtype)?,
            heads: layout
                .heads
                .chunks_exact(CODEBOOK_SIZE * sizes.hidden)
                .map(|head| gpu.upload_stored(head, dtype))
                .collect::<Result<_, _>>()?,
            caches: (0..config.layers)
                .map(|_| Cache::new(gpu, sizes.positions * sizes.hidden))
                .collect::<Result<_, _>>()?,
            memory_cache: Cache::new(gpu, config.memory_tokens * sizes.hidden)?,
            row: gpu.zeros(sizes.hidden)?,
            scores: gpu.zeros(CODEBOOK_SIZE)?,
            past: 0,
            pass,
        })
    }

    async fn memory_tokens(&self, state: &[f32]) -> Result<Vec<f32>, Failure> {
        self.pass.gpu.write(&self.pass.work.x, state)?;
        let rows = state.len() / self.pass.sizes.hidden;
        self.pass
            .block(&self.memory_block, &self.memory_cache, rows, 0)?;
        Ok(self
            .pass
            .gpu
            .download_first(&self.pass.work.x, state.len())
            .await?)
    }

    /// Runs `input` through all blocks after the cached positions and returns
    /// the output rows.
    async fn run(&mut self, input: &[f32]) -> Result<Vec<f32>, Failure> {
        let rows = input.len() / self.pass.sizes.hidden;
        if rows == 0 || rows > self.pass.sizes.positions - self.past {
            return Err(Failure(GenerateError::Engine("the chunk is full".into())));
        }
        self.pass.gpu.write(&self.pass.work.x, input)?;
        for (weights, cache) in self.blocks.iter().zip(&self.caches) {
            self.pass.block(weights, cache, rows, self.past)?;
        }
        let out = self
            .pass
            .gpu
            .download_first(&self.pass.work.x, input.len())
            .await?;
        self.past += rows;
        Ok(out)
    }

    async fn logits(&self, row: &[f32]) -> Result<[Vec<f32>; CODEBOOKS], Failure> {
        self.pass.gpu.write(&self.row, row)?;
        let mut logits: [Vec<f32>; CODEBOOKS] = Default::default();
        for (head, out) in self.heads.iter().zip(&mut logits) {
            let shape = [1, self.pass.sizes.hidden, CODEBOOK_SIZE];
            self.pass.matmul(&self.row, head, &self.scores, shape)?;
            *out = self.pass.gpu.download(&self.scores).await?;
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
        Self::on(Gpu::new(device), model).await
    }

    pub(crate) async fn on(gpu: Gpu, model: &'a MusicTransformer) -> Result<Self, ComputeError> {
        let core = gpu
            .clone()
            .guarded(|error| error, async move { Core::new(gpu, model) })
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
        let gpu = core.pass.gpu.clone();
        gpu.guarded(Failure::from, async {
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
        let gpu = self.core.pass.gpu.clone();
        gpu.guarded(Failure::from, self.core.run(&input))
            .await
            .map_err(|failure| failure.0)
    }

    async fn logits(&mut self, row: &[f32]) -> Result<[Vec<f32>; CODEBOOKS], GenerateError> {
        if row.len() != self.core.pass.sizes.hidden {
            return Err(GenerateError::Engine("the row has the wrong length".into()));
        }
        let gpu = self.core.pass.gpu.clone();
        gpu.guarded(Failure::from, self.core.logits(row))
            .await
            .map_err(|failure| failure.0)
    }
}

#[cfg(test)]
mod tests {
    use hmmly_ml_audio::check::{
        CASES, COARSE_TOLERANCE, HALVES, TOLERANCE, compare_inference, model,
    };
    use hmmly_ml_audio::config::Precision;
    use pollster::block_on;

    use super::*;
    use hmmly_ml_wgpu::test_device::gpu;

    #[test]
    fn the_shared_kernels_are_valid_wgsl() {
        let mut sources: Vec<String> = [
            wgsl::ROPE,
            wgsl::ATTENTION,
            wgsl::SWIGLU,
            wgsl::ADD,
            wgsl::SUM_ROWS,
            wgsl::SWIGLU_BWD,
            wgsl::CROSS_ENTROPY,
            wgsl::ATTENTION_DQ,
            wgsl::ATTENTION_DKV,
            wgsl::SQUARES,
        ]
        .map(String::from)
        .into();
        for dtype in [DType::F32, DType::F16, DType::Bf16] {
            for kernel in [
                wgsl::MATMUL,
                wgsl::RMS_NORM,
                wgsl::RMS_NORM_BWD,
                wgsl::ADAMW,
                wgsl::LOAD,
            ] {
                sources.push(wgsl::with_format(kernel, dtype));
            }
        }
        for source in &sources {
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
        engine.core.pass.budget = 1 << 14;
        let found = block_on(compare_inference(&mut engine, case)).unwrap();
        assert!(found <= TOLERANCE, "{found}");
    }

    #[test]
    fn half_models_generate_as_the_cpu_does() {
        for (precision, name, _) in HALVES {
            let model = model(&CASES[1], precision).unwrap();
            let mut engine = block_on(WgpuEngine::on(gpu(), &model)).unwrap();
            let found = block_on(compare_inference(&mut engine, &CASES[1])).unwrap();
            assert!(found <= COARSE_TOLERANCE, "{name}: {found}");
        }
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
