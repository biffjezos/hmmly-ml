//! The Full-Song pass on a CUDA device, step for step the CPU reference's
//! block. Embedding lookups and the memory state stay on the host.

use cudarc::driver::CudaSlice;
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_audio::artifact::FullSongModel;
use hmmly_ml_audio::config::{CODEBOOK_SIZE, CODEBOOKS};
use hmmly_ml_audio::generate::{Engine, GenerateError, max_history};
use hmmly_ml_audio::model::{Block, Frame};

use crate::kernels::Kernels;
use crate::shape::MAX_HEAD_DIM;

/// One block's weights on the device.
struct DeviceBlock {
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    o: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    down: CudaSlice<f32>,
    norm1: CudaSlice<f32>,
    norm2: CudaSlice<f32>,
}

/// Keys and values of one block since the chunk started.
struct BlockCache {
    keys: CudaSlice<f32>,
    values: CudaSlice<f32>,
}

/// Buffers for the intermediate results, sized for the longest pass.
struct Scratch {
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    queries: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    out: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    gated: CudaSlice<f32>,
}

#[derive(Clone, Copy)]
struct Sizes {
    hidden: usize,
    ffn: usize,
    heads: usize,
    memory: usize,
    /// The most positions one chunk holds.
    positions: usize,
}

/// A model on a CUDA device, ready to generate.
pub struct CudaEngine<'a> {
    model: &'a FullSongModel,
    runtime: &'a CudaRuntime,
    kernels: Kernels,
    sizes: Sizes,
    blocks: Vec<DeviceBlock>,
    memory_block: DeviceBlock,
    heads: Vec<CudaSlice<f32>>,
    caches: Vec<BlockCache>,
    memory_cache: BlockCache,
    /// Positions in the caches.
    past: usize,
    scratch: Scratch,
    row: CudaSlice<f32>,
    scores: CudaSlice<f32>,
}

fn upload_block(runtime: &CudaRuntime, w: &Block<'_>) -> Result<DeviceBlock, ComputeError> {
    Ok(DeviceBlock {
        q: runtime.upload(w.q)?,
        k: runtime.upload(w.k)?,
        v: runtime.upload(w.v)?,
        o: runtime.upload(w.o)?,
        gate: runtime.upload(w.gate)?,
        up: runtime.upload(w.up)?,
        down: runtime.upload(w.down)?,
        norm1: runtime.upload(w.norm1)?,
        norm2: runtime.upload(w.norm2)?,
    })
}

fn cache(runtime: &CudaRuntime, len: usize) -> Result<BlockCache, ComputeError> {
    Ok(BlockCache {
        keys: runtime.zeros(len)?,
        values: runtime.zeros(len)?,
    })
}

/// Runs the first `rows` rows of the scratch `x` through one block, after
/// `past` positions in `cache`.
fn run_block(
    kernels: &Kernels,
    sizes: Sizes,
    w: &DeviceBlock,
    cache: &mut BlockCache,
    s: &mut Scratch,
    rows: usize,
    past: usize,
) -> Result<(), ComputeError> {
    let Sizes {
        hidden, ffn, heads, ..
    } = sizes;
    let head_dim = hidden / heads;
    let square = [rows, hidden, hidden];
    // The callers have checked that `past + rows` positions fit.
    let start = past * hidden;
    let end = start + rows * hidden;

    kernels.rms_norm(&s.x, &w.norm1, &mut s.normed, rows, hidden)?;
    kernels.matmul(&s.normed, &w.q, &mut s.queries.as_view_mut(), square)?;
    kernels.rope(&mut s.queries.as_view_mut(), rows, heads, head_dim, past)?;
    let mut keys = cache.keys.slice_mut(start..end);
    kernels.matmul(&s.normed, &w.k, &mut keys, square)?;
    kernels.rope(&mut keys, rows, heads, head_dim, past)?;
    let mut values = cache.values.slice_mut(start..end);
    kernels.matmul(&s.normed, &w.v, &mut values, square)?;
    kernels.attention(
        &s.queries,
        &cache.keys,
        &cache.values,
        &mut s.attended,
        [past, rows, heads, head_dim],
    )?;
    kernels.matmul(&s.attended, &w.o, &mut s.out.as_view_mut(), square)?;
    kernels.add(&mut s.x, &s.out, rows * hidden)?;

    kernels.rms_norm(&s.x, &w.norm2, &mut s.normed, rows, hidden)?;
    kernels.matmul(
        &s.normed,
        &w.gate,
        &mut s.gate.as_view_mut(),
        [rows, hidden, ffn],
    )?;
    kernels.matmul(
        &s.normed,
        &w.up,
        &mut s.up.as_view_mut(),
        [rows, hidden, ffn],
    )?;
    kernels.swiglu(&s.gate, &s.up, &mut s.gated, rows * ffn)?;
    kernels.matmul(
        &s.gated,
        &w.down,
        &mut s.out.as_view_mut(),
        [rows, ffn, hidden],
    )?;
    kernels.add(&mut s.x, &s.out, rows * hidden)
}

fn failed(error: impl std::fmt::Display) -> GenerateError {
    GenerateError::Engine(error.to_string())
}

impl<'a> CudaEngine<'a> {
    /// Compiles the kernels and puts `model` on the device of `runtime`,
    /// with the caches and buffers of the longest chunk.
    ///
    /// # Errors
    /// [`ComputeError`] if the attention heads are wider than 256, the device
    /// is older than Pascal, or it lacks the memory. Nothing falls back to
    /// the CPU.
    pub fn new(runtime: &'a CudaRuntime, model: &'a FullSongModel) -> Result<Self, ComputeError> {
        let config = model.config();
        if config.hidden_size / config.attention_heads > MAX_HEAD_DIM {
            return Err(ComputeError::Unsupported(
                "attention heads wider than 256".into(),
            ));
        }
        // The loader's bounds keep these far from overflowing.
        let sizes = Sizes {
            hidden: config.hidden_size,
            ffn: config.feed_forward_size,
            heads: config.attention_heads,
            memory: config.memory_tokens,
            positions: config.memory_tokens + max_history(config) + 1 + config.chunk_frames,
        };
        let layout = model.layout();
        let rows = sizes.positions.max(sizes.memory);
        let (wide, deep) = (rows * sizes.hidden, rows * sizes.ffn);
        let kernels = Kernels::load(runtime)?;
        let blocks = layout
            .blocks
            .iter()
            .map(|w| upload_block(runtime, w))
            .collect::<Result<_, _>>()?;
        let heads = layout
            .heads
            .chunks_exact(CODEBOOK_SIZE * sizes.hidden)
            .map(|head| runtime.upload(head))
            .collect::<Result<_, _>>()?;
        let caches = (0..config.layers)
            .map(|_| cache(runtime, sizes.positions * sizes.hidden))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            model,
            runtime,
            kernels,
            sizes,
            blocks,
            memory_block: upload_block(runtime, &layout.memory_block)?,
            heads,
            caches,
            memory_cache: cache(runtime, sizes.memory * sizes.hidden)?,
            past: 0,
            scratch: Scratch {
                x: runtime.zeros(wide)?,
                normed: runtime.zeros(wide)?,
                queries: runtime.zeros(wide)?,
                attended: runtime.zeros(wide)?,
                out: runtime.zeros(wide)?,
                gate: runtime.zeros(deep)?,
                up: runtime.zeros(deep)?,
                gated: runtime.zeros(deep)?,
            },
            row: runtime.zeros(sizes.hidden)?,
            scores: runtime.zeros(CODEBOOK_SIZE)?,
        })
    }

    /// Puts `input` into the scratch `x` and returns its number of rows.
    fn load_rows(&mut self, input: &[f32]) -> Result<usize, ComputeError> {
        self.runtime
            .write(input, &mut self.scratch.x.slice_mut(0..input.len()))?;
        Ok(input.len() / self.sizes.hidden)
    }

    /// Runs `input` through all blocks after the cached positions and returns
    /// the output rows.
    fn run(&mut self, input: &[f32]) -> Result<Vec<f32>, GenerateError> {
        let rows = input.len() / self.sizes.hidden;
        if rows == 0 || rows > self.sizes.positions - self.past {
            return Err(GenerateError::Engine("the chunk is full".into()));
        }
        let rows = self.load_rows(input).map_err(failed)?;
        for (w, cache) in self.blocks.iter().zip(&mut self.caches) {
            run_block(
                &self.kernels,
                self.sizes,
                w,
                cache,
                &mut self.scratch,
                rows,
                self.past,
            )
            .map_err(failed)?;
        }
        self.past += rows;
        self.runtime
            .read(&self.scratch.x.slice(0..input.len()))
            .map_err(failed)
    }

    fn memory_tokens(&mut self, state: Option<&[f32]>) -> Result<Vec<f32>, GenerateError> {
        let Some(state) = state else {
            return Ok(self.model.layout().memory_bank.to_vec());
        };
        if state.len() != self.sizes.memory * self.sizes.hidden {
            return Err(GenerateError::Engine(
                "the state has the wrong length".into(),
            ));
        }
        let rows = self.load_rows(state).map_err(failed)?;
        run_block(
            &self.kernels,
            self.sizes,
            &self.memory_block,
            &mut self.memory_cache,
            &mut self.scratch,
            rows,
            0,
        )
        .map_err(failed)?;
        self.runtime
            .read(&self.scratch.x.slice(0..state.len()))
            .map_err(failed)
    }
}

impl Engine for CudaEngine<'_> {
    fn model(&self) -> &FullSongModel {
        self.model
    }

    fn start(
        &mut self,
        state: Option<&[f32]>,
        frames: &[Frame],
    ) -> Result<Vec<f32>, GenerateError> {
        let mut input = self.memory_tokens(state)?;
        self.model.embed(&mut input, frames);
        self.past = 0;
        self.run(&input)
    }

    fn step(&mut self, frame: Frame) -> Result<Vec<f32>, GenerateError> {
        let mut input = Vec::new();
        self.model.embed(&mut input, &[frame]);
        self.run(&input)
    }

    fn logits(&mut self, row: &[f32]) -> Result<[Vec<f32>; CODEBOOKS], GenerateError> {
        let hidden = self.sizes.hidden;
        self.runtime
            .write(row, &mut self.row.as_view_mut())
            .map_err(failed)?;
        let mut logits: [Vec<f32>; CODEBOOKS] = Default::default();
        for (head, out) in self.heads.iter().zip(&mut logits) {
            self.kernels
                .matmul(
                    &self.row,
                    head,
                    &mut self.scores.as_view_mut(),
                    [1, hidden, CODEBOOK_SIZE],
                )
                .map_err(failed)?;
            *out = self.runtime.read(&self.scores.as_view()).map_err(failed)?;
        }
        Ok(logits)
    }
}
