//! Generation on a CUDA device. Embedding lookups and the memory state stay on
//! the host. A half-precision model is held in half on the card, weights, rows
//! and caches, with the crate's own kernels or cuBLAS in the same format.

use cudarc::driver::CudaSlice;
use hmmly_compute::{ComputeError, DType};
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_audio::artifact::MusicTransformer;
use hmmly_ml_audio::config::{CODEBOOK_SIZE, CODEBOOKS};
use hmmly_ml_audio::generate::{Engine, GenerateError, max_history};
use hmmly_ml_audio::model::Frame;

use crate::Matmul;
use crate::forward::{BlockCache, BlockWeights, Sizes, Work, attend, feed_forward};
use crate::kernels::{Kernels, Real, Stored};
use crate::layout::Ranges;
use crate::shape::MAX_HEAD_DIM;

/// A model on a CUDA device, ready to generate.
pub struct CudaEngine<'a> {
    held: Held<'a>,
}

/// The engine by what the card holds the numbers as.
enum Held<'a> {
    Full(Box<Core<'a, f32>>),
    Half(Box<Core<'a, u16>>),
}

/// The engine itself.
struct Core<'a, R> {
    model: &'a MusicTransformer,
    runtime: &'a CudaRuntime,
    dtype: DType,
    kernels: Kernels<R>,
    sizes: Sizes,
    ranges: Ranges,
    weights: CudaSlice<R>,
    caches: Vec<BlockCache<R>>,
    memory_cache: BlockCache<R>,
    /// Positions in the caches.
    past: usize,
    work: Work<R>,
    row: CudaSlice<R>,
    scores: CudaSlice<R>,
}

impl Sizes {
    /// The sizes of `model`'s passes.
    ///
    /// # Errors
    /// [`ComputeError::Unsupported`] if the attention heads are wider than 256.
    pub(crate) fn of(model: &MusicTransformer) -> Result<Self, ComputeError> {
        let config = model.config();
        if config.hidden_size / config.attention_heads > MAX_HEAD_DIM {
            return Err(ComputeError::Unsupported(
                "attention heads wider than 256".into(),
            ));
        }
        // The loader's bounds keep these far from overflowing.
        Ok(Self {
            hidden: config.hidden_size,
            ffn: config.feed_forward_size,
            heads: config.attention_heads,
            memory: config.memory_tokens,
            positions: config.memory_tokens + max_history(config) + 1 + config.chunk_frames,
        })
    }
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
    pub fn new(
        runtime: &'a CudaRuntime,
        model: &'a MusicTransformer,
    ) -> Result<Self, ComputeError> {
        Self::with_matmul(runtime, model, Matmul::Kernel)
    }

    /// [`Self::new`] with the matrix products computed as `matmul` says.
    ///
    /// # Errors
    /// As [`Self::new`], and [`ComputeError::Unsupported`] if the card or the
    /// machine lacks that choice.
    pub fn with_matmul(
        runtime: &'a CudaRuntime,
        model: &'a MusicTransformer,
        matmul: Matmul,
    ) -> Result<Self, ComputeError> {
        let dtype = model.config().precision.dtype();
        // A half model stays in half unless the caller chose other arithmetic.
        let in_half = dtype != DType::F32
            && (matmul == Matmul::Kernel || matmul.half_format() == Some(dtype));
        let held = if in_half {
            let kernels = Kernels::with_matmul_storing(runtime, matmul, dtype)?;
            Held::Half(Box::new(Core::new(runtime, model, kernels, dtype)?))
        } else {
            let kernels = Kernels::with_matmul(runtime, matmul)?;
            Held::Full(Box::new(Core::new(runtime, model, kernels, DType::F32)?))
        };
        Ok(Self { held })
    }
}

impl<'a, R: Real> Core<'a, R> {
    fn new(
        runtime: &'a CudaRuntime,
        model: &'a MusicTransformer,
        kernels: Kernels<R>,
        dtype: DType,
    ) -> Result<Self, ComputeError> {
        let sizes = Sizes::of(model)?;
        let caches = (0..model.config().layers)
            .map(|_| BlockCache::new(runtime, sizes.positions * sizes.hidden))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            model,
            runtime,
            dtype,
            kernels,
            sizes,
            ranges: Ranges::new(model.config()),
            weights: runtime.upload(&R::store(dtype, model.weights()))?,
            caches,
            memory_cache: BlockCache::new(runtime, sizes.memory * sizes.hidden)?,
            past: 0,
            work: Work::new(runtime, sizes)?,
            row: runtime.zeros(sizes.hidden)?,
            scores: runtime.zeros(CODEBOOK_SIZE)?,
        })
    }

    /// The values of the first `len` rows' worth of the work buffer `x`.
    fn read_rows(&self, len: usize) -> Result<Vec<f32>, GenerateError> {
        let stored = self
            .runtime
            .read(&self.work.x.slice(0..len))
            .map_err(failed)?;
        Ok(R::load(self.dtype, stored))
    }

    /// Puts `input` into the work buffer `x` and returns its number of rows.
    fn load_rows(&mut self, input: &[f32]) -> Result<usize, ComputeError> {
        self.runtime.write(
            &R::store(self.dtype, input),
            &mut self.work.x.slice_mut(0..input.len()),
        )?;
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
        for (range, cache) in self.ranges.blocks.iter().zip(&mut self.caches) {
            let w = BlockWeights::of(&self.weights, range);
            let (kernels, sizes, work) = (&self.kernels, self.sizes, &mut self.work);
            attend(kernels, sizes, &w, cache, work, rows, self.past).map_err(failed)?;
            feed_forward(kernels, sizes, &w, work, rows).map_err(failed)?;
        }
        self.past += rows;
        self.read_rows(input.len())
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
        let w = BlockWeights::of(&self.weights, &self.ranges.memory_block);
        let (kernels, sizes, work) = (&self.kernels, self.sizes, &mut self.work);
        attend(kernels, sizes, &w, &mut self.memory_cache, work, rows, 0).map_err(failed)?;
        feed_forward(kernels, sizes, &w, work, rows).map_err(failed)?;
        self.read_rows(state.len())
    }
}

impl<R: Real> Engine for Core<'_, R> {
    fn model(&self) -> &MusicTransformer {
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
            .write(&R::store(self.dtype, row), &mut self.row.as_view_mut())
            .map_err(failed)?;
        let mut logits: [Vec<f32>; CODEBOOKS] = Default::default();
        for (head, out) in self.ranges.heads.iter().zip(&mut logits) {
            self.kernels
                .matmul(
                    &self.row.as_view(),
                    &self.weights.slice(head.clone()),
                    &mut self.scores.as_view_mut(),
                    [1, hidden, CODEBOOK_SIZE],
                    Stored::Layer,
                )
                .map_err(failed)?;
            let scores = self.runtime.read(&self.scores.as_view()).map_err(failed)?;
            *out = R::load(self.dtype, scores);
        }
        Ok(logits)
    }
}

/// Calls `$call` on the engine of either storage.
macro_rules! held {
    ($held:expr, $engine:ident => $call:expr) => {
        match $held {
            Held::Full($engine) => $call,
            Held::Half($engine) => $call,
        }
    };
}

impl Engine for CudaEngine<'_> {
    fn model(&self) -> &MusicTransformer {
        held!(&self.held, engine => engine.model)
    }

    fn start(
        &mut self,
        state: Option<&[f32]>,
        frames: &[Frame],
    ) -> Result<Vec<f32>, GenerateError> {
        held!(&mut self.held, engine => engine.start(state, frames))
    }

    fn step(&mut self, frame: Frame) -> Result<Vec<f32>, GenerateError> {
        held!(&mut self.held, engine => engine.step(frame))
    }

    fn logits(&mut self, row: &[f32]) -> Result<[Vec<f32>; CODEBOOKS], GenerateError> {
        held!(&mut self.held, engine => engine.logits(row))
    }
}
