//! Training on a CUDA device: the CPU trainer's loss and gradient, kernel for
//! kernel. Only the blocks' inputs are kept; each block's activations are
//! computed again in its backward pass. The embedding gradient and the memory
//! state are worked out on the host.

use std::borrow::Cow;

use cudarc::driver::CudaSlice;
use hmmly_compute::{ComputeError, DType};
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_audio::artifact::{ArtifactError, MusicTransformer};
use hmmly_ml_audio::config::{CODEBOOK_SIZE, CODEBOOKS, GeneratorConfig};
use hmmly_ml_audio::model::next_state;
use hmmly_ml_audio::train::{
    Chunk, LossScale, TrainEngine, TrainError, batch_weights, check_example, counted, update_factor,
};
use hmmly_ml_llm_ops::{AdamW, bias_corrections};

use crate::Matmul;
use crate::forward::{BlockCache, BlockWeights, Sizes, Work, attend, feed_forward};
use crate::kernels::{In, Kernels, Real, Step, Stored};
use crate::layout::{BlockRanges, Ranges};
use crate::precision::{Held, held, storage};
use crate::shape::partial_sums;

/// The buffers only the backward pass needs, sized like [`Work`]'s.
struct Back<R> {
    /// The gradient at a block's output, then at its input.
    dy: CudaSlice<R>,
    /// The rows after the attention of the block being worked on.
    x1: CudaSlice<R>,
    /// The gradient at those rows.
    dx1: CudaSlice<R>,
    d_attended: CudaSlice<R>,
    dq: CudaSlice<R>,
    dk: CudaSlice<R>,
    dv: CudaSlice<R>,
    d_n: CudaSlice<R>,
    /// A product about to be added.
    term: CudaSlice<R>,
    d_gated: CudaSlice<R>,
    d_gate: CudaSlice<R>,
    d_up: CudaSlice<R>,
}

impl<R: Real> Back<R> {
    fn new(runtime: &CudaRuntime, sizes: Sizes) -> Result<Self, ComputeError> {
        let rows = sizes.positions.max(sizes.memory);
        let wide = || runtime.zeros(rows * sizes.hidden);
        let deep = || runtime.zeros(rows * sizes.ffn);
        Ok(Self {
            dy: wide()?,
            x1: wide()?,
            dx1: wide()?,
            d_attended: wide()?,
            dq: wide()?,
            dk: wide()?,
            dv: wide()?,
            d_n: wide()?,
            term: wide()?,
            d_gated: deep()?,
            d_gate: deep()?,
            d_up: deep()?,
        })
    }
}

/// Everything on the device but the weights, gradient and moments.
struct Pass<R> {
    /// What the buffers hold.
    dtype: DType,
    kernels: Kernels<R>,
    sizes: Sizes,
    /// Keys and values of the block being worked on.
    cache: BlockCache<R>,
    work: Work<R>,
    back: Back<R>,
    /// The input of each block.
    inputs: Vec<CudaSlice<R>>,
}

impl<R: Real> Pass<R> {
    /// Runs `inputs`-like `rows` rows through a block, leaving its activations
    /// in the buffers and the output in `work.x`.
    fn block(
        &mut self,
        runtime: &CudaRuntime,
        w: &BlockWeights<'_, R>,
        rows: usize,
    ) -> Result<(), ComputeError> {
        let wide = rows * self.sizes.hidden;
        let (kernels, sizes) = (&self.kernels, self.sizes);
        attend(kernels, sizes, w, &mut self.cache, &mut self.work, rows, 0)?;
        runtime.copy(
            &self.work.x.slice(0..wide),
            &mut self.back.x1.slice_mut(0..wide),
        )?;
        feed_forward(kernels, sizes, w, &mut self.work, rows)
    }

    /// Takes the gradient at the output of the block just run from `back.dy`,
    /// leaves the gradient at its `input` there and writes the gradients of
    /// its matrices into `gradient`.
    fn backward(
        &mut self,
        weights: &BlockWeights<'_, R>,
        input: &In<'_, R>,
        gradient: &mut CudaSlice<R>,
        ranges: &BlockRanges,
        rows: usize,
    ) -> Result<(), ComputeError> {
        self.feed_forward_backward(weights, gradient, ranges, rows)?;
        self.attention_backward(weights, input, gradient, ranges, rows)
    }

    /// From `back.dy` to `back.dx1`, the gradient between the two halves.
    fn feed_forward_backward(
        &mut self,
        weights: &BlockWeights<'_, R>,
        gradient: &mut CudaSlice<R>,
        ranges: &BlockRanges,
        rows: usize,
    ) -> Result<(), ComputeError> {
        let Sizes { hidden, ffn, .. } = self.sizes;
        let (kernels, work, back) = (&self.kernels, &self.work, &mut self.back);
        let (wide, deep) = (rows * hidden, rows * ffn);
        matrix_gradient(
            kernels,
            &back.dy.slice(0..wide),
            &work.gated.slice(0..deep),
            gradient,
            &ranges.down,
            [hidden, ffn],
            rows,
        )?;
        kernels.matmul(
            &back.dy.slice(0..wide),
            &weights.down,
            &mut back.d_gated.slice_mut(0..deep),
            [rows, hidden, ffn],
            Stored::Plain,
        )?;
        kernels.swiglu_bwd(
            [
                &back.d_gated.slice(0..deep),
                &work.gate.slice(0..deep),
                &work.up.slice(0..deep),
            ],
            &mut back.d_gate.slice_mut(0..deep),
            &mut back.d_up.slice_mut(0..deep),
            deep,
        )?;
        let (d_gate, d_up) = (back.d_gate.slice(0..deep), back.d_up.slice(0..deep));
        let n2 = work.n2.slice(0..wide);
        matrix_gradient(
            kernels,
            &d_gate,
            &n2,
            gradient,
            &ranges.gate,
            [ffn, hidden],
            rows,
        )?;
        matrix_gradient(
            kernels,
            &d_up,
            &n2,
            gradient,
            &ranges.up,
            [ffn, hidden],
            rows,
        )?;
        let back_shape = [rows, ffn, hidden];
        let mut d_n = back.d_n.slice_mut(0..wide);
        kernels.matmul(&d_gate, &weights.gate, &mut d_n, back_shape, Stored::Plain)?;
        let mut term = back.term.slice_mut(0..wide);
        kernels.matmul(&d_up, &weights.up, &mut term, back_shape, Stored::Plain)?;
        kernels.add(
            &mut back.d_n.slice_mut(0..wide),
            &back.term.slice(0..wide),
            wide,
        )?;
        kernels.rms_norm_bwd(
            [
                &back.d_n.slice(0..wide),
                &back.x1.slice(0..wide),
                &weights.norm2,
            ],
            &mut back.dx1.slice_mut(0..wide),
            &mut back.term.slice_mut(0..wide),
            rows,
            hidden,
        )?;
        kernels.sum_rows(
            &back.term.slice(0..wide),
            &mut gradient.slice_mut(ranges.norm2.clone()),
            rows,
            hidden,
        )?;
        kernels.add(
            &mut back.dx1.slice_mut(0..wide),
            &back.dy.slice(0..wide),
            wide,
        )?;
        Ok(())
    }

    /// From `back.dx1` to the gradient at the block's `input`, in `back.dy`.
    fn attention_backward(
        &mut self,
        weights: &BlockWeights<'_, R>,
        input: &In<'_, R>,
        gradient: &mut CudaSlice<R>,
        ranges: &BlockRanges,
        rows: usize,
    ) -> Result<(), ComputeError> {
        let Sizes { hidden, heads, .. } = self.sizes;
        let (kernels, work, back) = (&self.kernels, &mut self.work, &mut self.back);
        let wide = rows * hidden;
        let shape = [rows, heads, hidden / heads];
        let dx1 = back.dx1.slice(0..wide);
        matrix_gradient(
            kernels,
            &dx1,
            &work.attended.slice(0..wide),
            gradient,
            &ranges.o,
            [hidden, hidden],
            rows,
        )?;
        let square = [rows, hidden, hidden];
        let mut d_attended = back.d_attended.slice_mut(0..wide);
        kernels.matmul(&dx1, &weights.o, &mut d_attended, square, Stored::Plain)?;
        let queries = work.queries.slice(0..wide);
        let keys = self.cache.keys.slice(0..wide);
        let values = self.cache.values.slice(0..wide);
        let out = work.attended.slice(0..wide);
        let d_out = back.d_attended.slice(0..wide);
        kernels.attention_backward(
            [&queries, &keys, &values, &out, &d_out],
            &mut work.stats,
            [
                &mut back.dq.slice_mut(0..wide),
                &mut back.dk.slice_mut(0..wide),
                &mut back.dv.slice_mut(0..wide),
            ],
            shape,
        )?;
        kernels.rope(&mut back.dq.slice_mut(0..wide), shape, 0, true)?;
        kernels.rope(&mut back.dk.slice_mut(0..wide), shape, 0, true)?;
        let n1 = work.n1.slice(0..wide);
        let parts = [
            (&back.dv, &ranges.v, &weights.v),
            (&back.dq, &ranges.q, &weights.q),
            (&back.dk, &ranges.k, &weights.k),
        ];
        for (index, (grad, range, layer)) in parts.into_iter().enumerate() {
            let grad = grad.slice(0..wide);
            matrix_gradient(kernels, &grad, &n1, gradient, range, [hidden, hidden], rows)?;
            if index == 0 {
                let mut d_n = back.d_n.slice_mut(0..wide);
                kernels.matmul(&grad, layer, &mut d_n, square, Stored::Plain)?;
            } else {
                let mut term = back.term.slice_mut(0..wide);
                kernels.matmul(&grad, layer, &mut term, square, Stored::Plain)?;
                kernels.add(
                    &mut back.d_n.slice_mut(0..wide),
                    &back.term.slice(0..wide),
                    wide,
                )?;
            }
        }
        kernels.rms_norm_bwd(
            [&back.d_n.slice(0..wide), input, &weights.norm1],
            &mut back.dy.slice_mut(0..wide),
            &mut back.term.slice_mut(0..wide),
            rows,
            hidden,
        )?;
        kernels.sum_rows(
            &back.term.slice(0..wide),
            &mut gradient.slice_mut(ranges.norm1.clone()),
            rows,
            hidden,
        )?;
        kernels.add(
            &mut back.dy.slice_mut(0..wide),
            &back.dx1.slice(0..wide),
            wide,
        )
    }
}

/// The gradient `[out, ins]` of a layer's matrix: from the gradient at its
/// output and its input.
fn matrix_gradient<R: Real>(
    kernels: &Kernels<R>,
    dy: &In<'_, R>,
    x: &In<'_, R>,
    gradient: &mut CudaSlice<R>,
    range: &std::ops::Range<usize>,
    [out, ins]: [usize; 2],
    rows: usize,
) -> Result<(), ComputeError> {
    let to = &mut gradient.slice_mut(range.clone());
    kernels.matmul(dy, x, to, [out, rows, ins], Stored::Gradient)
}

/// What the heads are computed with.
struct Heads<R> {
    logits: CudaSlice<R>,
    d_logits: CudaSlice<R>,
    targets: CudaSlice<f32>,
    weights: CudaSlice<f32>,
    losses: CudaSlice<f32>,
}

/// A model being trained on CUDA devices. A half-precision model is trained
/// in half, weights, rows, gradients and moments, when the choice of matrix
/// products reads its format (the second moment as its square root).
///
/// It runs on the cards the caller chose, each holding the whole model and
/// optimizer state. A step takes one chunk per card; their gradients are
/// summed on the host and every card applies the same update.
pub struct CudaTrainer<'a> {
    held: Held<Vec<Core<'a, f32>>, Vec<Core<'a, u16>>>,
    /// Not saved: a resumed run finds its scale again.
    scale: LossScale,
    /// Set if a card failed while updating, so that the replicas may differ.
    broken: bool,
}

/// The trainer itself, by what the card holds the numbers as.
struct Core<'a, R> {
    runtime: &'a CudaRuntime,
    /// The embeddings are current after every step, the rest after a snapshot.
    model: MusicTransformer,
    /// The step count is current, the moments after a snapshot.
    optimizer: AdamW,
    ranges: Ranges,
    weights: CudaSlice<R>,
    gradient: CudaSlice<R>,
    first: CudaSlice<R>,
    second: CudaSlice<R>,
    /// Partial sums of the squared gradient.
    sums: CudaSlice<f32>,
    heads: Heads<R>,
    pass: Pass<R>,
}

fn device(error: impl std::fmt::Display) -> TrainError {
    TrainError::Other(error.to_string())
}

/// Refuses a chunk the model or the buffers cannot take; the kernels index
/// rows of scores by the labels.
fn check(chunk: &Chunk<'_>, config: &GeneratorConfig, sizes: Sizes) -> Result<(), TrainError> {
    check_example(chunk.example, config)?;
    if chunk.history.checked_add(chunk.example.input.len()) != Some(chunk.frames.len())
        || chunk.frames.len() > sizes.positions - sizes.memory
    {
        return Err(TrainError::Data("chunk length"));
    }
    if chunk
        .state
        .as_ref()
        .is_some_and(|s| s.len() != sizes.memory * sizes.hidden)
    {
        return Err(TrainError::Data("state length"));
    }
    Ok(())
}

impl<'a> CudaTrainer<'a> {
    /// Puts `model` and `optimizer`, the saved state of a run to resume, on
    /// each of `cards`, with the buffers of the longest chunk.
    ///
    /// # Errors
    /// [`TrainError`] if no card is given, the state has another size, the
    /// attention heads are wider than 256, a device is older than Pascal, or
    /// it lacks the memory. Nothing falls back to the CPU.
    pub fn new(
        cards: &'a [CudaRuntime],
        model: MusicTransformer,
        optimizer: Option<AdamW>,
    ) -> Result<Self, TrainError> {
        Self::with_matmul(cards, model, optimizer, Matmul::Kernel)
    }

    /// [`Self::new`] with the matrix products computed as `matmul` says. What
    /// is saved is in the model's precision whatever the choice, so a run may
    /// resume with another.
    ///
    /// # Errors
    /// As [`Self::new`], and if a card or the machine lacks that choice.
    pub fn with_matmul(
        cards: &'a [CudaRuntime],
        model: MusicTransformer,
        optimizer: Option<AdamW>,
        matmul: Matmul,
    ) -> Result<Self, TrainError> {
        if cards.is_empty() {
            return Err(TrainError::Other("no card was chosen".to_owned()));
        }
        let dtype = storage(model.config().precision.dtype(), matmul);
        let held = if dtype == DType::F32 {
            let cores = replicas(cards, model, optimizer, dtype, |card| {
                Kernels::with_matmul(card, matmul)
            })?;
            Held::Full(Box::new(cores))
        } else {
            let cores = replicas(cards, model, optimizer, dtype, |card| {
                Kernels::with_matmul_storing(card, matmul, dtype)
            })?;
            Held::Half(Box::new(cores))
        };
        let fp16 = dtype == DType::F16 || matmul == Matmul::CublasF16;
        Ok(Self {
            held,
            broken: false,
            scale: LossScale::new(fp16),
        })
    }

    /// Whether every card holds bit for bit the same weights and moments.
    ///
    /// # Errors
    /// [`TrainError`] if they cannot be read.
    pub fn replicas_match(&mut self) -> Result<bool, TrainError> {
        held!(&mut self.held, cores => same_state(cores))
    }

    /// The trained model.
    ///
    /// # Errors
    /// [`TrainError`] if it cannot be read from the device.
    pub async fn into_model(mut self) -> Result<MusicTransformer, TrainError> {
        self.snapshot().await?;
        held!(self.held, cores => cores.into_iter().next().map(|core| core.model))
            .ok_or_else(|| TrainError::Other("no card was chosen".to_owned()))
    }
}

impl<'a, R: Real> Core<'a, R> {
    fn new(
        runtime: &'a CudaRuntime,
        model: MusicTransformer,
        optimizer: Option<AdamW>,
        kernels: Kernels<R>,
        dtype: DType,
    ) -> Result<Self, TrainError> {
        let count = model.weights().len();
        let optimizer = match optimizer {
            Some(state) if state.first.len() != count || state.second.len() != count => {
                return Err(ArtifactError::Manifest("optimizer size").into());
            }
            Some(state) => state,
            None => AdamW::new(count)?,
        };
        let sizes = Sizes::of(&model).map_err(device)?;
        let rows = sizes.positions.max(sizes.memory);
        let build = || -> Result<_, ComputeError> {
            let wide = sizes.positions * sizes.hidden;
            let audio = sizes.positions - sizes.memory;
            let pass = Pass {
                dtype,
                kernels,
                sizes,
                cache: BlockCache::new(runtime, rows * sizes.hidden)?,
                work: Work::new(runtime, sizes)?,
                back: Back::new(runtime, sizes)?,
                inputs: (0..model.config().layers)
                    .map(|_| runtime.zeros(wide))
                    .collect::<Result<_, _>>()?,
            };
            let heads = Heads {
                logits: runtime.zeros(audio * CODEBOOK_SIZE)?,
                d_logits: runtime.zeros(audio * CODEBOOK_SIZE)?,
                targets: runtime.zeros(audio)?,
                weights: runtime.zeros(audio)?,
                losses: runtime.zeros(audio)?,
            };
            Ok((
                pass,
                heads,
                runtime.upload(&R::store(dtype, model.weights()))?,
                runtime.zeros(count)?,
                runtime.upload(&R::store(dtype, &optimizer.first))?,
                runtime.upload(&R::store(dtype, &roots(dtype, &optimizer.second)))?,
                runtime.zeros(partial_sums(count))?,
            ))
        };
        let (pass, heads, weights, gradient, first, second, sums) = build().map_err(device)?;
        Ok(Self {
            runtime,
            ranges: Ranges::new(model.config()),
            model,
            optimizer,
            weights,
            gradient,
            first,
            second,
            sums,
            heads,
            pass,
        })
    }

    /// Runs the chunk to the outputs of the last block, in `work.x`. Returns
    /// the number of rows and the rows of the embedded frames.
    fn forward(&mut self, chunk: &Chunk<'_>) -> Result<usize, ComputeError> {
        let Sizes { hidden, memory, .. } = self.pass.sizes;
        let tokens = memory * hidden;
        let mut frames = Vec::new();
        self.model.embed(&mut frames, &chunk.frames);
        let rows = memory + chunk.frames.len();
        if let Some(state) = chunk.state.as_deref() {
            self.runtime.write(
                &R::store(self.pass.dtype, state),
                &mut self.pass.work.x.slice_mut(0..tokens),
            )?;
            let w = BlockWeights::of(&self.weights, &self.ranges.memory_block);
            self.pass.block(self.runtime, &w, memory)?;
        } else {
            self.runtime.copy(
                &self.weights.slice(self.ranges.memory_bank.clone()),
                &mut self.pass.work.x.slice_mut(0..tokens),
            )?;
        }
        self.runtime.write(
            &R::store(self.pass.dtype, &frames),
            &mut self.pass.work.x.slice_mut(tokens..rows * hidden),
        )?;
        for (index, range) in self.ranges.blocks.iter().enumerate() {
            self.runtime.copy(
                &self.pass.work.x.slice(0..rows * hidden),
                &mut self.pass.inputs[index].slice_mut(0..rows * hidden),
            )?;
            let w = BlockWeights::of(&self.weights, range);
            self.pass.block(self.runtime, &w, rows)?;
        }
        Ok(rows)
    }

    /// The loss of the chunk's outputs. With `learn`, also leaves the gradient
    /// at all `rows` outputs in `back.dy` and writes the heads' gradients.
    fn loss(
        &mut self,
        chunk: &Chunk<'_>,
        rows: usize,
        weight: f32,
        scale: f32,
        learn: bool,
    ) -> Result<f32, ComputeError> {
        let Sizes { hidden, .. } = self.pass.sizes;
        let example = chunk.example;
        let audio = example.labels.len();
        let start = (rows - audio) * hidden;
        let end = rows * hidden;
        let counted = example.mask.iter().filter(|&&m| m).count();
        if learn {
            self.runtime.clear(&mut self.pass.back.dy)?;
        }
        if counted == 0 {
            return Ok(0.0);
        }
        // Each codebook's mean over the counted rows, and their mean.
        #[expect(clippy::cast_precision_loss, reason = "a chunk's few thousand frames")]
        let share = 1.0 / (counted * CODEBOOKS) as f32;
        // The gradients are of the chunk's share of the batch's loss, scaled;
        // `update_factor` takes the scale out again.
        let factor = weight * scale;
        let weights: Vec<f32> = example
            .mask
            .iter()
            .map(|&m| if m { share * factor } else { 0.0 })
            .collect();
        let heads = &mut self.heads;
        self.runtime
            .write(&weights, &mut heads.weights.slice_mut(0..audio))?;
        let kernels = &self.pass.kernels;
        let outputs = self.pass.work.x.slice(start..end);
        let scores = audio * CODEBOOK_SIZE;
        let mut loss = 0.0;
        for (book, range) in self.ranges.heads.iter().enumerate() {
            // A row that does not count may hold any label.
            let targets: Vec<f32> = example
                .labels
                .iter()
                .zip(&example.mask)
                .map(|(label, &m)| if m { f32::from(label[book]) } else { 0.0 })
                .collect();
            self.runtime
                .write(&targets, &mut heads.targets.slice_mut(0..audio))?;
            let head = self.weights.slice(range.clone());
            let forward = [audio, hidden, CODEBOOK_SIZE];
            let mut logits = heads.logits.slice_mut(0..scores);
            kernels.matmul(&outputs, &head, &mut logits, forward, Stored::Layer)?;
            kernels.cross_entropy(
                &heads.logits.slice(0..scores),
                [
                    &heads.targets.slice(0..audio),
                    &heads.weights.slice(0..audio),
                ],
                &mut heads.d_logits.slice_mut(0..scores),
                &mut heads.losses.slice_mut(0..audio),
                audio,
                CODEBOOK_SIZE,
            )?;
            loss += self
                .runtime
                .read(&heads.losses.slice(0..audio))?
                .iter()
                .sum::<f32>();
            if !learn {
                continue;
            }
            let d_logits = heads.d_logits.slice(0..scores);
            kernels.matmul(
                &d_logits,
                &outputs,
                &mut self.gradient.slice_mut(range.clone()),
                [CODEBOOK_SIZE, audio, hidden],
                Stored::Gradient,
            )?;
            let mut term = self.pass.back.term.slice_mut(0..audio * hidden);
            let back = [audio, CODEBOOK_SIZE, hidden];
            kernels.matmul(&d_logits, &head, &mut term, back, Stored::Plain)?;
            kernels.add(
                &mut self.pass.back.dy.slice_mut(start..end),
                &self.pass.back.term.slice(0..audio * hidden),
                audio * hidden,
            )?;
        }
        Ok(if factor > 0.0 { loss / factor } else { 0.0 })
    }

    /// The next state: from the memory outputs and the chunk's but the first,
    /// which is the start token's.
    fn state(&self, chunk: &Chunk<'_>, rows: usize) -> Result<Vec<f32>, TrainError> {
        let Sizes { hidden, memory, .. } = self.pass.sizes;
        let first = (rows - chunk.example.labels.len() + 1) * hidden;
        let read = |range| {
            self.runtime
                .read(&self.pass.work.x.slice(range))
                .map(|stored| R::load(self.pass.dtype, stored))
                .map_err(device)
        };
        let outputs = read(first..rows * hidden)?;
        Ok(next_state(read(0..memory * hidden)?, &outputs, hidden)?)
    }

    /// Fills the gradient buffer from the gradient at the last block's
    /// outputs, in `back.dy`.
    fn backward(&mut self, chunk: &Chunk<'_>, rows: usize) -> Result<(), ComputeError> {
        let Sizes { hidden, memory, .. } = self.pass.sizes;
        let (tokens, wide) = (memory * hidden, rows * hidden);
        for (index, range) in self.ranges.blocks.iter().enumerate().rev() {
            let w = BlockWeights::of(&self.weights, range);
            // Run the block again for its activations.
            self.runtime.copy(
                &self.pass.inputs[index].slice(0..wide),
                &mut self.pass.work.x.slice_mut(0..wide),
            )?;
            self.pass.block(self.runtime, &w, rows)?;
            // The input is lent apart from the rest of the pass.
            let input = std::mem::replace(&mut self.pass.inputs[index], self.runtime.zeros(1)?);
            let done =
                self.pass
                    .backward(&w, &input.slice(0..wide), &mut self.gradient, range, rows);
            self.pass.inputs[index] = input;
            done?;
        }

        // The frames' rows go to the embedding tables.
        let dtype = self.pass.dtype;
        let dx = R::load(
            dtype,
            self.runtime.read(&self.pass.back.dy.slice(tokens..wide))?,
        );
        let mut tables = vec![0.0; self.ranges.embeddings.len()];
        for (frame, row) in chunk.frames.iter().zip(dx.chunks_exact(hidden)) {
            for (book, &id) in frame.iter().enumerate() {
                let id = usize::from(id);
                if id < CODEBOOK_SIZE {
                    let to = &mut tables[(book * CODEBOOK_SIZE + id) * hidden..][..hidden];
                    for (to, &from) in to.iter_mut().zip(row) {
                        *to += from;
                    }
                }
            }
        }
        self.runtime.write(
            &R::store(dtype, &tables),
            &mut self.gradient.slice_mut(self.ranges.embeddings.clone()),
        )?;

        // The memory rows go to the bank, or through the update block.
        let Some(state) = chunk.state.as_deref() else {
            return self.runtime.copy(
                &self.pass.back.dy.slice(0..tokens),
                &mut self.gradient.slice_mut(self.ranges.memory_bank.clone()),
            );
        };
        let range = &self.ranges.memory_block;
        let w = BlockWeights::of(&self.weights, range);
        let stored = R::store(dtype, state);
        self.runtime
            .write(&stored, &mut self.pass.work.x.slice_mut(0..tokens))?;
        self.pass.block(self.runtime, &w, memory)?;
        let input = self.runtime.upload(&stored)?;
        self.pass
            .backward(&w, &input.as_view(), &mut self.gradient, range, memory)
    }

    /// Fills the gradient buffer with the chunk's and returns its loss and
    /// next state.
    fn gradient(
        &mut self,
        chunk: &Chunk<'_>,
        weight: f32,
        scale: f32,
    ) -> Result<(f32, Vec<f32>), TrainError> {
        self.runtime.clear(&mut self.gradient).map_err(device)?;
        let rows = self.forward(chunk).map_err(device)?;
        let loss = self
            .loss(chunk, rows, weight, scale, true)
            .map_err(device)?;
        let state = self.state(chunk, rows)?;
        self.backward(chunk, rows).map_err(device)?;
        Ok((loss, state))
    }

    /// The norm of the gradient buffer.
    fn norm(&mut self) -> Result<f32, TrainError> {
        self.pass
            .kernels
            .squares(&self.gradient.as_view(), &mut self.sums.as_view_mut())
            .map_err(device)?;
        let sums = self.runtime.read(&self.sums.as_view()).map_err(device)?;
        let squares: f64 = sums.iter().map(|&v| f64::from(v)).sum();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a norm in the gradient's type"
        )]
        let norm = squares.sqrt() as f32;
        Ok(norm)
    }

    /// Updates the weights with the gradient buffer times `factor`.
    fn update(&mut self, factor: f32, learning_rate: f32) -> Result<(), TrainError> {
        let kernels = &self.pass.kernels;
        let step = self.optimizer.step.saturating_add(1);
        let settings = Step {
            rate: learning_rate,
            clip: factor,
            correct: bias_corrections(step),
            number: step,
        };
        kernels
            .adamw(
                [
                    &mut self.weights.as_view_mut(),
                    &mut self.first.as_view_mut(),
                    &mut self.second.as_view_mut(),
                ],
                &self.gradient.as_view(),
                settings,
            )
            .map_err(device)?;
        self.optimizer.step = step;
        let embeddings = self.ranges.embeddings.clone();
        let current = self
            .runtime
            .read(&self.weights.slice(embeddings.clone()))
            .map_err(device)?;
        let current = R::load(self.pass.dtype, current);
        self.model.weights_mut()[embeddings].copy_from_slice(&current);
        Ok(())
    }
}

/// The same model on every card.
fn replicas<R: Real>(
    cards: &[CudaRuntime],
    model: MusicTransformer,
    optimizer: Option<AdamW>,
    dtype: DType,
    kernels: impl Fn(&CudaRuntime) -> Result<Kernels<R>, ComputeError>,
) -> Result<Vec<Core<'_, R>>, TrainError> {
    // `repeat_n` moves the originals to the last card.
    cards
        .iter()
        .zip(std::iter::repeat_n((model, optimizer), cards.len()))
        .map(|(card, (model, optimizer))| {
            let kernels = kernels(card).map_err(device)?;
            Core::new(card, model, optimizer, kernels, dtype)
        })
        .collect()
}

/// `work` on every card at once, each on its own thread; the results in the
/// cards' order. One card runs on the caller's.
fn on_each<C: Send, T: Send>(
    cores: &mut [C],
    work: impl Fn(usize, &mut C) -> Result<T, TrainError> + Sync,
) -> Result<Vec<T>, TrainError> {
    if let [core] = cores {
        return Ok(vec![work(0, core)?]);
    }
    let work = &work;
    std::thread::scope(|scope| {
        let threads: Vec<_> = cores
            .iter_mut()
            .enumerate()
            .map(|(index, core)| scope.spawn(move || work(index, core)))
            .collect();
        threads
            .into_iter()
            .map(|thread| {
                thread
                    .join()
                    .unwrap_or_else(|_| Err(TrainError::Other("a card's thread failed".to_owned())))
            })
            .collect()
    })
}

/// One step: chunk `i` on card `i`, then the same update on every card.
fn step_on<R: Real>(
    cores: &mut [Core<'_, R>],
    chunks: &[Chunk<'_>],
    weights: &[f32],
    scale: &mut LossScale,
    broken: &mut bool,
    learning_rate: f32,
) -> Result<Vec<(f32, Vec<f32>)>, TrainError> {
    if chunks.len() > cores.len() {
        return Err(TrainError::Data("more chunks than cards"));
    }
    for (core, chunk) in cores.iter().zip(chunks) {
        check(chunk, core.model.config(), core.pass.sizes)?;
    }
    scale.step(|scale| {
        let outcomes = on_each(&mut cores[..chunks.len()], |index, core| {
            core.gradient(&chunks[index], weights[index], scale)
        })?;
        if cores.len() > 1 {
            share_gradients(cores, chunks.len())?;
        }
        let norm = cores
            .first_mut()
            .ok_or_else(|| TrainError::Other("no card was chosen".to_owned()))?
            .norm()?;
        let losses = outcomes.iter().map(|&(loss, _)| loss);
        let Some(factor) = update_factor(losses, norm, scale)? else {
            return Ok(None);
        };
        let updated = on_each(cores, |_, core| core.update(factor, learning_rate));
        *broken = updated.is_err();
        updated?;
        Ok(Some(outcomes))
    })
}

/// Sums the gradients of the first `used` cards on the host and gives every
/// card the sum.
fn share_gradients<R: Real>(cores: &mut [Core<'_, R>], used: usize) -> Result<(), TrainError> {
    let mut sum: Vec<f32> = Vec::new();
    for core in &cores[..used] {
        let gradient = core.read(&core.gradient)?;
        if sum.is_empty() {
            sum = gradient;
        } else {
            for (sum, value) in sum.iter_mut().zip(gradient) {
                *sum += value;
            }
        }
    }
    for core in cores {
        let stored = R::store(core.pass.dtype, &sum);
        core.runtime
            .write(&stored, &mut core.gradient.as_view_mut())
            .map_err(device)?;
    }
    Ok(())
}

fn same_state<R: Real>(cores: &[Core<'_, R>]) -> Result<bool, TrainError> {
    let state = |core: &Core<'_, R>| -> Result<[Vec<u32>; 3], TrainError> {
        let bits = |buffer| -> Result<Vec<u32>, TrainError> {
            Ok(core.read(buffer)?.into_iter().map(f32::to_bits).collect())
        };
        Ok([
            bits(&core.weights)?,
            bits(&core.first)?,
            bits(&core.second)?,
        ])
    };
    let Some((first, rest)) = cores.split_first() else {
        return Ok(true);
    };
    let reference = state(first)?;
    for core in rest {
        if state(core)? != reference {
            return Ok(false);
        }
    }
    Ok(true)
}

impl<R: Real> Core<'_, R> {
    async fn evaluate(&mut self, chunk: &Chunk<'_>) -> Result<(f32, Vec<f32>), TrainError> {
        check(chunk, self.model.config(), self.pass.sizes)?;
        let rows = self.forward(chunk).map_err(device)?;
        let weight = if counted(chunk) > 0 { 1.0 } else { 0.0 };
        let loss = self.loss(chunk, rows, weight, 1.0, false).map_err(device)?;
        if !loss.is_finite() {
            return Err(TrainError::Diverged);
        }
        Ok((loss, self.state(chunk, rows)?))
    }

    /// A stored buffer as f32.
    fn read(&self, buffer: &CudaSlice<R>) -> Result<Vec<f32>, TrainError> {
        self.runtime
            .read(&buffer.as_view())
            .map(|stored| R::load(self.pass.dtype, stored))
            .map_err(device)
    }

    async fn snapshot(&mut self) -> Result<(&MusicTransformer, &AdamW), TrainError> {
        let dtype = self.pass.dtype;
        let weights = self.read(&self.weights)?;
        self.model.weights_mut().copy_from_slice(&weights);
        self.optimizer.first = self.read(&self.first)?;
        self.optimizer.second = self.read(&self.second)?;
        if dtype != DType::F32 {
            for value in &mut self.optimizer.second {
                *value *= *value;
            }
        }
        Ok((&self.model, &self.optimizer))
    }

    fn steps(&self) -> u64 {
        self.optimizer.step
    }

    fn config(&self) -> GeneratorConfig {
        self.model.config().clone()
    }
}

impl TrainEngine for CudaTrainer<'_> {
    fn batch(&self) -> usize {
        held!(&self.held, cores => cores.len())
    }

    async fn step_batch(
        &mut self,
        chunks: &[Chunk<'_>],
        learning_rate: f32,
    ) -> Result<Vec<(f32, Vec<f32>)>, TrainError> {
        self.whole()?;
        let weights = batch_weights(chunks)?;
        let (scale, broken) = (&mut self.scale, &mut self.broken);
        held!(&mut self.held, cores => {
            step_on(cores, chunks, &weights, scale, broken, learning_rate)
        })
    }

    async fn evaluate(&mut self, chunk: &Chunk<'_>) -> Result<(f32, Vec<f32>), TrainError> {
        self.whole()?;
        held!(&mut self.held, cores => first(cores)?.evaluate(chunk).await)
    }

    async fn snapshot(&mut self) -> Result<(&MusicTransformer, &AdamW), TrainError> {
        self.whole()?;
        held!(&mut self.held, cores => first(cores)?.snapshot().await)
    }

    fn steps(&self) -> u64 {
        held!(&self.held, cores => cores.first().map_or(0, Core::steps))
    }

    fn config(&self) -> GeneratorConfig {
        held!(&self.held, cores => cores[0].config())
    }
}

impl CudaTrainer<'_> {
    fn whole(&self) -> Result<(), TrainError> {
        if self.broken {
            return Err(TrainError::Other(
                "a card failed during an update; start again from a checkpoint".to_owned(),
            ));
        }
        Ok(())
    }
}

/// The card whose copy stands for all.
fn first<'b, 'a, R>(cores: &'b mut [Core<'a, R>]) -> Result<&'b mut Core<'a, R>, TrainError> {
    cores
        .first_mut()
        .ok_or_else(|| TrainError::Other("no card was chosen".to_owned()))
}

/// The second moment as half storage holds it: its square root.
fn roots(dtype: DType, second: &[f32]) -> Cow<'_, [f32]> {
    if dtype == DType::F32 {
        Cow::Borrowed(second)
    } else {
        Cow::Owned(second.iter().map(|v| v.sqrt()).collect())
    }
}
