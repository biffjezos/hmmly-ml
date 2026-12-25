//! Training the music Transformer on a wgpu device: the CPU trainer's loss
//! and gradient, kernel for kernel. Only the blocks' inputs are kept; each
//! block's activations are computed again in its backward pass. The embedding
//! gradient and the memory state are worked out on the host. The weights and
//! both moments are held in the model's precision, packed two to a word in a
//! half format and rounded as the CPU rounds them; activations, gradients and
//! the arithmetic are `f32`.

use std::future::Future;
use std::ops::Range;

use hmmly_compute::{ComputeError, DType};
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::artifact::MusicTransformer;
use hmmly_ml_audio::config::{CODEBOOK_SIZE, CODEBOOKS, GeneratorConfig};
use hmmly_ml_audio::layout::{BlockRanges, Ranges};
use hmmly_ml_audio::model::{EPS, deinterleave, interleave, next_state};
use hmmly_ml_audio::train::{
    Cards, Chunk, LossScale, Replicated, TrainEngine, TrainError, check_chunk, embedding_gradient,
    resumed, row_weights, step_cards, targets,
};
use hmmly_ml_ops::{
    ADAM_BETA1, ADAM_BETA2, ADAM_EPS, ADAM_WEIGHT_DECAY, AdamW, bias_corrections, stored_second,
    wgsl,
};

use crate::gpu::{
    self, ELEMENTS_PER_DISPATCH, Gpu, Stored, Values, join_all, padded, params, per_word, pieces,
    words,
};
use crate::memory::{STRETCH, training_bytes};
use crate::shape;
use crate::transformer::{Cache, Pass, Sizes, Weights};

struct Kernels {
    rms_norm_bwd: wgpu::ComputePipeline,
    sum_rows: wgpu::ComputePipeline,
    swiglu_bwd: wgpu::ComputePipeline,
    cross_entropy: wgpu::ComputePipeline,
    attention_dq: wgpu::ComputePipeline,
    attention_dkv: wgpu::ComputePipeline,
    adamw: wgpu::ComputePipeline,
    squares: wgpu::ComputePipeline,
    load: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(gpu: &Gpu, dtype: DType) -> Self {
        let build = |source| gpu::pipeline(&gpu.device, source, "main");
        Self {
            rms_norm_bwd: build(&wgsl::with_format(wgsl::RMS_NORM_BWD, dtype)),
            sum_rows: build(wgsl::SUM_ROWS),
            swiglu_bwd: build(wgsl::SWIGLU_BWD),
            cross_entropy: build(wgsl::CROSS_ENTROPY),
            attention_dq: build(wgsl::ATTENTION_DQ),
            attention_dkv: build(wgsl::ATTENTION_DKV),
            adamw: build(&wgsl::with_format(wgsl::ADAMW, dtype)),
            load: build(&wgsl::with_format(wgsl::LOAD, dtype)),
            squares: build(wgsl::SQUARES),
        }
    }
}

/// One matrix of the model on the device with its gradient and moments.
struct Param {
    /// Its place in the file's order.
    range: Range<usize>,
    /// Whether its rows are held reordered, as queries and keys are.
    paired: bool,
    w: Stored,
    g: Values,
    m: Stored,
    /// The second moment, its square root in a half format.
    v: Stored,
}

/// The buffers only the backward pass needs, for the longest pass.
struct Back {
    /// The gradient at a block's output, then at its input.
    dy: Values,
    /// The rows after the attention of the block being worked on.
    x1: Values,
    /// The gradient at those rows.
    dx1: Values,
    d_attended: Values,
    dq: Values,
    dk: Values,
    dv: Values,
    d_n: Values,
    /// A product about to be added, or a kernel's per-row part.
    term: Values,
    d_gated: Values,
    d_gate: Values,
    d_up: Values,
    /// What [`wgsl::ATTENTION_DQ`] leaves for the keys and values.
    stats: Values,
}

impl Back {
    fn new(gpu: &Gpu, sizes: Sizes) -> Result<Self, ComputeError> {
        let wide = || gpu.zeros(sizes.rows * sizes.hidden);
        let deep = || gpu.zeros(sizes.rows * sizes.ffn);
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
            stats: gpu.zeros(sizes.rows * sizes.heads * 3)?,
        })
    }
}

/// What the output heads are computed with, for the longest chunk.
struct Heads {
    /// The last block's rows of the frames to predict.
    outputs: Values,
    /// The gradient at them.
    d_outputs: Values,
    term: Values,
    logits: Values,
    d_logits: Values,
    targets: Values,
    weights: Values,
    losses: Values,
}

impl Heads {
    fn new(gpu: &Gpu, sizes: Sizes, frames: usize) -> Result<Self, ComputeError> {
        Ok(Self {
            outputs: gpu.zeros(frames * sizes.hidden)?,
            d_outputs: gpu.zeros(frames * sizes.hidden)?,
            term: gpu.zeros(frames * sizes.hidden)?,
            logits: gpu.zeros(frames * CODEBOOK_SIZE)?,
            d_logits: gpu.zeros(frames * CODEBOOK_SIZE)?,
            targets: gpu.zeros(frames)?,
            weights: gpu.zeros(frames)?,
            losses: gpu.zeros(frames)?,
        })
    }
}

/// Why the device did not do what was asked.
fn failed(error: impl std::fmt::Display) -> TrainError {
    TrainError::Other(error.to_string())
}

/// What `guarded` needs: a training error from a device error.
struct Failure(TrainError);

impl From<ComputeError> for Failure {
    fn from(error: ComputeError) -> Self {
        Self(failed(error))
    }
}

impl From<TrainError> for Failure {
    fn from(error: TrainError) -> Self {
        Self(error)
    }
}

/// A block's weights and their gradients.
struct BlockBuffers {
    w: Weights,
    g: Weights<Values>,
}

/// The model, its optimizer and the buffers of a step on the device.
struct Core {
    pass: Pass,
    kernels: Kernels,
    /// The embeddings are current after every step, the rest after a snapshot.
    model: MusicTransformer,
    /// The step count is current, the moments after a snapshot.
    optimizer: AdamW,
    /// Every matrix of the model.
    params: Vec<Param>,
    /// The weights and gradients of the blocks and the memory block.
    blocks: Vec<BlockBuffers>,
    memory_block: BlockBuffers,
    /// The index of the first head in `params`; the bank follows the blocks.
    heads_at: usize,
    bank_at: usize,
    /// Keys and values of the block being worked on.
    cache: Cache,
    /// The input of each block.
    inputs: Vec<Values>,
    back: Back,
    heads: Heads,
    /// Partial sums of the squared gradient.
    sums: Values,
    /// The row of the file of each row of a paired matrix, and of one whose
    /// rows are as the file's.
    paired_rows: Values,
    whole: Values,
    /// The state of the recording's previous chunk.
    state_rows: Values,
}

/// Uploads the moments of the matrix at `range`, whose weights and gradient
/// are on the device.
fn param(
    gpu: &Gpu,
    model: &MusicTransformer,
    optimizer: &AdamW,
    range: Range<usize>,
    (w, g): (Stored, Values),
    paired: bool,
) -> Result<Param, ComputeError> {
    let config = model.config();
    let dtype = config.precision.dtype();
    let head_dim = config.hidden_size / config.attention_heads;
    let upload = |part: &[f32]| {
        if paired {
            gpu.upload_stored(&interleave(part, head_dim, config.hidden_size), dtype)
        } else {
            gpu.upload_stored(part, dtype)
        }
    };
    let m = upload(&optimizer.first[range.clone()])?;
    let v = upload(&stored_second(dtype, &optimizer.second[range.clone()]))?;
    Ok(Param {
        range,
        paired,
        w,
        g,
        m,
        v,
    })
}

/// The ranges of a block's matrices, in the order of [`Weights::fields`].
pub(crate) fn fields(r: &BlockRanges) -> [&Range<usize>; 9] {
    [
        &r.q, &r.k, &r.v, &r.o, &r.gate, &r.up, &r.down, &r.norm1, &r.norm2,
    ]
}

impl Core {
    fn new(gpu: Gpu, model: MusicTransformer, optimizer: AdamW) -> Result<Self, ComputeError> {
        let pass = Pass::new(gpu, model.config())?;
        let (sizes, gpu) = (pass.sizes, &pass.gpu);
        let config = model.config();
        let dtype = config.precision.dtype();
        let ranges = Ranges::new(config);
        let layout = model.layout();
        let mut params = Vec::new();
        let mut add = |range: &Range<usize>, held, paired| {
            params.push(param(gpu, &model, &optimizer, range.clone(), held, paired)?);
            Ok::<_, ComputeError>(())
        };
        let held = |range: &Range<usize>, weights: &[f32]| {
            Ok::<_, ComputeError>((gpu.upload_stored(weights, dtype)?, gpu.zeros(range.len())?))
        };
        let range = &ranges.embeddings;
        add(range, held(range, layout.embeddings)?, false)?;
        let heads_at = 1;
        for (range, head) in ranges
            .heads
            .iter()
            .zip(layout.heads.chunks_exact(CODEBOOK_SIZE * sizes.hidden))
        {
            add(range, held(range, head)?, false)?;
        }
        let mut block = |weights, r: &BlockRanges| -> Result<BlockBuffers, ComputeError> {
            let w = Weights::new(gpu, weights, sizes, dtype)?;
            let g = Weights::zeros(gpu, sizes)?;
            for (index, ((range, w), g)) in fields(r)
                .into_iter()
                .zip(w.fields())
                .zip(g.fields())
                .enumerate()
            {
                add(range, (w.clone(), g.clone()), index < 2)?;
            }
            Ok(BlockBuffers { w, g })
        };
        let blocks = layout
            .blocks
            .iter()
            .zip(&ranges.blocks)
            .map(|(weights, r)| block(weights, r))
            .collect::<Result<Vec<_>, _>>()?;
        let memory_block = block(&layout.memory_block, &ranges.memory_block)?;
        let bank_at = params.len();
        let range = &ranges.memory_bank;
        let bank = held(range, layout.memory_bank)?;
        params.push(param(gpu, &model, &optimizer, range.clone(), bank, false)?);
        let head_dim = sizes.hidden / sizes.heads;
        #[expect(clippy::cast_precision_loss, reason = "a few thousand rows")]
        let rows: Vec<f32> = (0..sizes.hidden).map(|row| row as f32).collect();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "row numbers"
        )]
        let paired: Vec<usize> = interleave(&rows, head_dim, 1)
            .into_iter()
            .map(|row| row as usize)
            .collect();
        let partials = params.iter().map(|p| p.g.len.div_ceil(STRETCH)).sum();
        let frames = sizes.positions - config.memory_tokens;
        Ok(Self {
            kernels: Kernels::new(gpu, dtype),
            params,
            blocks,
            memory_block,
            heads_at,
            bank_at,
            cache: Cache::new(gpu, sizes.rows * sizes.hidden)?,
            inputs: (0..config.layers)
                .map(|_| gpu.zeros(sizes.rows * sizes.hidden))
                .collect::<Result<_, _>>()?,
            back: Back::new(gpu, sizes)?,
            heads: Heads::new(gpu, sizes, frames)?,
            sums: gpu.zeros(partials)?,
            paired_rows: gpu.upload_words(&paired)?,
            whole: gpu.upload_words(&[0])?,
            state_rows: gpu.zeros(config.memory_tokens * sizes.hidden)?,
            optimizer,
            model,
            pass,
        })
    }

    /// Runs the chunk to the outputs of the last block, in `work.x`. Returns
    /// the number of rows.
    fn forward(&self, chunk: &Chunk<'_>) -> Result<usize, ComputeError> {
        let Sizes { hidden, .. } = self.pass.sizes;
        let memory = self.model.config().memory_tokens;
        let tokens = memory * hidden;
        let (gpu, x) = (&self.pass.gpu, &self.pass.work.x);
        let mut frames = Vec::new();
        self.model.embed(&mut frames, &chunk.frames);
        let rows = memory + chunk.frames.len();
        if let Some(state) = chunk.state.as_deref() {
            gpu.write(x, state)?;
            self.pass
                .block(&self.memory_block.w, &self.cache, memory, 0)?;
        } else {
            self.load(&self.params[self.bank_at].w, x)?;
        }
        gpu.write_at(x, tokens, &frames)?;
        for (block, input) in self.blocks.iter().zip(&self.inputs) {
            gpu.copy(x, input, 0, rows * hidden)?;
            self.pass.block(&block.w, &self.cache, rows, 0)?;
        }
        Ok(rows)
    }

    /// Widens all of `from` to the start of `to`.
    fn load(&self, from: &Stored, to: &Values) -> Result<(), ComputeError> {
        for [first, count] in pieces(from.len, 1, ELEMENTS_PER_DISPATCH) {
            let needs: [(usize, &[usize]); 2] =
                [(from.len, &[first + count]), (to.len, &[from.len])];
            let groups = shape::grid(&needs, [count, 1])?;
            let p = padded(words(&[first, count])?);
            let storage = [(1, &from.words), (2, to)];
            self.pass
                .gpu
                .dispatch(&self.kernels.load, &p, &storage, groups);
        }
        Ok(())
    }

    /// The loss of the chunk's outputs. With `learn`, also leaves the gradient
    /// at all `rows` outputs in `back.dy` and writes the heads' gradients.
    async fn loss(
        &self,
        chunk: &Chunk<'_>,
        rows: usize,
        factor: f32,
        learn: bool,
    ) -> Result<f32, ComputeError> {
        let Sizes { hidden, .. } = self.pass.sizes;
        let (gpu, h) = (&self.pass.gpu, &self.heads);
        let example = chunk.example;
        let audio = example.labels.len();
        let start = (rows - audio) * hidden;
        gpu.write(&h.weights, &row_weights(example, factor))?;
        gpu.copy_range((&self.pass.work.x, start), (&h.outputs, 0), audio * hidden)?;
        if learn {
            gpu.clear(&h.d_outputs);
        }
        let mut loss = 0.0;
        for book in 0..CODEBOOKS {
            let head = &self.params[self.heads_at + book];
            gpu.write(&h.targets, &targets(example, book))?;
            let forward = [audio, hidden, CODEBOOK_SIZE];
            self.pass.matmul(&h.outputs, &head.w, &h.logits, forward)?;
            self.cross_entropy(audio)?;
            loss += gpu
                .download_first(&h.losses, audio)
                .await?
                .iter()
                .sum::<f32>();
            if !learn {
                continue;
            }
            let back = [CODEBOOK_SIZE, audio, hidden];
            self.gradient_of(&h.d_logits, &h.outputs, &head.g, back)?;
            let back = [audio, CODEBOOK_SIZE, hidden];
            self.input_gradient(&h.d_logits, &head.w, &h.term, back)?;
            self.pass.add(&h.d_outputs, &h.term, audio * hidden)?;
        }
        if learn {
            gpu.clear(&self.back.dy);
            gpu.copy(&h.d_outputs, &self.back.dy, start, audio * hidden)?;
        }
        Ok(if factor > 0.0 { loss / factor } else { 0.0 })
    }

    fn cross_entropy(&self, rows: usize) -> Result<(), ComputeError> {
        let h = &self.heads;
        for [first, count] in pieces(rows, 3 * CODEBOOK_SIZE, ELEMENTS_PER_DISPATCH) {
            let lens = [
                h.logits.len,
                h.targets.len,
                h.weights.len,
                h.d_logits.len,
                h.losses.len,
            ];
            let groups = shape::cross_entropy(lens, [first, count], CODEBOOK_SIZE)?;
            let p = padded(words(&[first, count, CODEBOOK_SIZE])?);
            let storage = [
                (1, &h.logits),
                (2, &h.targets),
                (3, &h.weights),
                (4, &h.d_logits),
                (5, &h.losses),
            ];
            self.pass
                .gpu
                .dispatch(&self.kernels.cross_entropy, &p, &storage, groups);
        }
        Ok(())
    }

    /// The gradient `[out, ins]` of a layer's matrix: from the gradient
    /// `dy[rows, out]` at its output and its input `x[rows, ins]`.
    fn gradient_of(
        &self,
        dy: &Values,
        x: &Values,
        gradient: &Values,
        [out, rows, ins]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let pass = &self.pass;
        pass.gpu.product(
            &pass.kernels.matmul,
            pass.budget,
            [dy, gradient],
            (x, x.len),
            [out, rows, ins],
            [true, true],
        )
    }

    /// The gradient `dx[rows, ins]` at a layer's input: `dy[rows, out]` times
    /// its matrix `w[out, ins]`.
    fn input_gradient(
        &self,
        dy: &Values,
        w: &Stored,
        dx: &Values,
        [rows, out, ins]: [usize; 3],
    ) -> Result<(), ComputeError> {
        let pass = &self.pass;
        pass.gpu.product(
            &pass.kernels.weighted,
            pass.budget,
            [dy, dx],
            (&w.words, w.len),
            [rows, out, ins],
            [false, true],
        )
    }

    fn rms_norm_bwd(
        &self,
        x: &Values,
        gain: &Stored,
        dx: &Values,
        rows: usize,
    ) -> Result<(), ComputeError> {
        let (dy, per_row) = (&self.back.d_n, &self.back.term);
        let dim = self.pass.sizes.hidden;
        for [first, count] in pieces(rows, dim, ELEMENTS_PER_DISPATCH) {
            let lens = [dy.len, x.len, gain.len, dx.len, per_row.len];
            let groups = shape::rms_norm_bwd(lens, [first, count], dim)?;
            let p = params(&[first, count, dim], EPS)?;
            let storage = [(1, dy), (2, x), (3, &gain.words), (4, dx), (5, per_row)];
            self.pass
                .gpu
                .dispatch(&self.kernels.rms_norm_bwd, &p, &storage, groups);
        }
        Ok(())
    }

    /// The gain's gradient: the sum over rows of what
    /// [`Self::rms_norm_bwd`] left in `back.term`.
    fn gain_gradient(&self, gradient: &Values, rows: usize) -> Result<(), ComputeError> {
        let (x, cols) = (&self.back.term, self.pass.sizes.hidden);
        let needs: [(usize, &[usize]); 2] = [(x.len, &[rows, cols]), (gradient.len, &[cols])];
        let groups = shape::grid(&needs, [cols, 1])?;
        let p = padded(words(&[rows, cols])?);
        let storage = [(1, x), (2, gradient)];
        self.pass
            .gpu
            .dispatch(&self.kernels.sum_rows, &p, &storage, groups);
        Ok(())
    }

    fn swiglu_bwd(&self, len: usize) -> Result<(), ComputeError> {
        let (b, s) = (&self.back, &self.pass.work);
        for [first, count] in pieces(len, 1, ELEMENTS_PER_DISPATCH) {
            let lens = [
                b.d_gated.len,
                s.gate.len,
                s.up.len,
                b.d_gate.len,
                b.d_up.len,
            ];
            let groups = shape::elementwise(&lens, [first, count])?;
            let p = padded(words(&[first, count])?);
            let storage = [
                (1, &b.d_gated),
                (2, &s.gate),
                (3, &s.up),
                (4, &b.d_gate),
                (5, &b.d_up),
            ];
            self.pass
                .gpu
                .dispatch(&self.kernels.swiglu_bwd, &p, &storage, groups);
        }
        Ok(())
    }

    /// The gradients at the queries, keys and values from `back.d_attended`,
    /// in `back.dq`, `back.dk` and `back.dv`.
    fn attention_bwd(&self, rows: usize) -> Result<(), ComputeError> {
        let Sizes { hidden, heads, .. } = self.pass.sizes;
        let head_dim = hidden / heads;
        let (back, work, cache) = (&self.back, &self.pass.work, &self.cache);
        let (q, out, d_out) = (&work.queries, &work.attended, &back.d_attended);
        let cost = hidden.saturating_mul(4 * rows);
        for [first, count] in pieces(rows, cost, self.pass.budget) {
            let lens = [
                q.len,
                cache.keys.len,
                cache.values.len,
                out.len,
                d_out.len,
                back.stats.len,
                back.dq.len,
            ];
            let groups = shape::attention_dq(lens, [first, count], [heads, head_dim])?;
            let p = padded(words(&[first, count, heads, head_dim])?);
            let storage = [
                (1, q),
                (2, &cache.keys),
                (3, &cache.values),
                (4, out),
                (5, d_out),
                (6, &back.stats),
                (7, &back.dq),
            ];
            self.pass
                .gpu
                .dispatch(&self.kernels.attention_dq, &p, &storage, groups);
        }
        for [first, count] in pieces(rows, cost, self.pass.budget) {
            let lens = [
                q.len,
                cache.keys.len,
                cache.values.len,
                d_out.len,
                back.stats.len,
                back.dk.len,
                back.dv.len,
            ];
            let groups = shape::attention_dkv(lens, [first, count], rows, [heads, head_dim])?;
            let p = padded(words(&[first, count, rows, heads, head_dim])?);
            let storage = [
                (1, q),
                (2, &cache.keys),
                (3, &cache.values),
                (4, d_out),
                (5, &back.stats),
                (6, &back.dk),
                (7, &back.dv),
            ];
            self.pass
                .gpu
                .dispatch(&self.kernels.attention_dkv, &p, &storage, groups);
        }
        Ok(())
    }

    /// Takes the gradient at the output of the block just run from `back.dy`,
    /// leaves the gradient at its `input` there and writes the gradients of
    /// its matrices to `g`.
    fn backward_block(
        &self,
        BlockBuffers { w, g }: &BlockBuffers,
        input: &Values,
        rows: usize,
    ) -> Result<(), ComputeError> {
        let Sizes { hidden, ffn, .. } = self.pass.sizes;
        let (gpu, b, s) = (&self.pass.gpu, &self.back, &self.pass.work);
        let (wide, deep) = (rows * hidden, rows * ffn);
        let square = [rows, hidden, hidden];
        let own = [hidden, rows, hidden];

        // The feed-forward, from `dy` to `dx1`.
        self.gradient_of(&b.dy, &s.gated, &g.down, [hidden, rows, ffn])?;
        self.input_gradient(&b.dy, &w.down, &b.d_gated, [rows, hidden, ffn])?;
        self.swiglu_bwd(deep)?;
        self.gradient_of(&b.d_gate, &s.normed2, &g.gate, [ffn, rows, hidden])?;
        self.gradient_of(&b.d_up, &s.normed2, &g.up, [ffn, rows, hidden])?;
        self.input_gradient(&b.d_gate, &w.gate, &b.d_n, [rows, ffn, hidden])?;
        self.input_gradient(&b.d_up, &w.up, &b.term, [rows, ffn, hidden])?;
        self.pass.add(&b.d_n, &b.term, wide)?;
        self.rms_norm_bwd(&b.x1, &w.norm2, &b.dx1, rows)?;
        self.gain_gradient(&g.norm2, rows)?;
        self.pass.add(&b.dx1, &b.dy, wide)?;

        // The attention, from `dx1` to `dy`.
        self.gradient_of(&b.dx1, &s.attended, &g.o, own)?;
        self.input_gradient(&b.dx1, &w.o, &b.d_attended, square)?;
        self.attention_bwd(rows)?;
        self.pass.rotate(&b.dq, rows, 0, true)?;
        self.pass.rotate(&b.dk, rows, 0, true)?;
        self.gradient_of(&b.dv, &s.normed, &g.v, own)?;
        self.gradient_of(&b.dq, &s.normed, &g.q, own)?;
        self.gradient_of(&b.dk, &s.normed, &g.k, own)?;
        self.input_gradient(&b.dv, &w.v, &b.d_n, square)?;
        for (from, matrix) in [(&b.dq, &w.q), (&b.dk, &w.k)] {
            self.input_gradient(from, matrix, &b.term, square)?;
            self.pass.add(&b.d_n, &b.term, wide)?;
        }
        self.rms_norm_bwd(input, &w.norm1, &b.dy, rows)?;
        self.gain_gradient(&g.norm1, rows)?;
        gpu.copy(&b.dx1, &b.term, 0, wide)?;
        self.pass.add(&b.dy, &b.term, wide)
    }

    /// Fills the gradients from the one at the last block's outputs, in
    /// `back.dy`.
    async fn backward(&self, chunk: &Chunk<'_>, rows: usize) -> Result<(), ComputeError> {
        let Sizes { hidden, .. } = self.pass.sizes;
        let memory = self.model.config().memory_tokens;
        let (tokens, wide) = (memory * hidden, rows * hidden);
        let (gpu, x) = (&self.pass.gpu, &self.pass.work.x);
        for (weights, input) in self.blocks.iter().zip(&self.inputs).rev() {
            // Run the block again for its activations.
            gpu.copy(input, x, 0, wide)?;
            self.pass.attend(&weights.w, &self.cache, rows, 0)?;
            gpu.copy(x, &self.back.x1, 0, wide)?;
            self.pass.feed_forward(&weights.w, rows)?;
            self.backward_block(weights, input, rows)?;
        }

        // The frames' rows go to the embedding tables.
        let dy = gpu.download_first(&self.back.dy, wide).await?;
        let tables = embedding_gradient(&chunk.frames, &dy[tokens..], hidden);
        gpu.write(&self.params[0].g, &tables)?;

        // The memory rows go to the bank, or through the update block.
        let Some(state) = chunk.state.as_deref() else {
            return gpu.copy(&self.back.dy, &self.params[self.bank_at].g, 0, tokens);
        };
        let input = &self.state_rows;
        gpu.write(input, state)?;
        gpu.copy(input, x, 0, tokens)?;
        self.pass
            .attend(&self.memory_block.w, &self.cache, memory, 0)?;
        gpu.copy(x, &self.back.x1, 0, tokens)?;
        self.pass.feed_forward(&self.memory_block.w, memory)?;
        self.backward_block(&self.memory_block, input, memory)
    }

    /// The next state: from the memory outputs and the chunk's but the first,
    /// which is the start token's.
    async fn state(&self, chunk: &Chunk<'_>, rows: usize) -> Result<Vec<f32>, Failure> {
        let Sizes { hidden, .. } = self.pass.sizes;
        let memory = self.model.config().memory_tokens;
        let first = (rows - chunk.example.labels.len() + 1) * hidden;
        let mut outputs = self
            .pass
            .gpu
            .download_first(&self.pass.work.x, rows * hidden)
            .await?;
        let frames = outputs.split_off(first);
        outputs.truncate(memory * hidden);
        next_state(outputs, &frames, hidden).map_err(|error| Failure(error.into()))
    }

    /// Fills the gradients with the chunk's and returns its loss and next
    /// state.
    async fn gradient(&self, chunk: &Chunk<'_>, weight: f32) -> Result<(f32, Vec<f32>), Failure> {
        for param in &self.params {
            self.pass.gpu.clear(&param.g);
        }
        let rows = self.forward(chunk)?;
        let loss = self.loss(chunk, rows, weight, true).await?;
        let state = self.state(chunk, rows).await?;
        self.backward(chunk, rows).await?;
        Ok((loss, state))
    }

    /// The norm of the gradients.
    async fn norm(&self) -> Result<f32, ComputeError> {
        let gpu = &self.pass.gpu;
        let mut offset = 0;
        for param in &self.params {
            let len = param.g.len;
            let blocks = len.div_ceil(STRETCH);
            let needs: [(usize, &[usize]); 2] =
                [(param.g.len, &[len]), (self.sums.len, &[offset + blocks])];
            let groups = shape::grid(&needs, [blocks, 1])?;
            let p = padded(words(&[blocks, STRETCH, len, offset])?);
            let storage = [(1, &param.g), (2, &self.sums)];
            gpu.dispatch(&self.kernels.squares, &p, &storage, groups);
            offset += blocks;
        }
        let sums = gpu.download(&self.sums).await?;
        let squares: f64 = sums.iter().map(|&v| f64::from(v)).sum();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a norm in the gradient's type"
        )]
        let norm = squares.sqrt() as f32;
        Ok(norm)
    }

    /// Updates the weights with the gradients times `factor`.
    async fn update(&mut self, factor: f32, learning_rate: f32) -> Result<(), ComputeError> {
        let step = self.optimizer.step.saturating_add(1);
        let [correct1, correct2] = bias_corrections(step);
        let floats = [
            learning_rate,
            factor,
            correct1,
            correct2,
            ADAM_BETA1,
            ADAM_BETA2,
            ADAM_EPS,
            ADAM_WEIGHT_DECAY,
        ];
        let gpu = &self.pass.gpu;
        // The rounding's seed holds the low half of the step.
        let low = usize::try_from(step & u64::from(u32::MAX)).unwrap_or_default();
        let hidden = self.pass.sizes.hidden;
        for param in &self.params {
            let Param { w, g, m, v, .. } = param;
            let (rows, width) = if param.paired {
                (&self.paired_rows, hidden)
            } else {
                (&self.whole, g.len)
            };
            for [first, count] in pieces(w.words.len, 1, ELEMENTS_PER_DISPATCH) {
                let groups = shape::adamw(
                    [w.words.len, m.words.len, v.words.len],
                    [g.len, rows.len],
                    [w.len, per_word(w.dtype), width],
                    [first, count],
                )?;
                let mut p = words(&[first, count, param.range.start, width])?;
                p.extend(floats.iter().flat_map(|f| f.to_le_bytes()));
                p.extend(words(&[low, g.len])?);
                let storage = [
                    (1, &w.words),
                    (2, g),
                    (3, &m.words),
                    (4, &v.words),
                    (5, rows),
                ];
                gpu.dispatch(&self.kernels.adamw, &padded(p), &storage, groups);
            }
        }
        self.optimizer.step = step;
        let embeddings = &self.params[0];
        let current = gpu.download_stored(&embeddings.w).await?;
        self.model.weights_mut()[embeddings.range.clone()].copy_from_slice(&current);
        Ok(())
    }

    async fn snapshot(&mut self) -> Result<(), ComputeError> {
        let config = self.model.config();
        let (width, head_dim) = (
            config.hidden_size,
            config.hidden_size / config.attention_heads,
        );
        let gpu = &self.pass.gpu;
        for param in &self.params {
            let read = async |from: &Stored| {
                let values = gpu.download_stored(from).await?;
                Ok::<_, ComputeError>(if param.paired {
                    deinterleave(&values, head_dim, width)
                } else {
                    values
                })
            };
            let range = param.range.clone();
            let (w, m, v) = (
                read(&param.w).await?,
                read(&param.m).await?,
                read(&param.v).await?,
            );
            self.model.weights_mut()[range.clone()].copy_from_slice(&w);
            self.optimizer.first[range.clone()].copy_from_slice(&m);
            let second = self.optimizer.second[range].iter_mut();
            for (second, v) in second.zip(v) {
                *second = if param.w.dtype == DType::F32 {
                    v
                } else {
                    v * v
                };
            }
        }
        Ok(())
    }
}

/// A model being trained on wgpu devices.
///
/// It runs on the cards the caller chose, each holding the whole model and
/// optimizer state. A step takes one chunk per card; their gradients are
/// summed on the host and every card applies the same update.
pub struct WgpuTrainer {
    cores: Vec<Core>,
    /// wgpu computes in fp32, so it stays 1.
    scale: LossScale,
    /// Set while the weights are updated, and left set if that failed.
    broken: bool,
}

impl Core {
    /// `work` with the device's errors caught.
    async fn guarded<T>(
        gpu: Gpu,
        work: impl Future<Output = Result<T, Failure>>,
    ) -> Result<T, TrainError> {
        gpu.guarded(Failure::from, work)
            .await
            .map_err(|failure: Failure| failure.0)
    }

    fn gpu(&self) -> Gpu {
        self.pass.gpu.clone()
    }

    /// The weights and moments of every matrix, as bits.
    async fn state_bits(&self) -> Result<Vec<u32>, ComputeError> {
        let mut bits = Vec::new();
        for Param { w, m, v, .. } in &self.params {
            for stored in [w, m, v] {
                let values = self.pass.gpu.download_stored(stored).await?;
                bits.extend(values.into_iter().map(f32::to_bits));
            }
        }
        Ok(bits)
    }
}

/// The cards of a trainer, as the shared step drives them.
struct Replicas<'c>(&'c mut [Core]);

impl Cards for Replicas<'_> {
    fn count(&self) -> usize {
        self.0.len()
    }

    fn model_config(&self) -> &GeneratorConfig {
        self.0[0].model.config()
    }

    async fn gradients(
        &mut self,
        chunks: &[Chunk<'_>],
        weights: &[f32],
        scale: f32,
    ) -> Result<Vec<(f32, Vec<f32>)>, TrainError> {
        let work = self
            .0
            .iter()
            .zip(chunks)
            .zip(weights)
            .map(|((core, chunk), &weight)| {
                Core::guarded(core.gpu(), core.gradient(chunk, weight * scale))
            });
        join_all(work).await.into_iter().collect()
    }

    async fn read_gradient(&mut self, card: usize) -> Result<Vec<f32>, TrainError> {
        let core = &self.0[card];
        Core::guarded(core.gpu(), async {
            let mut gradient = Vec::with_capacity(core.model.weights().len());
            for param in &core.params {
                gradient.extend(core.pass.gpu.download(&param.g).await?);
            }
            Ok(gradient)
        })
        .await
    }

    async fn write_gradient(&mut self, sum: &[f32]) -> Result<(), TrainError> {
        for core in &*self.0 {
            Core::guarded(core.gpu(), async {
                let mut rest = sum;
                for param in &core.params {
                    let (own, after) = rest
                        .split_at_checked(param.g.len)
                        .ok_or_else(|| failed("the gradients differ in size"))?;
                    core.pass.gpu.write(&param.g, own)?;
                    rest = after;
                }
                Ok(())
            })
            .await?;
        }
        Ok(())
    }

    async fn norm(&mut self) -> Result<f32, TrainError> {
        let core = &self.0[0];
        Core::guarded(core.gpu(), async { Ok(core.norm().await?) }).await
    }

    async fn update(&mut self, factor: f32, learning_rate: f32) -> Result<(), TrainError> {
        let work = self.0.iter_mut().map(|core| {
            Core::guarded(core.gpu(), async move {
                Ok(core.update(factor, learning_rate).await?)
            })
        });
        join_all(work).await.into_iter().collect()
    }
}

impl WgpuTrainer {
    /// Puts `model` and `optimizer`, the saved state of a run to resume, on
    /// each of `cards`, with the buffers of the longest chunk.
    ///
    /// # Errors
    /// [`TrainError`] if no card is given, the state has another size, the
    /// attention heads are wider than 256 or a device cannot hold what
    /// training needs; the message then says how much that is. Nothing falls
    /// back to the CPU.
    pub async fn new(
        cards: &[WgpuDevice],
        model: MusicTransformer,
        optimizer: Option<AdamW>,
    ) -> Result<Self, TrainError> {
        Self::on(cards.iter().map(Gpu::new).collect(), model, optimizer).await
    }

    pub(crate) async fn on(
        cards: Vec<Gpu>,
        model: MusicTransformer,
        optimizer: Option<AdamW>,
    ) -> Result<Self, TrainError> {
        if cards.is_empty() {
            return Err(failed("no card was chosen"));
        }
        let optimizer = resumed(optimizer, model.weights().len())?;
        let needed = training_bytes(model.config()).map_err(failed)?;
        let mut cores = Vec::with_capacity(cards.len());
        // `repeat_n` moves the originals to the last card.
        let copies = std::iter::repeat_n((model, optimizer), cards.len());
        for (gpu, (model, optimizer)) in cards.into_iter().zip(copies) {
            let core = Core::guarded(
                gpu.clone(),
                async move { Ok(Core::new(gpu, model, optimizer)?) },
            )
            .await
            .map_err(|error| {
                failed(format!(
                    "{error}; training this model holds {} MiB on each card",
                    needed >> 20
                ))
            })?;
            cores.push(core);
        }
        Ok(Self {
            cores,
            scale: LossScale::new(false),
            broken: false,
        })
    }

    fn whole(&self) -> Result<(), TrainError> {
        if self.broken {
            return Err(TrainError::Other(
                "a card failed during an update; start again from a checkpoint".to_owned(),
            ));
        }
        Ok(())
    }

    /// The trained model.
    ///
    /// # Errors
    /// [`TrainError`] if it cannot be read from the device.
    pub async fn into_model(mut self) -> Result<MusicTransformer, TrainError> {
        self.snapshot().await?;
        self.cores
            .into_iter()
            .next()
            .map(|core| core.model)
            .ok_or_else(|| failed("no card was chosen"))
    }
}

impl Replicated for WgpuTrainer {
    async fn replicas_match(&mut self) -> Result<bool, TrainError> {
        let mut first = None;
        for core in &self.cores {
            let bits = Core::guarded(core.gpu(), async { Ok(core.state_bits().await?) }).await?;
            match &first {
                Some(first) if *first != bits => return Ok(false),
                Some(_) => {}
                None => first = Some(bits),
            }
        }
        Ok(true)
    }
}

impl TrainEngine for WgpuTrainer {
    fn batch(&self) -> usize {
        self.cores.len()
    }

    async fn step_batch(
        &mut self,
        chunks: &[Chunk<'_>],
        learning_rate: f32,
    ) -> Result<Vec<(f32, Vec<f32>)>, TrainError> {
        self.whole()?;
        step_cards(
            &mut Replicas(&mut self.cores),
            chunks,
            &mut self.scale,
            &mut self.broken,
            learning_rate,
        )
        .await
    }

    async fn evaluate(&mut self, chunk: &Chunk<'_>) -> Result<(f32, Vec<f32>), TrainError> {
        self.whole()?;
        let core = &self.cores[0];
        check_chunk(chunk, core.model.config())?;
        let (loss, state) = Core::guarded(core.gpu(), async {
            let rows = core.forward(chunk)?;
            let loss = core.loss(chunk, rows, 1.0, false).await?;
            Ok((loss, core.state(chunk, rows).await?))
        })
        .await?;
        if !loss.is_finite() {
            return Err(TrainError::Diverged);
        }
        Ok((loss, state))
    }

    async fn snapshot(&mut self) -> Result<(&MusicTransformer, &AdamW), TrainError> {
        self.whole()?;
        let gpu = self.cores[0].gpu();
        let core = &mut self.cores[0];
        Core::guarded(gpu, async { Ok(core.snapshot().await?) }).await?;
        Ok((&self.cores[0].model, &self.cores[0].optimizer))
    }

    fn steps(&self) -> u64 {
        self.cores[0].optimizer.step
    }

    fn config(&self) -> GeneratorConfig {
        self.cores[0].model.config().clone()
    }
}

#[cfg(test)]
mod tests {
    use hmmly_ml_audio::check::{
        CASES, COARSE_TOLERANCE, HALVES, TOLERANCE, compare_replicas, compare_training, model,
    };
    use hmmly_ml_audio::config::Precision;
    use hmmly_ml_ops::Rng;
    use pollster::block_on;

    use super::*;
    use crate::test_device::{gpu, two_gpus};

    #[test]
    fn training_agrees_with_the_cpu() {
        for case in &CASES {
            let model = model(case, Precision::Float32).unwrap();
            let mut trainer = block_on(WgpuTrainer::on(vec![gpu()], model.clone(), None)).unwrap();
            let found = block_on(compare_training(&mut trainer, model, case)).unwrap();
            assert!(found <= TOLERANCE, "{}: {found}", case.name);
        }
    }

    /// A budget so small that every product and attention takes several
    /// dispatches.
    #[test]
    fn a_step_split_over_dispatches_agrees_with_the_cpu() {
        let case = &CASES[1];
        let model = model(case, Precision::Float32).unwrap();
        let mut trainer = block_on(WgpuTrainer::on(vec![gpu()], model.clone(), None)).unwrap();
        trainer.cores[0].pass.budget = 1 << 14;
        let found = block_on(compare_training(&mut trainer, model, case)).unwrap();
        assert!(found <= TOLERANCE, "{found}");
    }

    /// A rate that is no number must show in the weights, not round to the
    /// largest one of the format.
    #[test]
    fn a_weight_that_is_no_number_stays_one() {
        for (precision, ..) in HALVES {
            let model = model(&CASES[0], precision).unwrap();
            let mut trainer = block_on(WgpuTrainer::on(vec![gpu()], model, None)).unwrap();
            block_on(trainer.cores[0].update(1.0, f32::NAN)).unwrap();
            let (found, _) = block_on(trainer.snapshot()).unwrap();
            assert!(found.weights().iter().all(|w| !w.is_finite()));
        }
    }

    #[test]
    fn half_models_train_as_on_the_cpu() {
        for case in &CASES[..2] {
            for (precision, _, name) in HALVES {
                let model = model(case, precision).unwrap();
                let mut trainer =
                    block_on(WgpuTrainer::on(vec![gpu()], model.clone(), None)).unwrap();
                let found = block_on(compare_training(&mut trainer, model, case)).unwrap();
                assert!(found <= COARSE_TOLERANCE, "{}, {name}: {found}", case.name);
            }
        }
    }

    /// The update and its rounding alone, far along a run, so that the step's
    /// number matters to the seed: what the device stores is what
    /// `AdamW::round_to` stores, but for the odd last bit of an `f32` sum.
    #[test]
    fn an_update_rounds_as_the_cpu_rounds() {
        for (precision, ..) in HALVES {
            let case = &CASES[1];
            let dtype = precision.dtype();
            let model = model(case, precision).unwrap();
            let count = model.weights().len();
            let mut state = AdamW::new(count).unwrap();
            state.step = 70_000;
            let mut trainer = block_on(WgpuTrainer::on(
                vec![gpu()],
                model.clone(),
                Some(state.clone()),
            ))
            .unwrap();
            let mut rng = Rng::seed_from_u64(7);
            let mut gradient = vec![0.0; count];
            for param in &trainer.cores[0].params {
                let part = &mut gradient[param.range.clone()];
                part.fill_with(|| rng.next_f32() - 0.5);
                let head_dim = case.hidden / case.heads;
                let held = if param.paired {
                    interleave(part, head_dim, case.hidden)
                } else {
                    part.to_vec()
                };
                trainer.cores[0].pass.gpu.write(&param.g, &held).unwrap();
            }
            let mut weights = model.weights().to_vec();
            state.update(&mut weights, &gradient, 1e-3).unwrap();
            state.round_to(dtype, &mut weights);
            block_on(trainer.cores[0].update(1.0, 1e-3)).unwrap();
            let (found, optimizer) = block_on(trainer.snapshot()).unwrap();
            assert_eq!(optimizer.step, 70_001);
            for (name, ours, theirs) in [
                ("weights", found.weights(), &weights[..]),
                ("first", &optimizer.first[..], &state.first[..]),
                ("second", &optimizer.second[..], &state.second[..]),
            ] {
                let differing = ours
                    .iter()
                    .zip(theirs)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert!(differing * 1000 <= count, "{name}: {differing} of {count}");
            }
        }
    }

    #[test]
    fn two_cards_train_as_the_cpu_does_and_stay_alike() {
        let case = &CASES[0];
        let model = model(case, Precision::Float32).unwrap();
        let mut trainer = block_on(WgpuTrainer::on(two_gpus(), model.clone(), None)).unwrap();
        let found = block_on(compare_replicas(&mut trainer, model, case)).unwrap();
        assert!(found <= TOLERANCE, "{found}");
    }
}
