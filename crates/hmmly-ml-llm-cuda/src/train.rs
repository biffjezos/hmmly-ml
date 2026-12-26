//! Training on the card, a step as [`hmmly_ml_llm::train::Trainer`]'s: the
//! gradients of a batch's windows are summed, clipped as one vector and taken
//! by one `AdamW` step. The weights, gradients and moments stay on the card.

use std::ops::Range;

use cudarc::driver::{CudaSlice, CudaStream};
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_cuda::{Matmul, Step, Stored, shape::partial_sums};
use hmmly_ml_llm::config::{LayerLayout, ModelConfig};
use hmmly_ml_llm::model::place::{self, ATTN_GAIN, GATE, MLP_GAIN, UP, WK, WO, WQ, WV};
use hmmly_ml_llm::model::{ModelError, ModelWeights, RMS_EPS, check_vocabulary};
use hmmly_ml_llm::train::{StepReport, TrainConfig, check_batch, depth_rng};
use hmmly_ml_ops::{AdamW, Rng, bias_corrections_for, clip_factor};

use crate::CudaError;
use crate::kernels::Kernels;
use crate::shape::{Attention, MAX_HEAD_DIM};

type Buffer = CudaSlice<f32>;

/// How a trainer computes. The default is the own kernel in the card's
/// default tile.
#[derive(Debug, Clone, Copy, Default)]
pub struct Options<'a> {
    /// Who computes the matrix products.
    pub matmul: Matmul,
    /// The tile of the own matrix product, one of
    /// [`variants_for`](crate::variants_for) the card's class; what
    /// [`crate::bench`] measured fastest.
    pub variant: Option<&'a str>,
}

fn failed(error: impl std::fmt::Display) -> ComputeError {
    ComputeError::Launch(error.to_string())
}

fn zeros(stream: &CudaStreamRef, len: usize) -> Result<Buffer, ComputeError> {
    stream.alloc_zeros(len).map_err(failed)
}

type CudaStreamRef = std::sync::Arc<CudaStream>;

fn upload(stream: &CudaStreamRef, values: &[f32]) -> Result<Buffer, ComputeError> {
    stream.clone_htod(values).map_err(failed)
}

fn download(stream: &CudaStreamRef, buffer: &Buffer) -> Result<Vec<f32>, ComputeError> {
    stream.clone_dtoh(buffer).map_err(failed)
}

fn copy(stream: &CudaStreamRef, from: &Buffer, to: &mut Buffer) -> Result<(), ComputeError> {
    stream.memcpy_dtod(from, to).map_err(failed)
}

/// What the buffers and launches are sized by.
#[derive(Clone, Copy)]
struct Sizes {
    rows: usize,
    hidden: usize,
    kv: usize,
    ffn: usize,
    vocab: usize,
    attention: Attention,
}

impl Sizes {
    fn of(config: &ModelConfig) -> Result<Self, CudaError> {
        config
            .validate()
            .map_err(hmmly_ml_llm::model::ModelError::from)?;
        if config.use_ple {
            return Err(CudaError::Unsupported("per-layer embeddings"));
        }
        let head_dim = config.head_dim();
        if head_dim > MAX_HEAD_DIM || !head_dim.is_multiple_of(2) {
            return Err(CudaError::Unsupported("this width of attention head"));
        }
        let rows = config.context_len;
        Ok(Self {
            rows,
            hidden: config.hidden_dim,
            kv: config.kv_dim(),
            ffn: config.ffn_dim(),
            vocab: config.vocab_size,
            attention: Attention {
                rows,
                heads: config.num_heads,
                kv_heads: config.num_kv_heads,
                head_dim,
                band: rows.min(config.effective_window()),
            },
        })
    }
}

/// What one layer computes on the way, kept for the backward pass.
struct Acts {
    input: Buffer,
    normed1: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    /// The attention's weights.
    table: Buffer,
    attended: Buffer,
    /// The rows after the attention joined them.
    after: Buffer,
    normed2: Buffer,
    gate: Buffer,
    up: Option<Buffer>,
    act: Buffer,
}

impl Acts {
    fn new(stream: &CudaStreamRef, sizes: Sizes, gated: bool) -> Result<Self, ComputeError> {
        let rows = sizes.rows;
        let wide = || zeros(stream, rows * sizes.hidden);
        let narrow = || zeros(stream, rows * sizes.kv);
        let deep = || zeros(stream, rows * sizes.ffn);
        Ok(Self {
            input: wide()?,
            normed1: wide()?,
            q: wide()?,
            k: narrow()?,
            v: narrow()?,
            table: zeros(stream, sizes.attention.heads * rows * sizes.attention.band)?,
            attended: wide()?,
            after: wide()?,
            normed2: wide()?,
            gate: deep()?,
            up: gated.then(deep).transpose()?,
            act: deep()?,
        })
    }
}

/// The model on the card and what its passes run with.
struct Net {
    kernels: Kernels,
    config: ModelConfig,
    sizes: Sizes,
    /// Every tensor the model has, in the file's order.
    weights: Vec<Buffer>,
}

impl Net {
    fn at(&self, group: usize, which: usize) -> &Buffer {
        &self.weights[place::at(&self.config, group, which)]
    }

    /// `y = x w^T`, `sizes` being `[rows, inner, cols]`.
    fn matmul(
        &self,
        x: &Buffer,
        w: &Buffer,
        y: &mut Buffer,
        sizes: [usize; 3],
        stored: Stored,
    ) -> Result<(), ComputeError> {
        let [rows, inner, cols] = sizes;
        let short = || ComputeError::Unsupported("a matrix product past its buffers".into());
        self.kernels.matmul(
            &x.try_slice(0..rows * inner).ok_or_else(short)?,
            &w.try_slice(0..inner * cols).ok_or_else(short)?,
            &mut y.try_slice_mut(0..rows * cols).ok_or_else(short)?,
            sizes,
            stored,
        )
    }

    fn norm(&self, x: &Buffer, gain: &Buffer, y: &mut Buffer) -> Result<(), ComputeError> {
        let Sizes { rows, hidden, .. } = self.sizes;
        self.kernels.rms_norm(
            &x.as_view(),
            &gain.as_view(),
            &mut y.as_view_mut(),
            rows,
            hidden,
            RMS_EPS,
        )
    }

    fn add(&self, x: &mut Buffer, y: &Buffer, len: usize) -> Result<(), ComputeError> {
        self.kernels.add(&mut x.as_view_mut(), &y.as_view(), len)
    }

    fn rotate(&self, x: &mut Buffer, heads: usize, inverse: bool) -> Result<(), ComputeError> {
        let shape = [self.sizes.rows, heads, self.sizes.attention.head_dim];
        self.kernels.rope(x, shape, self.config.rope_theta, inverse)
    }

    /// One layer with the weights of `group` over the rows in `hidden`, which
    /// take its result.
    fn layer(
        &self,
        group: usize,
        acts: &mut Acts,
        hidden_rows: &mut Buffer,
        tmp: &mut Buffer,
    ) -> Result<(), ComputeError> {
        let stream = &self.kernels.stream;
        let Sizes {
            rows,
            hidden,
            kv,
            ffn,
            attention,
            ..
        } = self.sizes;
        let wide = rows * hidden;
        let square = [rows, hidden, hidden];
        let narrow = [rows, hidden, kv];
        let up = [rows, hidden, ffn];

        copy(stream, hidden_rows, &mut acts.input)?;
        self.norm(&acts.input, self.at(group, ATTN_GAIN), &mut acts.normed1)?;
        self.matmul(
            &acts.normed1,
            self.at(group, WQ),
            &mut acts.q,
            square,
            Stored::Layer,
        )?;
        self.matmul(
            &acts.normed1,
            self.at(group, WK),
            &mut acts.k,
            narrow,
            Stored::Layer,
        )?;
        self.matmul(
            &acts.normed1,
            self.at(group, WV),
            &mut acts.v,
            narrow,
            Stored::Layer,
        )?;
        self.rotate(&mut acts.q, attention.heads, false)?;
        self.rotate(&mut acts.k, attention.kv_heads, false)?;
        self.kernels.attention(
            [&acts.q, &acts.k, &acts.v],
            &mut acts.attended,
            &mut acts.table,
            attention,
        )?;
        self.matmul(
            &acts.attended,
            self.at(group, WO),
            tmp,
            square,
            Stored::Layer,
        )?;
        copy(stream, &acts.input, &mut acts.after)?;
        self.add(&mut acts.after, tmp, wide)?;

        self.norm(&acts.after, self.at(group, MLP_GAIN), &mut acts.normed2)?;
        self.matmul(
            &acts.normed2,
            self.at(group, GATE),
            &mut acts.gate,
            up,
            Stored::Layer,
        )?;
        if let Some(values) = &mut acts.up {
            self.matmul(&acts.normed2, self.at(group, UP), values, up, Stored::Layer)?;
        }
        self.kernels.activation(
            self.config.activation,
            &acts.gate,
            acts.up.as_ref(),
            &mut acts.act,
            rows * ffn,
        )?;
        let down = &self.weights[place::down(&self.config, group)];
        self.matmul(&acts.act, down, tmp, [rows, ffn, hidden], Stored::Layer)?;
        copy(stream, &acts.after, hidden_rows)?;
        self.add(hidden_rows, tmp, wide)
    }
}

/// The buffers of a window's way in and its loss.
struct Window {
    ids: CudaSlice<u32>,
    hidden: Buffer,
    normed: Buffer,
    logits: Buffer,
    d_logits: Buffer,
    targets: Buffer,
    /// Each row's share of the window's mean loss.
    shares: Buffer,
    losses: Buffer,
    /// A product about to be added to the rows.
    tmp: Buffer,
}

impl Window {
    fn new(stream: &CudaStreamRef, sizes: Sizes) -> Result<Self, ComputeError> {
        let rows = sizes.rows;
        let wide = || zeros(stream, rows * sizes.hidden);
        #[expect(clippy::cast_precision_loss, reason = "the rows of a window")]
        let shares = vec![1.0 / rows as f32; rows];
        Ok(Self {
            ids: stream.alloc_zeros(rows).map_err(failed)?,
            hidden: wide()?,
            normed: wide()?,
            logits: zeros(stream, rows * sizes.vocab)?,
            d_logits: zeros(stream, rows * sizes.vocab)?,
            targets: zeros(stream, rows)?,
            shares: upload(stream, &shares)?,
            losses: zeros(stream, rows)?,
            tmp: wide()?,
        })
    }
}

/// The buffers only the backward pass needs.
struct Back {
    /// The gradient at a layer's output, then at its input.
    dy: Buffer,
    /// The gradient between a layer's two halves.
    between: Buffer,
    d_normed: Buffer,
    d_attended: Buffer,
    dq: Buffer,
    dk: Buffer,
    dv: Buffer,
    /// A product about to be added, or a kernel's per-row part.
    term: Buffer,
    d_act: Buffer,
    d_gate: Buffer,
    d_up: Option<Buffer>,
    /// The attention's value per head and row.
    per_row: Buffer,
    /// One tensor's gradient from one window, about to be added to the sum.
    one: Buffer,
}

impl Back {
    fn new(
        stream: &CudaStreamRef,
        sizes: Sizes,
        gated: bool,
        largest: usize,
    ) -> Result<Self, ComputeError> {
        let rows = sizes.rows;
        let wide = || zeros(stream, rows * sizes.hidden);
        let narrow = || zeros(stream, rows * sizes.kv);
        let deep = || zeros(stream, rows * sizes.ffn);
        Ok(Self {
            dy: wide()?,
            between: wide()?,
            d_normed: wide()?,
            d_attended: wide()?,
            dq: wide()?,
            dk: narrow()?,
            dv: narrow()?,
            term: wide()?,
            d_act: deep()?,
            d_gate: deep()?,
            d_up: gated.then(deep).transpose()?,
            per_row: zeros(stream, sizes.attention.heads * rows)?,
            one: zeros(stream, largest)?,
        })
    }
}

/// One window's backward pass, as `backward_into`: the tied head's gradient,
/// each layer in reverse, then the other half of the embedding's.
struct Pass<'a> {
    net: &'a Net,
    back: &'a mut Back,
    /// The sums of the gradients, one per tensor of the model.
    grads: &'a mut [Buffer],
}

impl Pass<'_> {
    /// Adds to the gradient at `index`, `[out, ins]`, what `dy[rows, out]` at
    /// the output and `x[rows, ins]` at the input give.
    fn matrix(
        net: &Net,
        one: &mut Buffer,
        sum: &mut Buffer,
        [dy, x]: [&Buffer; 2],
        [out, ins]: [usize; 2],
    ) -> Result<(), ComputeError> {
        net.matmul(dy, x, one, [out, net.sizes.rows, ins], Stored::Gradient)?;
        net.add(sum, one, out * ins)
    }

    /// From `dy` at a norm's output: the gradient at its input `x` in `dx`,
    /// and its gain's added to the sum.
    fn norm(
        net: &Net,
        [dy, x, gain]: [&Buffer; 3],
        dx: &mut Buffer,
        [term, one, sum]: [&mut Buffer; 3],
    ) -> Result<(), ComputeError> {
        let Sizes { rows, hidden, .. } = net.sizes;
        net.kernels.rms_norm_bwd(
            [&dy.as_view(), &x.as_view(), &gain.as_view()],
            &mut dx.as_view_mut(),
            &mut term.as_view_mut(),
            rows,
            hidden,
            RMS_EPS,
        )?;
        net.kernels
            .sum_rows(&term.as_view(), &mut one.as_view_mut(), rows, hidden)?;
        net.add(sum, one, hidden)
    }

    /// From the gradient at the logits, leaves that at the last layer's output
    /// in `back.dy`.
    fn head(&mut self, window: &Window) -> Result<(), ComputeError> {
        let net = self.net;
        let Sizes {
            rows,
            hidden,
            vocab,
            ..
        } = net.sizes;
        let back = &mut *self.back;
        Self::matrix(
            net,
            &mut back.one,
            &mut self.grads[0],
            [&window.d_logits, &window.normed],
            [vocab, hidden],
        )?;
        let table = &net.weights[0];
        let sizes = [rows, vocab, hidden];
        net.matmul(
            &window.d_logits,
            table,
            &mut back.d_normed,
            sizes,
            Stored::Plain,
        )?;
        let last = net.weights.len() - 1;
        Self::norm(
            net,
            [&back.d_normed, &window.hidden, &net.weights[last]],
            &mut back.dy,
            [&mut back.term, &mut back.one, &mut self.grads[last]],
        )
    }

    /// The layer's second half, from `back.dy` to `back.between`.
    fn feed_forward(&mut self, group: usize, acts: &Acts) -> Result<(), ComputeError> {
        let net = self.net;
        let config = &net.config;
        let Sizes {
            rows, hidden, ffn, ..
        } = net.sizes;
        let wide = rows * hidden;
        let back = &mut *self.back;
        let down = place::down(config, group);

        Self::matrix(
            net,
            &mut back.one,
            &mut self.grads[down],
            [&back.dy, &acts.act],
            [hidden, ffn],
        )?;
        let sizes = [rows, hidden, ffn];
        net.matmul(
            &back.dy,
            &net.weights[down],
            &mut back.d_act,
            sizes,
            Stored::Plain,
        )?;
        net.kernels.activation_backward(
            config.activation,
            [&back.d_act, &acts.gate],
            acts.up.as_ref(),
            &mut back.d_gate,
            back.d_up.as_mut(),
            rows * ffn,
        )?;
        let gate = place::at(config, group, GATE);
        Self::matrix(
            net,
            &mut back.one,
            &mut self.grads[gate],
            [&back.d_gate, &acts.normed2],
            [ffn, hidden],
        )?;
        let sizes = [rows, ffn, hidden];
        net.matmul(
            &back.d_gate,
            &net.weights[gate],
            &mut back.d_normed,
            sizes,
            Stored::Plain,
        )?;
        if let Some(d_up) = &back.d_up {
            let up = place::at(config, group, UP);
            Self::matrix(
                net,
                &mut back.one,
                &mut self.grads[up],
                [d_up, &acts.normed2],
                [ffn, hidden],
            )?;
            net.matmul(d_up, &net.weights[up], &mut back.term, sizes, Stored::Plain)?;
            net.add(&mut back.d_normed, &back.term, wide)?;
        }
        let gain = place::at(config, group, MLP_GAIN);
        Self::norm(
            net,
            [&back.d_normed, &acts.after, &net.weights[gain]],
            &mut back.between,
            [&mut back.term, &mut back.one, &mut self.grads[gain]],
        )?;
        net.add(&mut back.between, &back.dy, wide)
    }

    /// The layer's first half, from `back.between` to `back.dy`.
    fn attention(&mut self, group: usize, acts: &Acts) -> Result<(), ComputeError> {
        let net = self.net;
        let config = &net.config;
        let Sizes {
            rows,
            hidden,
            kv,
            attention,
            ..
        } = net.sizes;
        let wide = rows * hidden;
        let back = &mut *self.back;

        let out = place::at(config, group, WO);
        Self::matrix(
            net,
            &mut back.one,
            &mut self.grads[out],
            [&back.between, &acts.attended],
            [hidden, hidden],
        )?;
        let square = [rows, hidden, hidden];
        net.matmul(
            &back.between,
            &net.weights[out],
            &mut back.d_attended,
            square,
            Stored::Plain,
        )?;
        net.kernels.attention_backward(
            [&back.d_attended, &acts.q, &acts.k, &acts.v, &acts.table],
            [&mut back.dq, &mut back.dk, &mut back.dv],
            &mut back.per_row,
            attention,
        )?;
        net.rotate(&mut back.dq, attention.heads, true)?;
        net.rotate(&mut back.dk, attention.kv_heads, true)?;
        for (gradient, which, width) in [
            (&back.dq, WQ, hidden),
            (&back.dk, WK, kv),
            (&back.dv, WV, kv),
        ] {
            let index = place::at(config, group, which);
            Self::matrix(
                net,
                &mut back.one,
                &mut self.grads[index],
                [gradient, &acts.normed1],
                [width, hidden],
            )?;
        }
        let query = net.at(group, WQ);
        net.matmul(&back.dq, query, &mut back.d_normed, square, Stored::Plain)?;
        for (gradient, which) in [(&back.dk, WK), (&back.dv, WV)] {
            let sizes = [rows, kv, hidden];
            net.matmul(
                gradient,
                net.at(group, which),
                &mut back.term,
                sizes,
                Stored::Plain,
            )?;
            net.add(&mut back.d_normed, &back.term, wide)?;
        }
        let gain = place::at(config, group, ATTN_GAIN);
        Self::norm(
            net,
            [&back.d_normed, &acts.input, &net.weights[gain]],
            &mut back.dy,
            [&mut back.term, &mut back.one, &mut self.grads[gain]],
        )?;
        net.add(&mut back.dy, &back.between, wide)
    }
}

/// One tensor of the model in training.
struct Param {
    /// Its place in the file's order.
    range: Range<usize>,
    decays: bool,
    m: Buffer,
    v: Buffer,
}

/// A model in training on an NVIDIA card. A step reads back its loss and
/// gradient norm only.
pub struct CudaTrainer {
    net: Net,
    params: Vec<Param>,
    grads: Vec<Buffer>,
    /// Each layer's activations.
    acts: Vec<Acts>,
    window: Window,
    back: Back,
    /// Partial sums of one tensor's squared gradient.
    sums: Buffer,
    /// Steps of the optimizer.
    updates: u64,
    rng: Rng,
    step: u64,
    /// Set while the weights are updated, and left set if that failed.
    broken: bool,
}

impl CudaTrainer {
    /// Puts the model on the card of `runtime`, to go on as
    /// [`hmmly_ml_llm::train::Trainer::resume`] does.
    ///
    /// # Errors
    /// Weights or moments of another shape, a model the kernels do not
    /// compute, one the card cannot hold, or an option it does not have.
    /// Nothing falls back to the CPU.
    pub fn new(
        runtime: &CudaRuntime,
        config: ModelConfig,
        weights: &ModelWeights,
        optimizer: Option<&AdamW>,
        step: u64,
        seed: u64,
        options: Options<'_>,
    ) -> Result<Self, CudaError> {
        let sizes = Sizes::of(&config)?;
        weights.check(&config)?;
        let count = weights.param_count();
        if optimizer.is_some_and(|o| o.first.len() != count || o.second.len() != count) {
            return Err(ModelError::Shape.into());
        }
        let kernels = Kernels::new(runtime, options.matmul, options.variant)?;
        let stream = kernels.stream.clone();
        let gated = config.activation.is_gated();
        let mut params = Vec::new();
        let mut grads = Vec::new();
        let mut on_card = Vec::new();
        let mut at = 0;
        let decays = weights.tensors().zip(weights.decays());
        for (tensor, decays) in decays.filter(|(tensor, _)| !tensor.is_empty()) {
            let range = at..at + tensor.len();
            at = range.end;
            let moment = |values: Option<&Vec<f32>>| match values {
                Some(values) => upload(&stream, &values[range.clone()]),
                None => zeros(&stream, range.len()),
            };
            params.push(Param {
                m: moment(optimizer.map(|o| &o.first))?,
                v: moment(optimizer.map(|o| &o.second))?,
                range: range.clone(),
                decays,
            });
            grads.push(zeros(&stream, range.len())?);
            on_card.push(upload(&stream, tensor)?);
        }
        let largest = on_card.iter().map(CudaSlice::len).max().unwrap_or(1);
        let depth = config.layer_layout(None).depth();
        let acts = (0..depth)
            .map(|_| Acts::new(&stream, sizes, gated))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            window: Window::new(&stream, sizes)?,
            back: Back::new(&stream, sizes, gated, largest)?,
            sums: zeros(&stream, partial_sums(largest))?,
            params,
            grads,
            acts,
            updates: optimizer.map_or(0, |o| o.step),
            rng: depth_rng(seed),
            step,
            broken: false,
            net: Net {
                kernels,
                config,
                sizes,
                weights: on_card,
            },
        })
    }

    /// The model's shape.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.net.config
    }

    /// Steps the model has taken in its lifetime.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.step
    }

    /// The tile the own matrix product runs.
    #[must_use]
    pub fn variant(&self) -> &'static str {
        self.net.kernels.variant()
    }

    /// One step on a batch, as [`hmmly_ml_llm::train::Trainer::train_step`].
    ///
    /// # Errors
    /// As there, and what the card refuses. The weights are unchanged after an
    /// error, except one of the card during the update, after which the
    /// trainer refuses to go on.
    pub fn train_step(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
        train: &TrainConfig,
    ) -> Result<StepReport, CudaError> {
        if self.broken {
            return Err(CudaError::Broken);
        }
        self.check(inputs, targets)?;
        let lr = train.lr_at(self.step);
        let settings = train.optimizer_settings(lr)?;
        let depth = self.net.config.sample_core_loops(&mut self.rng);
        let layout = self.net.config.layer_layout(depth);
        let (loss, norm) = self.gradients(inputs, targets, &layout)?;
        if !loss.is_finite() || !norm.is_finite() {
            return Err(ModelError::Diverged.into());
        }
        #[expect(clippy::cast_precision_loss, reason = "windows in a batch")]
        let mean = 1.0 / (inputs.len() / self.net.sizes.rows) as f32;
        let factor = clip_factor(norm, train.grad_clip) * mean;
        self.broken = true;
        self.update(lr, factor, settings.beta2, settings.weight_decay)?;
        self.broken = false;
        self.step = self.step.saturating_add(1);
        Ok(StepReport {
            loss,
            lr,
            grad_norm: norm,
            tokens: inputs.len(),
        })
    }

    /// The mean loss on a batch at the model's full depth, without learning.
    ///
    /// # Errors
    /// As [`CudaTrainer::train_step`].
    pub fn loss(&mut self, inputs: &[u32], targets: &[u32]) -> Result<f32, CudaError> {
        if self.broken {
            return Err(CudaError::Broken);
        }
        self.check(inputs, targets)?;
        let layout = self.net.config.layer_layout(None);
        let rows = self.net.sizes.rows;
        let mut total = 0.0;
        for (input, target) in inputs.chunks(rows).zip(targets.chunks(rows)) {
            total += self.forward(input, target, &layout)?;
        }
        #[expect(clippy::cast_precision_loss, reason = "windows in a batch")]
        let windows = (inputs.len() / rows) as f32;
        Ok(total / windows)
    }

    /// A target outside the vocabulary is refused here: the loss kernel would
    /// read it as token 0.
    fn check(&self, inputs: &[u32], targets: &[u32]) -> Result<(), CudaError> {
        check_batch(inputs, targets, &self.net.config)?;
        check_vocabulary(inputs, &self.net.config)?;
        check_vocabulary(targets, &self.net.config)?;
        Ok(())
    }

    /// Runs a window to its logits, its loss and the loss's gradient there;
    /// returns the window's mean loss.
    fn forward(
        &mut self,
        input: &[u32],
        target: &[u32],
        layout: &LayerLayout,
    ) -> Result<f32, ComputeError> {
        let (net, window) = (&self.net, &mut self.window);
        let stream = &net.kernels.stream;
        let Sizes {
            rows,
            hidden,
            vocab,
            ..
        } = net.sizes;
        stream.memcpy_htod(input, &mut window.ids).map_err(failed)?;
        #[expect(clippy::cast_precision_loss, reason = "ids below a vocabulary's size")]
        let targets: Vec<f32> = target.iter().map(|&id| id as f32).collect();
        stream
            .memcpy_htod(&targets, &mut window.targets)
            .map_err(failed)?;
        net.kernels.gather(
            &net.weights[0],
            &window.ids,
            &mut window.hidden,
            [rows, vocab, hidden],
        )?;
        for (depth, acts) in self.acts.iter_mut().take(layout.depth()).enumerate() {
            net.layer(
                layout.group(depth),
                acts,
                &mut window.hidden,
                &mut window.tmp,
            )?;
        }
        let gain = &net.weights[net.weights.len() - 1];
        net.norm(&window.hidden, gain, &mut window.normed)?;
        net.matmul(
            &window.normed,
            &net.weights[0],
            &mut window.logits,
            [rows, hidden, vocab],
            Stored::Layer,
        )?;
        net.kernels.cross_entropy(
            &window.logits.as_view(),
            [&window.targets.as_view(), &window.shares.as_view()],
            &mut window.d_logits.as_view_mut(),
            &mut window.losses.as_view_mut(),
            rows,
            vocab,
        )?;
        Ok(download(stream, &window.losses)?.iter().sum())
    }

    /// Fills the gradients with the sum over the batch's windows. Returns the
    /// mean loss and the norm of the mean gradient.
    fn gradients(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
        layout: &LayerLayout,
    ) -> Result<(f32, f32), ComputeError> {
        let stream = self.net.kernels.stream.clone();
        let rows = self.net.sizes.rows;
        let windows = inputs.len() / rows;
        for gradient in &mut self.grads {
            stream.memset_zeros(gradient).map_err(failed)?;
        }
        let mut loss = 0.0;
        for (input, target) in inputs.chunks(rows).zip(targets.chunks(rows)) {
            loss += self.forward(input, target, layout)?;
            let mut pass = Pass {
                net: &self.net,
                back: &mut self.back,
                grads: &mut self.grads,
            };
            pass.head(&self.window)?;
            for depth in (0..layout.depth()).rev() {
                let group = layout.group(depth);
                pass.feed_forward(group, &self.acts[depth])?;
                pass.attention(group, &self.acts[depth])?;
            }
            let Sizes {
                rows,
                hidden,
                vocab,
                ..
            } = self.net.sizes;
            self.net.kernels.scatter_add(
                &self.window.ids,
                &self.back.dy,
                &mut self.grads[0],
                [rows, vocab, hidden],
            )?;
        }
        let mut squares = 0.0f64;
        for gradient in &self.grads {
            let count = partial_sums(gradient.len());
            let mut partial = self.sums.slice_mut(0..count);
            self.net
                .kernels
                .squares(&gradient.as_view(), &mut partial)?;
            let sums = stream
                .clone_dtoh(&self.sums.slice(0..count))
                .map_err(failed)?;
            squares += sums.iter().map(|&v| f64::from(v)).sum::<f64>();
        }
        #[expect(clippy::cast_precision_loss, reason = "windows in a batch")]
        let mean = 1.0 / windows as f32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a norm in the gradient's type"
        )]
        let norm = squares.sqrt() as f32;
        Ok((loss * mean, norm * mean))
    }

    /// Updates the weights with the gradients times `factor`.
    fn update(
        &mut self,
        lr: f32,
        factor: f32,
        beta2: f32,
        weight_decay: f32,
    ) -> Result<(), ComputeError> {
        let number = self.updates.saturating_add(1);
        let correct = bias_corrections_for(number, beta2);
        let tensors = self.params.iter_mut().zip(&mut self.net.weights);
        for ((param, weights), gradient) in tensors.zip(&self.grads) {
            let step = Step {
                rate: lr,
                clip: factor,
                correct,
                beta2,
                decay: if param.decays { weight_decay } else { 0.0 },
                number,
            };
            self.net.kernels.adamw(
                [
                    &mut weights.as_view_mut(),
                    &mut param.m.as_view_mut(),
                    &mut param.v.as_view_mut(),
                ],
                &gradient.as_view(),
                step,
            )?;
        }
        self.updates = number;
        Ok(())
    }

    /// The weights as of the last step.
    ///
    /// # Errors
    /// What the card refuses.
    pub fn weights(&self) -> Result<ModelWeights, CudaError> {
        let mut weights = ModelWeights::zeros(&self.net.config)?;
        let tensors = weights.tensors_mut().filter(|tensor| !tensor.is_empty());
        for (tensor, held) in tensors.zip(&self.net.weights) {
            *tensor = download(&self.net.kernels.stream, held)?;
        }
        Ok(weights)
    }

    /// The optimizer's state, in the order of [`ModelWeights::tensors`].
    ///
    /// # Errors
    /// What the card refuses.
    pub fn optimizer(&self) -> Result<AdamW, CudaError> {
        let count = ModelWeights::count(&self.net.config)?;
        let mut state =
            AdamW::new(count).map_err(|error| ComputeError::Allocation(error.to_string()))?;
        state.step = self.updates;
        for param in &self.params {
            let range = param.range.clone();
            let stream = &self.net.kernels.stream;
            state.first[range.clone()].copy_from_slice(&download(stream, &param.m)?);
            state.second[range].copy_from_slice(&download(stream, &param.v)?);
        }
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hmmly_ml_llm::train::Trainer;
    use hmmly_ml_ops::Activation;

    fn close(left: &ModelWeights, right: &ModelWeights) -> f32 {
        left.tensors()
            .zip(right.tensors())
            .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f32::max)
    }

    /// The whole step against the CPU trainer, for each activation, with a
    /// window that cuts the context and two windows to a batch.
    #[test]
    #[ignore = "requires an NVIDIA card, its driver and NVRTC"]
    fn steps_match_the_cpu_trainer() {
        let runtime = CudaRuntime::new(0).unwrap();
        for activation in [
            Activation::SwiGlu,
            Activation::GeGlu,
            Activation::SquaredRelu,
        ] {
            let config = ModelConfig {
                num_layers: 2,
                hidden_dim: 8,
                num_heads: 2,
                num_kv_heads: 1,
                context_len: 6,
                local_window: 4,
                activation,
                ..ModelConfig::default()
            };
            let mut cpu = Trainer::new(config, 7).unwrap();
            let train = TrainConfig::default();
            let mut card = CudaTrainer::new(
                &runtime,
                config,
                cpu.weights(),
                None,
                0,
                7,
                Options::default(),
            )
            .unwrap();
            let inputs = [1u32, 7, 3, 11, 7, 2, 5, 1, 9, 3, 4, 8];
            let targets = [7u32, 3, 11, 7, 2, 4, 1, 9, 3, 4, 8, 2];
            for _ in 0..2 {
                let want = cpu.train_step(&inputs, &targets, &train).unwrap();
                let got = card.train_step(&inputs, &targets, &train).unwrap();
                assert!((want.loss - got.loss).abs() < 1e-3, "{want:?} {got:?}");
                assert!((want.grad_norm - got.grad_norm).abs() < 2e-3);
            }
            assert!(close(cpu.weights(), &card.weights().unwrap()) < 2e-3);
        }
    }
}
