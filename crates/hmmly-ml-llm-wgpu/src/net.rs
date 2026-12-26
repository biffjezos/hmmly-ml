//! The model on the device and its forward pass.

use hmmly_ml_llm::config::ModelConfig;
use hmmly_ml_llm::gpu::check_decoding;
use hmmly_ml_llm::model::place::{self, ATTN_GAIN, GATE, MLP_GAIN, UP, WK, WO, WQ, WV};
use hmmly_ml_llm::model::{ModelWeights, RMS_EPS};
use hmmly_ml_ops::number::DType;
use hmmly_ml_ops::{Activation, wgsl};
use hmmly_ml_wgpu::{
    ELEMENTS_PER_DISPATCH, Gpu, Heads, Stored, Values, WORK_PER_DISPATCH, pieces, pipeline, shape,
    turns, words,
};

use crate::WgpuError;

/// Dispatches sent to the device together.
const DISPATCHES_PER_SUBMIT: usize = 32;

/// What a model's buffers and dispatches are sized by.
#[derive(Clone, Copy)]
pub(crate) struct Sizes {
    pub(crate) hidden: usize,
    pub(crate) kv: usize,
    pub(crate) ffn: usize,
    pub(crate) vocab: usize,
    pub(crate) heads: Heads,
    pub(crate) gated: bool,
    /// The model's shape, for where its tensors are.
    pub(crate) config: ModelConfig,
}

impl Sizes {
    pub(crate) fn of(config: &ModelConfig) -> Result<Self, WgpuError> {
        config
            .validate()
            .map_err(hmmly_ml_llm::model::ModelError::from)?;
        check_decoding(config).map_err(WgpuError::Unsupported)?;
        Ok(Self {
            hidden: config.hidden_dim,
            kv: config.kv_dim(),
            ffn: config.ffn_dim(),
            vocab: config.vocab_size,
            heads: Heads {
                heads: config.num_heads,
                kv_heads: config.num_kv_heads,
                head_dim: config.head_dim(),
                window: config.effective_window(),
            },
            gated: config.activation.is_gated(),
            config: *config,
        })
    }
}

struct Kernels {
    matmul: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    rms_norm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    attention_kept: wgpu::ComputePipeline,
    activation: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(gpu: &Gpu, activation: Activation) -> Self {
        let build = |source: &str| pipeline(gpu.device(), source, "main");
        let stored = |source| wgsl::with_format(source, DType::F32);
        Self {
            matmul: build(&stored(wgsl::MATMUL)),
            gather: build(&stored(wgsl::GATHER)),
            rms_norm: build(&stored(wgsl::RMS_NORM)),
            rope: build(wgsl::ROPE),
            attention: build(wgsl::ATTENTION),
            attention_kept: build(wgsl::ATTENTION_CACHED),
            activation: build(match activation {
                Activation::SwiGlu => wgsl::SWIGLU,
                Activation::GeGlu => wgsl::GEGLU,
                Activation::SquaredRelu => wgsl::SQUARED_RELU,
            }),
            add: build(wgsl::ADD),
        }
    }
}

/// What one layer computes on the way, for some number of rows.
pub(crate) struct Acts {
    pub(crate) input: Values,
    pub(crate) normed1: Values,
    pub(crate) q: Values,
    pub(crate) k: Values,
    pub(crate) v: Values,
    pub(crate) attended: Values,
    /// The rows after the attention joined them.
    pub(crate) after: Values,
    pub(crate) normed2: Values,
    pub(crate) gate: Values,
    pub(crate) up: Option<Values>,
    pub(crate) act: Values,
}

impl Acts {
    pub(crate) fn new(gpu: &Gpu, sizes: Sizes, rows: usize) -> Result<Self, WgpuError> {
        let wide = || gpu.zeros(rows * sizes.hidden);
        let narrow = || gpu.zeros(rows * sizes.kv);
        let deep = || gpu.zeros(rows * sizes.ffn);
        Ok(Self {
            input: wide()?,
            normed1: wide()?,
            q: wide()?,
            k: narrow()?,
            v: narrow()?,
            attended: wide()?,
            after: wide()?,
            normed2: wide()?,
            gate: deep()?,
            up: sizes.gated.then(deep).transpose()?,
            act: deep()?,
        })
    }
}

/// What a layer's queries look at.
#[derive(Clone, Copy)]
pub(crate) enum Attend<'a> {
    /// The rows' own keys, keeping the weights for the backward pass.
    Keeping(&'a Values),
    /// The rows' own keys.
    Own,
    /// The keys and values of this many earlier positions, which the rows'
    /// join.
    After(&'a Values, &'a Values, usize),
}

/// The weights on the device and what a pass runs with.
pub(crate) struct Net {
    pub(crate) gpu: Gpu,
    pub(crate) sizes: Sizes,
    pub(crate) activation: Activation,
    kernels: Kernels,
    /// Every tensor the model has, in the file's order.
    pub(crate) weights: Vec<Stored>,
    turns: Values,
    /// A product about to be added to the rows, `[rows, hidden]`.
    tmp: Values,
    /// Multiplications of one dispatch.
    pub(crate) budget: usize,
}

impl Net {
    /// Puts `weights` on the device, for passes of up to `rows` rows.
    pub(crate) fn new(
        gpu: Gpu,
        config: &ModelConfig,
        weights: &ModelWeights,
        rows: usize,
    ) -> Result<Self, WgpuError> {
        let sizes = Sizes::of(config)?;
        weights.check(config)?;
        gpu.set_batch(DISPATCHES_PER_SUBMIT);
        let turns = turns(config.context_len, sizes.heads.head_dim, config.rope_theta)?;
        Ok(Self {
            kernels: Kernels::new(&gpu, config.activation),
            weights: weights
                .tensors()
                .filter(|tensor| !tensor.is_empty())
                .map(|tensor| gpu.upload_stored(tensor, DType::F32))
                .collect::<Result<_, _>>()?,
            turns: gpu.upload(&turns)?,
            tmp: gpu.zeros(rows * sizes.hidden)?,
            budget: WORK_PER_DISPATCH,
            activation: config.activation,
            sizes,
            gpu,
        })
    }

    /// The product kernel, for the backward pass too.
    pub(crate) fn matmul_kernel(&self) -> &wgpu::ComputePipeline {
        &self.kernels.matmul
    }

    /// `y = x w^T` with the weights at `index`.
    pub(crate) fn matmul(
        &self,
        x: &Values,
        index: usize,
        y: &Values,
        sizes: [usize; 3],
    ) -> Result<(), WgpuError> {
        let w = &self.weights[index];
        let weights = (&w.words, w.len);
        let kernel = &self.kernels.matmul;
        self.gpu
            .product(kernel, self.budget, [x, y], weights, sizes, [false, false])?;
        Ok(())
    }

    pub(crate) fn norm(
        &self,
        x: &Values,
        gain: usize,
        y: &Values,
        rows: usize,
    ) -> Result<(), WgpuError> {
        let sizes = [rows, self.sizes.hidden];
        let gain = &self.weights[gain];
        self.gpu
            .rms_norm(&self.kernels.rms_norm, [x, y], gain, sizes, RMS_EPS)?;
        Ok(())
    }

    /// Rotates queries (`heads`) or keys in place, the first row at `past`.
    pub(crate) fn rotate(
        &self,
        x: &Values,
        [rows, heads]: [usize; 2],
        past: usize,
        inverse: bool,
    ) -> Result<(), WgpuError> {
        let sizes = [rows, heads, self.sizes.heads.head_dim];
        let buffers = [x, &self.turns];
        self.gpu
            .rope(&self.kernels.rope, buffers, sizes, past, inverse)?;
        Ok(())
    }

    /// The embeddings of the `rows` ids in `ids`.
    pub(crate) fn embed(&self, ids: &Values, out: &Values, rows: usize) -> Result<(), WgpuError> {
        self.gather(0, ids, out, rows)
    }

    /// Adds the layer's own embedding of the one id in `ids` to `x`, if the
    /// model has them.
    pub(crate) fn add_ple(&self, group: usize, ids: &Values, x: &Values) -> Result<(), WgpuError> {
        let Some(table) = place::ple(&self.sizes.config, group) else {
            return Ok(());
        };
        self.gather(table, ids, &self.tmp, 1)?;
        self.add(x, &self.tmp, self.sizes.hidden)
    }

    /// The rows of the table at `index` that the `rows` ids name.
    fn gather(
        &self,
        index: usize,
        ids: &Values,
        out: &Values,
        rows: usize,
    ) -> Result<(), WgpuError> {
        let table = &self.weights[index];
        let width = self.sizes.hidden;
        for [first, count] in pieces(rows * width, 1, ELEMENTS_PER_DISPATCH) {
            let needs: [(usize, &[usize]); 3] = [
                (table.len, &[self.sizes.vocab, width]),
                (ids.len, &[rows]),
                (out.len, &[rows, width]),
            ];
            let groups = shape::grid(&needs, [count, 1])?;
            let p = hmmly_ml_wgpu::padded(words(&[first, count, width])?);
            let storage = [(1, &table.words), (2, ids), (3, out)];
            self.gpu
                .dispatch(&self.kernels.gather, &p, &storage, groups);
        }
        Ok(())
    }

    /// The activation of `acts.gate` (and `acts.up`), in `acts.act`.
    pub(crate) fn activate(&self, acts: &Acts, len: usize) -> Result<(), WgpuError> {
        let buffers: Vec<&Values> = [Some(&acts.gate), acts.up.as_ref(), Some(&acts.act)]
            .into_iter()
            .flatten()
            .collect();
        self.gpu
            .elementwise(&self.kernels.activation, &buffers, len)?;
        Ok(())
    }

    pub(crate) fn add(&self, x: &Values, y: &Values, len: usize) -> Result<(), WgpuError> {
        self.gpu.add(&self.kernels.add, x, y, len)?;
        Ok(())
    }

    /// One layer with the weights of `group` over the `rows` rows of
    /// `acts.input`, at the positions from `past` on. Writes the result to
    /// `out`, which may be the input.
    pub(crate) fn layer(
        &self,
        group: usize,
        acts: &Acts,
        out: &Values,
        rows: usize,
        attend: Attend<'_>,
    ) -> Result<(), WgpuError> {
        let Sizes {
            hidden,
            kv,
            ffn,
            heads,
            ..
        } = self.sizes;
        let s = self.sizes;
        let past = match attend {
            Attend::After(_, _, past) => past,
            Attend::Keeping(_) | Attend::Own => 0,
        };
        let square = [rows, hidden, hidden];
        let narrow = [rows, hidden, kv];
        let wide = rows * hidden;

        self.norm(
            &acts.input,
            place::at(&s.config, group, ATTN_GAIN),
            &acts.normed1,
            rows,
        )?;
        self.matmul(
            &acts.normed1,
            place::at(&s.config, group, WQ),
            &acts.q,
            square,
        )?;
        self.matmul(
            &acts.normed1,
            place::at(&s.config, group, WK),
            &acts.k,
            narrow,
        )?;
        self.matmul(
            &acts.normed1,
            place::at(&s.config, group, WV),
            &acts.v,
            narrow,
        )?;
        self.rotate(&acts.q, [rows, heads.heads], past, false)?;
        self.rotate(&acts.k, [rows, heads.kv_heads], past, false)?;
        let (keys, values, table) = match attend {
            Attend::Keeping(table) => (&acts.k, &acts.v, Some(table)),
            Attend::Own => (&acts.k, &acts.v, None),
            Attend::After(keys, values, _) => {
                self.gpu.copy(&acts.k, keys, past * kv, rows * kv)?;
                self.gpu.copy(&acts.v, values, past * kv, rows * kv)?;
                (keys, values, None)
            }
        };
        let buffers = [&acts.q, keys, values, &acts.attended];
        self.attend(buffers, table, [rows, past])?;
        self.matmul(
            &acts.attended,
            place::at(&s.config, group, WO),
            &self.tmp,
            square,
        )?;
        self.gpu.copy(&acts.input, &acts.after, 0, wide)?;
        self.add(&acts.after, &self.tmp, wide)?;

        self.norm(
            &acts.after,
            place::at(&s.config, group, MLP_GAIN),
            &acts.normed2,
            rows,
        )?;
        let up = [rows, hidden, ffn];
        self.matmul(
            &acts.normed2,
            place::at(&s.config, group, GATE),
            &acts.gate,
            up,
        )?;
        if let Some(values) = &acts.up {
            self.matmul(&acts.normed2, place::at(&s.config, group, UP), values, up)?;
        }
        self.activate(acts, rows * ffn)?;
        self.matmul(
            &acts.act,
            place::down(&s.config, group),
            &self.tmp,
            [rows, ffn, hidden],
        )?;
        self.gpu.copy(&acts.after, out, 0, wide)?;
        self.add(out, &self.tmp, wide)
    }

    /// The attention of `rows` queries from position `past` on over the keys
    /// and values, keeping the weights in `table` where one is given.
    pub(crate) fn attend(
        &self,
        buffers: [&Values; 4],
        table: Option<&Values>,
        [rows, past]: [usize; 2],
    ) -> Result<(), WgpuError> {
        let kernel = if table.is_some() {
            &self.kernels.attention_kept
        } else {
            &self.kernels.attention
        };
        let heads = self.sizes.heads;
        self.gpu
            .attention(kernel, self.budget, buffers, table, [rows, past], heads)?;
        Ok(())
    }

    /// The final norm of `x` into `normed` and the tied output head into
    /// `logits`.
    pub(crate) fn head(
        &self,
        x: &Values,
        normed: &Values,
        logits: &Values,
        rows: usize,
    ) -> Result<(), WgpuError> {
        self.norm(x, self.weights.len() - 1, normed, rows)?;
        let sizes = [rows, self.sizes.hidden, self.sizes.vocab];
        self.matmul(normed, 0, logits, sizes)
    }
}
