//! The backward pass, as `backward_into`: the tied head's gradient, each
//! layer in reverse, then the other half of the embedding's.

use hmmly_ml_llm::config::LayerLayout;
use hmmly_ml_llm::model::RMS_EPS;
use hmmly_ml_llm::model::place::{self, ATTN_GAIN, GATE, MLP_GAIN, UP, WK, WO, WQ, WV};
use hmmly_ml_ops::number::DType;
use hmmly_ml_ops::{Activation, wgsl};
use hmmly_ml_wgpu::{ELEMENTS_PER_DISPATCH, Values, padded, pieces, pipeline, shape, words};

use crate::WgpuError;
use crate::net::{Acts, Net, Sizes};

struct Kernels {
    rms_norm_bwd: wgpu::ComputePipeline,
    sum_rows: wgpu::ComputePipeline,
    activation_bwd: wgpu::ComputePipeline,
    attention_dq: wgpu::ComputePipeline,
    attention_dkv: wgpu::ComputePipeline,
    scatter_add: wgpu::ComputePipeline,
}

/// The buffers only the backward pass needs, for one window.
pub(crate) struct Back {
    kernels: Kernels,
    /// The gradient at a layer's output, then at its input.
    pub(crate) dy: Values,
    /// The gradient between a layer's two halves.
    between: Values,
    d_normed: Values,
    d_attended: Values,
    dq: Values,
    dk: Values,
    dv: Values,
    /// A product about to be added, or a kernel's per-row part.
    term: Values,
    d_act: Values,
    d_gate: Values,
    d_up: Option<Values>,
    d_scores: Values,
    /// One matrix's gradient, about to be added to the sum.
    one: Values,
    /// The distinct ids of the window, where each one's positions start and
    /// the positions.
    ids: Values,
    offsets: Values,
    positions: Values,
}

impl Back {
    pub(crate) fn new(net: &Net, rows: usize, band: usize) -> Result<Self, WgpuError> {
        let (gpu, sizes) = (&net.gpu, net.sizes);
        let build = |source: &str| pipeline(gpu.device(), source, "main");
        let kernels = Kernels {
            rms_norm_bwd: build(&wgsl::with_format(wgsl::RMS_NORM_BWD, DType::F32)),
            sum_rows: build(wgsl::SUM_ROWS),
            activation_bwd: build(match net.activation {
                Activation::SwiGlu => wgsl::SWIGLU_BWD,
                Activation::GeGlu => wgsl::GEGLU_BWD,
                Activation::SquaredRelu => wgsl::SQUARED_RELU_BWD,
            }),
            attention_dq: build(wgsl::ATTENTION_DQ_CACHED),
            attention_dkv: build(wgsl::ATTENTION_DKV_CACHED),
            scatter_add: build(wgsl::SCATTER_ADD),
        };
        let wide = || gpu.zeros(rows * sizes.hidden);
        let narrow = || gpu.zeros(rows * sizes.kv);
        let deep = || gpu.zeros(rows * sizes.ffn);
        let largest = net.weights.iter().map(|w| w.len).max().unwrap_or(1);
        Ok(Self {
            kernels,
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
            d_up: sizes.gated.then(deep).transpose()?,
            d_scores: gpu.zeros(rows * sizes.heads.heads * band)?,
            one: gpu.zeros(largest)?,
            ids: gpu.zeros(rows)?,
            offsets: gpu.zeros(rows + 1)?,
            positions: gpu.zeros(rows)?,
        })
    }
}

/// One window's backward pass, with what it reads and adds to.
pub(crate) struct Pass<'a> {
    pub(crate) net: &'a Net,
    pub(crate) back: &'a Back,
    /// The sums of the gradients, one per tensor of the model.
    pub(crate) grads: &'a [Values],
    pub(crate) rows: usize,
}

impl Pass<'_> {
    /// Adds to the gradient at `index`, `[out, ins]`, what `dy[rows, out]` at
    /// the output and `x[rows, ins]` at the input give.
    pub(crate) fn matrix(
        &self,
        dy: &Values,
        x: &Values,
        index: usize,
        [out, ins]: [usize; 2],
    ) -> Result<(), WgpuError> {
        let (net, one) = (self.net, &self.back.one);
        let buffers = [dy, x, one];
        net.gpu.gradient_of(
            net.matmul_kernel(),
            net.budget,
            buffers,
            [out, self.rows, ins],
        )?;
        net.add(&self.grads[index], one, out * ins)
    }

    /// The gradient `dx[rows, ins]` at the input of the matrix at `index`,
    /// from `dy[rows, out]` at its output.
    pub(crate) fn input(
        &self,
        dy: &Values,
        index: usize,
        dx: &Values,
        [out, ins]: [usize; 2],
    ) -> Result<(), WgpuError> {
        let net = self.net;
        let sizes = [self.rows, out, ins];
        let w = &net.weights[index];
        net.gpu
            .input_gradient(net.matmul_kernel(), net.budget, dy, w, dx, sizes)?;
        Ok(())
    }

    /// From `dy` at a norm's output: the gradient at its input `x` in `dx`,
    /// and its gain's added to the sum.
    pub(crate) fn norm(
        &self,
        dy: &Values,
        x: &Values,
        gain: usize,
        dx: &Values,
    ) -> Result<(), WgpuError> {
        let (gpu, back) = (&self.net.gpu, self.back);
        let sizes = [self.rows, self.net.sizes.hidden];
        let buffers = [dy, x, dx, &back.term];
        gpu.rms_norm_bwd(
            &back.kernels.rms_norm_bwd,
            buffers,
            &self.net.weights[gain],
            sizes,
            RMS_EPS,
        )?;
        gpu.sum_rows(&back.kernels.sum_rows, [&back.term, &back.one], sizes)?;
        self.net.add(&self.grads[gain], &back.one, sizes[1])
    }

    /// From the gradient at the logits and the rows before the final norm,
    /// leaves the gradient at the last layer's output in `back.dy`.
    pub(crate) fn head(
        &self,
        d_logits: &Values,
        normed: &Values,
        x: &Values,
    ) -> Result<(), WgpuError> {
        let (net, back) = (self.net, self.back);
        let Sizes { hidden, vocab, .. } = net.sizes;
        self.matrix(d_logits, normed, 0, [vocab, hidden])?;
        self.input(d_logits, 0, &back.d_normed, [vocab, hidden])?;
        self.norm(&back.d_normed, x, net.weights.len() - 1, &back.dy)
    }

    /// Takes the gradient at the layer's output from `back.dy` and leaves
    /// that at its input there.
    fn layer(&self, group: usize, acts: &Acts, table: &Values) -> Result<(), WgpuError> {
        self.feed_forward(group, acts)?;
        self.attention(group, acts, table)
    }

    /// The layer's second half, from `back.dy` to `back.between`.
    fn feed_forward(&self, group: usize, acts: &Acts) -> Result<(), WgpuError> {
        let (net, back, rows) = (self.net, self.back, self.rows);
        let s = net.sizes;
        let Sizes { hidden, ffn, .. } = s;
        let wide = rows * hidden;

        self.matrix(
            &back.dy,
            &acts.act,
            place::down(&s.config, group),
            [hidden, ffn],
        )?;
        self.input(
            &back.dy,
            place::down(&s.config, group),
            &back.d_act,
            [hidden, ffn],
        )?;
        let buffers: Vec<&Values> = [
            Some(&back.d_act),
            Some(&acts.gate),
            acts.up.as_ref(),
            Some(&back.d_gate),
            back.d_up.as_ref(),
        ]
        .into_iter()
        .flatten()
        .collect();
        net.gpu
            .elementwise(&back.kernels.activation_bwd, &buffers, rows * ffn)?;
        self.matrix(
            &back.d_gate,
            &acts.normed2,
            place::at(&s.config, group, GATE),
            [ffn, hidden],
        )?;
        self.input(
            &back.d_gate,
            place::at(&s.config, group, GATE),
            &back.d_normed,
            [ffn, hidden],
        )?;
        if let Some(d_up) = &back.d_up {
            self.matrix(
                d_up,
                &acts.normed2,
                place::at(&s.config, group, UP),
                [ffn, hidden],
            )?;
            self.input(
                d_up,
                place::at(&s.config, group, UP),
                &back.term,
                [ffn, hidden],
            )?;
            net.add(&back.d_normed, &back.term, wide)?;
        }
        self.norm(
            &back.d_normed,
            &acts.after,
            place::at(&s.config, group, MLP_GAIN),
            &back.between,
        )?;
        net.add(&back.between, &back.dy, wide)
    }

    /// The layer's first half, from `back.between` to `back.dy`.
    fn attention(&self, group: usize, acts: &Acts, table: &Values) -> Result<(), WgpuError> {
        let (net, back, rows) = (self.net, self.back, self.rows);
        let s = net.sizes;
        let Sizes {
            hidden, kv, heads, ..
        } = s;
        let wide = rows * hidden;

        self.matrix(
            &back.between,
            &acts.attended,
            place::at(&s.config, group, WO),
            [hidden, hidden],
        )?;
        self.input(
            &back.between,
            place::at(&s.config, group, WO),
            &back.d_attended,
            [hidden, hidden],
        )?;
        self.attention_gradients(acts, table)?;
        net.rotate(&back.dq, [rows, heads.heads], 0, true)?;
        net.rotate(&back.dk, [rows, heads.kv_heads], 0, true)?;
        self.matrix(
            &back.dq,
            &acts.normed1,
            place::at(&s.config, group, WQ),
            [hidden, hidden],
        )?;
        self.matrix(
            &back.dk,
            &acts.normed1,
            place::at(&s.config, group, WK),
            [kv, hidden],
        )?;
        self.matrix(
            &back.dv,
            &acts.normed1,
            place::at(&s.config, group, WV),
            [kv, hidden],
        )?;
        self.input(
            &back.dq,
            place::at(&s.config, group, WQ),
            &back.d_normed,
            [hidden, hidden],
        )?;
        for (from, which) in [(&back.dk, WK), (&back.dv, WV)] {
            self.input(
                from,
                place::at(&s.config, group, which),
                &back.term,
                [kv, hidden],
            )?;
            net.add(&back.d_normed, &back.term, wide)?;
        }
        self.norm(
            &back.d_normed,
            &acts.input,
            place::at(&s.config, group, ATTN_GAIN),
            &back.dy,
        )?;
        net.add(&back.dy, &back.between, wide)
    }

    /// The gradients at the queries, keys and values, before the rotation's,
    /// from the one at the attention's output in `back.d_attended`.
    pub(crate) fn attention_gradients(&self, acts: &Acts, table: &Values) -> Result<(), WgpuError> {
        let (net, back, rows) = (self.net, self.back, self.rows);
        let heads = net.sizes.heads;
        let buffers = [
            &acts.k,
            &acts.v,
            table,
            &back.d_attended,
            &back.d_scores,
            &back.dq,
        ];
        net.gpu.attention_dq_cached(
            &back.kernels.attention_dq,
            net.budget,
            buffers,
            rows,
            heads,
        )?;
        let buffers = [
            &acts.q,
            table,
            &back.d_attended,
            &back.d_scores,
            &back.dk,
            &back.dv,
        ];
        net.gpu.attention_dkv_cached(
            &back.kernels.attention_dkv,
            net.budget,
            buffers,
            rows,
            heads,
        )?;
        Ok(())
    }

    /// Runs the layers in reverse from the gradient in `back.dy`, then adds
    /// the lookup's gradient for the window's `ids`.
    pub(crate) fn layers(
        &self,
        layout: &LayerLayout,
        acts: &[(Acts, Values)],
        ids: &[u32],
    ) -> Result<(), WgpuError> {
        for depth in (0..layout.depth()).rev() {
            let (acts, table) = &acts[depth];
            self.layer(layout.group(depth), acts, table)?;
        }
        self.lookup(ids)
    }

    fn lookup(&self, ids: &[u32]) -> Result<(), WgpuError> {
        let (net, back) = (self.net, self.back);
        let index = Index::of(ids);
        net.gpu.write_words(&back.ids, &index.ids)?;
        net.gpu.write_words(&back.offsets, &index.offsets)?;
        net.gpu.write_words(&back.positions, &index.positions)?;
        let width = net.sizes.hidden;
        let table = &self.grads[0];
        for [first, count] in pieces(index.ids.len() * width, 1, ELEMENTS_PER_DISPATCH) {
            let needs: [(usize, &[usize]); 2] = [
                (back.dy.len, &[ids.len(), width]),
                (table.len, &[net.sizes.vocab, width]),
            ];
            let groups = shape::grid(&needs, [count, 1])?;
            let p = padded(words(&[first, count, width])?);
            let storage = [
                (1, &back.dy),
                (2, &back.ids),
                (3, &back.offsets),
                (4, &back.positions),
                (5, table),
            ];
            net.gpu
                .dispatch(&back.kernels.scatter_add, &p, &storage, groups);
        }
        Ok(())
    }
}

/// Which positions hold each id of a window, so that the lookup's gradient
/// visits only the rows the window used.
struct Index {
    ids: Vec<usize>,
    offsets: Vec<usize>,
    positions: Vec<usize>,
}

impl Index {
    fn of(ids: &[u32]) -> Self {
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_by_key(|&position| ids[position]);
        let mut distinct = Vec::new();
        let mut offsets = Vec::new();
        for (at, &position) in order.iter().enumerate() {
            let id = ids[position] as usize;
            if distinct.last() != Some(&id) {
                distinct.push(id);
                offsets.push(at);
            }
        }
        offsets.push(order.len());
        Self {
            ids: distinct,
            offsets,
            positions: order,
        }
    }
}
