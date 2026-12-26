//! One layer's forward, backward and single-token passes.

use hmmly_ml_ops::{
    AttentionGrad, AttentionShape, HeadLayout, attention_bwd, attention_fwd, attention_step,
    linear_bwd, linear_fwd, rmsnorm_bwd, rmsnorm_fwd, rope_apply, rope_apply_at,
};

use super::{LayerWeights, ModelError, RMS_EPS, add, copy, gather_rows, scatter_add_rows};
use crate::config::ModelConfig;

fn head_layout(config: &ModelConfig) -> HeadLayout {
    HeadLayout {
        heads: config.num_heads,
        kv_heads: config.num_kv_heads,
        head_dim: config.head_dim(),
    }
}

/// What a layer's forward pass leaves for its backward pass.
pub(super) struct LayerCache {
    /// Input of the norm before attention.
    input: Vec<f32>,
    normed1: Vec<f32>,
    inv_rms1: Vec<f32>,
    /// After `RoPE`, as `k`.
    q: Vec<f32>,
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
    probs: Vec<f32>,
    /// Attention output before `wo`.
    concat: Vec<f32>,
    /// Input of the norm before the feed-forward block.
    attended: Vec<f32>,
    normed2: Vec<f32>,
    inv_rms2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

/// The cached keys and values of one depth position, oldest first.
pub(super) struct LayerKv {
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
}

impl LayerKv {
    /// Drops everything but the last `window` positions; `width` is the
    /// values of one position.
    pub(super) fn trim(&mut self, window: usize, width: usize) {
        for cache in [&mut self.k, &mut self.v] {
            let excess = cache.len().saturating_sub(window.saturating_mul(width));
            cache.drain(..excess);
        }
    }
}

impl LayerWeights {
    /// The feed-forward projections of `normed`; `up` is empty for an
    /// ungated activation.
    fn ffn_projections(
        &self,
        normed: &[f32],
        config: &ModelConfig,
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let (h, f) = (config.hidden_dim, config.ffn_dim());
        let gate = linear_fwd(normed, &self.w_gate, rows, h, f)?;
        let up = if config.activation.is_gated() {
            linear_fwd(normed, &self.w_up, rows, h, f)?
        } else {
            Vec::new()
        };
        Ok((gate, up))
    }

    /// Adds this layer to the residual stream `hidden`, `[rows, hidden]`.
    pub(super) fn forward(
        &self,
        hidden: &mut [f32],
        tokens: &[u32],
        config: &ModelConfig,
    ) -> Result<LayerCache, ModelError> {
        let rows = tokens.len();
        let (h, kv) = (config.hidden_dim, config.kv_dim());
        let layout = head_layout(config);

        if config.use_ple {
            add(hidden, &gather_rows(&self.ple, tokens, h)?);
        }
        let input = copy(hidden)?;
        let (normed1, inv_rms1) = rmsnorm_fwd(hidden, &self.attn_norm_gain, rows, h, RMS_EPS)?;
        let mut q = linear_fwd(&normed1, &self.wq, rows, h, h)?;
        let mut k = linear_fwd(&normed1, &self.wk, rows, h, kv)?;
        let v = linear_fwd(&normed1, &self.wv, rows, h, kv)?;
        let theta = config.rope_theta;
        rope_apply(&mut q, rows, layout.heads, layout.head_dim, theta, false)?;
        rope_apply(&mut k, rows, layout.kv_heads, layout.head_dim, theta, false)?;
        let shape = AttentionShape {
            t_len: rows,
            window: config.effective_window(),
            layout,
        };
        let (concat, probs) = attention_fwd(&q, &k, &v, shape)?;
        add(hidden, &linear_fwd(&concat, &self.wo, rows, h, h)?);

        let attended = copy(hidden)?;
        let (normed2, inv_rms2) = rmsnorm_fwd(hidden, &self.mlp_norm_gain, rows, h, RMS_EPS)?;
        let (gate, up) = self.ffn_projections(&normed2, config, rows)?;
        let act = config.activation.forward(&gate, &up)?;
        add(
            hidden,
            &linear_fwd(&act, &self.w_down, rows, config.ffn_dim(), h)?,
        );

        Ok(LayerCache {
            input,
            normed1,
            inv_rms1,
            q,
            k,
            v,
            probs,
            concat,
            attended,
            normed2,
            inv_rms2,
            gate,
            up,
        })
    }

    /// Adds this layer's gradients to `grads` and returns the gradient at its
    /// input, given `d_hidden`, the gradient at its output.
    pub(super) fn backward(
        &self,
        cache: &LayerCache,
        tokens: &[u32],
        config: &ModelConfig,
        mut d_hidden: Vec<f32>,
        grads: &mut LayerWeights,
    ) -> Result<Vec<f32>, ModelError> {
        let rows = tokens.len();
        let (h, kv, f) = (config.hidden_dim, config.kv_dim(), config.ffn_dim());
        let layout = head_layout(config);

        // Feed-forward branch. The activation's value is not cached: it is a
        // pure function of the cached projections.
        let act = config.activation.forward(&cache.gate, &cache.up)?;
        let (d_act, d_w_down) = linear_bwd(&d_hidden, &act, &self.w_down, rows, f, h)?;
        add(&mut grads.w_down, &d_w_down);
        let grad = config.activation.backward(&d_act, &cache.gate, &cache.up)?;
        let (mut d_normed2, d_w_gate) =
            linear_bwd(&grad.d_gate, &cache.normed2, &self.w_gate, rows, h, f)?;
        add(&mut grads.w_gate, &d_w_gate);
        if config.activation.is_gated() {
            let (from_up, d_w_up) = linear_bwd(&grad.d_up, &cache.normed2, &self.w_up, rows, h, f)?;
            add(&mut grads.w_up, &d_w_up);
            add(&mut d_normed2, &from_up);
        }
        let (from_norm, d_gain) = rmsnorm_bwd(
            &d_normed2,
            &cache.attended,
            &self.mlp_norm_gain,
            &cache.inv_rms2,
            rows,
            h,
        )?;
        add(&mut grads.mlp_norm_gain, &d_gain);
        add(&mut d_hidden, &from_norm);

        // Attention branch.
        let (d_concat, output_grad) = linear_bwd(&d_hidden, &cache.concat, &self.wo, rows, h, h)?;
        add(&mut grads.wo, &output_grad);
        let shape = AttentionShape {
            t_len: rows,
            window: config.effective_window(),
            layout,
        };
        let AttentionGrad {
            dq: mut d_q,
            dk: mut d_k,
            dv: d_v,
        } = attention_bwd(&d_concat, &cache.q, &cache.k, &cache.v, &cache.probs, shape)?;
        let theta = config.rope_theta;
        rope_apply(&mut d_q, rows, layout.heads, layout.head_dim, theta, true)?;
        rope_apply(
            &mut d_k,
            rows,
            layout.kv_heads,
            layout.head_dim,
            theta,
            true,
        )?;

        let (mut d_normed1, query_grad) = linear_bwd(&d_q, &cache.normed1, &self.wq, rows, h, h)?;
        let (from_k, key_grad) = linear_bwd(&d_k, &cache.normed1, &self.wk, rows, h, kv)?;
        let (from_v, value_grad) = linear_bwd(&d_v, &cache.normed1, &self.wv, rows, h, kv)?;
        add(&mut grads.wq, &query_grad);
        add(&mut grads.wk, &key_grad);
        add(&mut grads.wv, &value_grad);
        add(&mut d_normed1, &from_k);
        add(&mut d_normed1, &from_v);
        let (from_norm, d_gain) = rmsnorm_bwd(
            &d_normed1,
            &cache.input,
            &self.attn_norm_gain,
            &cache.inv_rms1,
            rows,
            h,
        )?;
        add(&mut grads.attn_norm_gain, &d_gain);
        add(&mut d_hidden, &from_norm);

        // The per-layer embedding is added to the stream: the gradient passes
        // through and also lands in its table.
        if config.use_ple {
            scatter_add_rows(&mut grads.ple, tokens, &d_hidden, h);
        }
        Ok(d_hidden)
    }

    /// One token through this layer, at position `position`, against and into
    /// `kv`.
    pub(super) fn step(
        &self,
        hidden: &mut [f32],
        token: u32,
        position: usize,
        config: &ModelConfig,
        cache: &mut LayerKv,
    ) -> Result<(), ModelError> {
        let (h, kv) = (config.hidden_dim, config.kv_dim());
        let layout = head_layout(config);
        if config.use_ple {
            add(hidden, &gather_rows(&self.ple, &[token], h)?);
        }
        let (normed1, _) = rmsnorm_fwd(hidden, &self.attn_norm_gain, 1, h, RMS_EPS)?;
        let mut q = linear_fwd(&normed1, &self.wq, 1, h, h)?;
        let mut k = linear_fwd(&normed1, &self.wk, 1, h, kv)?;
        let v = linear_fwd(&normed1, &self.wv, 1, h, kv)?;
        // Rotated once, here: a cached key keeps the rotation of the position
        // it was written at, as in the whole-sequence pass.
        let theta = config.rope_theta;
        rope_apply_at(
            &mut q,
            1,
            layout.heads,
            layout.head_dim,
            theta,
            position,
            false,
        )?;
        rope_apply_at(
            &mut k,
            1,
            layout.kv_heads,
            layout.head_dim,
            theta,
            position,
            false,
        )?;
        for (cached, row) in [(&mut cache.k, &k), (&mut cache.v, &v)] {
            cached
                .try_reserve(row.len())
                .map_err(|_| hmmly_ml_ops::OpError::Allocation)?;
            cached.extend_from_slice(row);
        }
        // Trimmed before attending: a position sees exactly the `window` keys
        // that end at it, as in training.
        cache.trim(config.effective_window(), kv);
        let concat = attention_step(&q, &cache.k, &cache.v, cache.k.len() / kv, layout)?;
        add(hidden, &linear_fwd(&concat, &self.wo, 1, h, h)?);

        let (normed2, _) = rmsnorm_fwd(hidden, &self.mlp_norm_gain, 1, h, RMS_EPS)?;
        let (gate, up) = self.ffn_projections(&normed2, config, 1)?;
        let act = config.activation.forward(&gate, &up)?;
        add(
            hidden,
            &linear_fwd(&act, &self.w_down, 1, config.ffn_dim(), h)?,
        );
        Ok(())
    }
}
