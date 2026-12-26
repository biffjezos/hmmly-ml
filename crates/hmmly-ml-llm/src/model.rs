//! Weights, forward pass, backward pass and token-by-token decoding, on the
//! CPU. This is the reference every GPU kernel of the model is checked
//! against.
//!
//! One sequence at a time, row-major, without a batch dimension: a trainer
//! loops over its batch and sums gradients.

mod error;
mod layer;
mod weights;

use hmmly_compute_cpu::{reserve_f32, zeroed_f32};
use hmmly_ml_ops::{OpError, linear_bwd, linear_fwd, rmsnorm_bwd, rmsnorm_fwd};

pub use error::ModelError;
pub use weights::{Gradients, LayerWeights, ModelWeights};

use crate::config::{LayerLayout, ModelConfig};
use layer::{LayerCache, LayerKv};

/// Added under the root of every RMS norm; GPU kernels use the same.
pub const RMS_EPS: f32 = 1e-6;

/// What [`forward`] leaves for [`backward_into`].
pub struct Cache {
    /// The layout the pass ran: with a recurrent core it varies per call.
    layout: LayerLayout,
    tokens: Vec<u32>,
    layers: Vec<LayerCache>,
    /// Input of the final norm.
    last: Vec<f32>,
    normed: Vec<f32>,
    inv_rms: Vec<f32>,
}

/// Runs one sequence through the depth positions of `layout` (see
/// [`ModelConfig::layer_layout`]) and returns the logits, `[tokens, vocab]`.
///
/// # Errors
/// [`ModelError`] for an invalid configuration, weights or a layout of another
/// shape, no token or more than the context, an unknown token, or memory that
/// cannot be allocated.
pub fn forward(
    weights: &ModelWeights,
    config: &ModelConfig,
    tokens: &[u32],
    layout: &LayerLayout,
) -> Result<(Vec<f32>, Cache), ModelError> {
    weights.check(config)?;
    check_layout(weights, layout)?;
    check_tokens(tokens, config)?;
    let (rows, h) = (tokens.len(), config.hidden_dim);

    let mut hidden = gather_rows(&weights.embed, tokens, h)?;
    // One cache per depth position, not per weight set: activations differ
    // at every depth even where two share their weights.
    let mut layers = reserve(layout.depth())?;
    for depth in 0..layout.depth() {
        let layer = &weights.layers[layout.group(depth)];
        layers.push(layer.forward(&mut hidden, tokens, config)?);
    }
    let (normed, inv_rms) = rmsnorm_fwd(&hidden, &weights.final_norm_gain, rows, h, RMS_EPS)?;
    // The output head is tied to the embedding.
    let logits = linear_fwd(&normed, &weights.embed, rows, h, config.vocab_size)?;

    let mut kept = reserve(rows)?;
    kept.extend_from_slice(tokens);
    Ok((
        logits,
        Cache {
            layout: layout.clone(),
            tokens: kept,
            layers,
            last: hidden,
            normed,
            inv_rms,
        },
    ))
}

/// Adds the gradients of one [`forward`] call to `grads`, given `d_logits`,
/// the gradient at its logits. A batch sums into one buffer.
///
/// # Errors
/// As [`forward`]; also [`ModelError::Shape`] for gradients, a cache or
/// `d_logits` of another shape.
pub fn backward_into(
    weights: &ModelWeights,
    config: &ModelConfig,
    cache: &Cache,
    d_logits: &[f32],
    grads: &mut Gradients,
) -> Result<(), ModelError> {
    weights.check(config)?;
    grads.check(config)?;
    check_layout(weights, &cache.layout)?;
    check_tokens(&cache.tokens, config)?;
    let (rows, h) = (cache.tokens.len(), config.hidden_dim);

    let (d_normed, d_embed) = linear_bwd(
        d_logits,
        &cache.normed,
        &weights.embed,
        rows,
        h,
        config.vocab_size,
    )?;
    add(&mut grads.embed, &d_embed);
    let (mut d_hidden, d_gain) = rmsnorm_bwd(
        &d_normed,
        &cache.last,
        &weights.final_norm_gain,
        &cache.inv_rms,
        rows,
        h,
    )?;
    add(&mut grads.final_norm_gain, &d_gain);

    // Depth positions that share weights add into the same gradients.
    for (depth, kept) in cache.layers.iter().enumerate().rev() {
        let group = cache.layout.group(depth);
        d_hidden = weights.layers[group].backward(
            kept,
            &cache.tokens,
            config,
            d_hidden,
            &mut grads.layers[group],
        )?;
    }
    // The other half of the tied embedding's gradient.
    scatter_add_rows(&mut grads.embed, &cache.tokens, &d_hidden, h);
    Ok(())
}

/// The state of a generation: the keys and values still inside the attention
/// window, so that a new token costs one row and not the whole sequence.
pub struct GenCache {
    /// Fixed for the whole generation: a cached key belongs to one depth.
    layout: LayerLayout,
    layers: Vec<LayerKv>,
    /// Every token fed in so far.
    tokens: Vec<u32>,
}

impl GenCache {
    /// Position of the next token, the number fed in so far.
    #[must_use]
    pub fn position(&self) -> usize {
        self.tokens.len()
    }

    /// Every token fed in so far.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The layout the generation runs at.
    #[must_use]
    pub fn layout(&self) -> &LayerLayout {
        &self.layout
    }

    /// The cached keys and values of depth position `depth`, oldest first,
    /// `[cached, kv_dim]` each. Another backend is seeded from these.
    #[must_use]
    pub fn keys_and_values(&self, depth: usize) -> Option<(&[f32], &[f32])> {
        self.layers
            .get(depth)
            .map(|layer| (layer.k.as_slice(), layer.v.as_slice()))
    }
}

/// Runs a prompt at `layout` and returns the logits of its last token, from
/// which the first new token is sampled, with the cache to go on from.
///
/// # Errors
/// As [`forward`].
pub fn prefill(
    weights: &ModelWeights,
    config: &ModelConfig,
    tokens: &[u32],
    layout: &LayerLayout,
) -> Result<(Vec<f32>, GenCache), ModelError> {
    let (logits, cache) = forward(weights, config, tokens, layout)?;
    let start = logits.len() - config.vocab_size;
    let mut last = reserve_f32(config.vocab_size)?;
    last.extend_from_slice(&logits[start..]);

    let mut layers = reserve(cache.layers.len())?;
    for kept in cache.layers {
        let mut kv = LayerKv {
            k: kept.k,
            v: kept.v,
        };
        kv.trim(config.effective_window(), config.kv_dim());
        layers.push(kv);
    }
    Ok((
        last,
        GenCache {
            layout: cache.layout,
            layers,
            tokens: cache.tokens,
        },
    ))
}

/// Feeds one token in and returns its logits.
///
/// # Errors
/// As [`forward`]; [`ModelError::Length`] once the context is full. After an
/// error the cache is no longer usable.
pub fn decode_step(
    weights: &ModelWeights,
    config: &ModelConfig,
    cache: &mut GenCache,
    token: u32,
) -> Result<Vec<f32>, ModelError> {
    weights.check(config)?;
    check_layout(weights, &cache.layout)?;
    check_tokens(&[token], config)?;
    let position = cache.position();
    if position >= config.context_len {
        return Err(ModelError::Length {
            tokens: position + 1,
            context_len: config.context_len,
        });
    }
    cache
        .tokens
        .try_reserve(1)
        .map_err(|_| OpError::Allocation)?;
    let h = config.hidden_dim;
    let mut hidden = gather_rows(&weights.embed, &[token], h)?;
    for (depth, kv) in cache.layers.iter_mut().enumerate() {
        let layer = &weights.layers[cache.layout.group(depth)];
        layer.step(&mut hidden, token, position, config, kv)?;
    }
    let (normed, _) = rmsnorm_fwd(&hidden, &weights.final_norm_gain, 1, h, RMS_EPS)?;
    let logits = linear_fwd(&normed, &weights.embed, 1, h, config.vocab_size)?;
    cache.tokens.push(token);
    Ok(logits)
}

fn check_layout(weights: &ModelWeights, layout: &LayerLayout) -> Result<(), ModelError> {
    if (0..layout.depth()).any(|depth| layout.group(depth) >= weights.layers.len()) {
        return Err(ModelError::Shape);
    }
    Ok(())
}

fn check_tokens(tokens: &[u32], config: &ModelConfig) -> Result<(), ModelError> {
    if tokens.is_empty() || tokens.len() > config.context_len {
        return Err(ModelError::Length {
            tokens: tokens.len(),
            context_len: config.context_len,
        });
    }
    check_vocabulary(tokens, config)
}

/// Where each tensor is among a model's, in the order of
/// [`ModelWeights::tensors`] without the empty ones: the embeddings, each
/// layer's, then the final norm's gain. For the trainers that keep one buffer
/// per tensor.
pub mod place {
    use super::ModelConfig;

    /// A layer's norm before the attention.
    pub const ATTN_GAIN: usize = 0;
    /// The query projection.
    pub const WQ: usize = 1;
    /// The key projection.
    pub const WK: usize = 2;
    /// The value projection.
    pub const WV: usize = 3;
    /// The attention's output projection.
    pub const WO: usize = 4;
    /// The norm before the feed-forward.
    pub const MLP_GAIN: usize = 5;
    /// The gate projection.
    pub const GATE: usize = 6;
    /// The up projection, there only when the activation is gated; the down
    /// projection is always a layer's last.
    pub const UP: usize = 7;

    /// Tensors of one layer.
    #[must_use]
    pub fn per_layer(config: &ModelConfig) -> usize {
        8 + usize::from(config.activation.is_gated()) + usize::from(config.use_ple)
    }

    /// The per-layer embeddings of the layer `group`, its first tensor, if the
    /// model has them.
    #[must_use]
    pub fn ple(config: &ModelConfig, group: usize) -> Option<usize> {
        config.use_ple.then(|| 1 + group * per_layer(config))
    }

    /// The tensor `which` of the layer `group`.
    #[must_use]
    pub fn at(config: &ModelConfig, group: usize, which: usize) -> usize {
        1 + group * per_layer(config) + usize::from(config.use_ple) + which
    }

    /// The down projection of the layer `group`.
    #[must_use]
    pub fn down(config: &ModelConfig, group: usize) -> usize {
        group * per_layer(config) + per_layer(config)
    }
}

/// Refuses a token the model has no row for.
///
/// # Errors
/// [`ModelError::Token`] for the first such id.
pub fn check_vocabulary(tokens: &[u32], config: &ModelConfig) -> Result<(), ModelError> {
    match tokens
        .iter()
        .find(|&&id| usize::try_from(id).is_ok_and(|id| id >= config.vocab_size))
    {
        Some(&id) => Err(ModelError::Token {
            id,
            vocab_size: config.vocab_size,
        }),
        None => Ok(()),
    }
}

/// An empty vector with room for `len` entries.
fn reserve<T>(len: usize) -> Result<Vec<T>, ModelError> {
    let mut vector = Vec::new();
    vector
        .try_reserve_exact(len)
        .map_err(|_| OpError::Allocation)?;
    Ok(vector)
}

fn copy(values: &[f32]) -> Result<Vec<f32>, ModelError> {
    let mut copy = reserve_f32(values.len())?;
    copy.extend_from_slice(values);
    Ok(copy)
}

fn add(into: &mut [f32], values: &[f32]) {
    for (into, value) in into.iter_mut().zip(values) {
        *into += value;
    }
}

/// The table's rows of `ids`, which the caller has checked.
fn gather_rows(table: &[f32], ids: &[u32], width: usize) -> Result<Vec<f32>, ModelError> {
    let mut out = zeroed_f32(ids.len().checked_mul(width).ok_or(ModelError::Shape)?)?;
    for (row, &id) in out.chunks_exact_mut(width).zip(ids) {
        let start = id as usize * width;
        row.copy_from_slice(&table[start..start + width]);
    }
    Ok(out)
}

/// Adds row `t` of `rows` to the table's row of `ids[t]`.
fn scatter_add_rows(table: &mut [f32], ids: &[u32], rows: &[f32], width: usize) {
    for (row, &id) in rows.chunks_exact(width).zip(ids) {
        add(&mut table[id as usize * width..][..width], row);
    }
}

#[cfg(test)]
mod tests;
