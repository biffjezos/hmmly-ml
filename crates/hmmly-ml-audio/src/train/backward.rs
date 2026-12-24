//! The loss of one chunk and its gradient, as the reference computes them.
//! The activations of a block are computed again in its backward pass, so
//! only the blocks' inputs are kept.

use hmmly_ml_llm_ops::{
    Activation, AttentionShape, HeadLayout, attention_bwd, attention_fwd, cross_entropy,
    linear_bwd, linear_fwd, rmsnorm_bwd, rmsnorm_fwd,
};

use crate::artifact::MusicTransformer;
use crate::config::{CODEBOOK_SIZE, CODEBOOKS};
use crate::model::{
    Block, BlockCache, EPS, FeedForward, Frame, add, feed_forward, next_state, rotate, rotate_back,
};

use super::TrainError;

/// One chunk to learn from.
#[derive(Debug, Clone, Copy)]
pub(super) struct Sequence<'a> {
    /// History frames, then the chunk's inputs.
    pub(super) frames: &'a [Frame],
    /// How many of `frames` are history.
    pub(super) history: usize,
    /// The frame each chunk input should predict.
    pub(super) labels: &'a [Frame],
    /// Which of those count.
    pub(super) mask: &'a [bool],
    /// The state of the recording's previous chunk.
    pub(super) state: Option<&'a [f32]>,
    /// The chunk's share of its batch's loss.
    pub(super) weight: f32,
}

/// What one chunk gave.
#[derive(Debug)]
pub(super) struct Outcome {
    pub(super) loss: f32,
    /// The state for the recording's next chunk.
    pub(super) state: Vec<f32>,
}

/// The length of one block's matrices.
fn block_len(model: &MusicTransformer) -> usize {
    let config = model.config();
    let (d, f) = (config.hidden_size, config.feed_forward_size);
    4 * d * d + 3 * d * f + 2 * d
}

/// Runs a chunk and, if `gradient` is given (as long as the weights, zeroed),
/// adds the gradient of the loss to it.
pub(super) fn run(
    model: &MusicTransformer,
    sequence: &Sequence<'_>,
    gradient: Option<&mut [f32]>,
) -> Result<Outcome, TrainError> {
    let config = model.config();
    let (d, memory) = (config.hidden_size, config.memory_tokens);
    let mut x = model.memory_tokens(sequence.state)?;
    model.embed(&mut x, sequence.frames);
    let layout = model.layout();
    let mut inputs = Vec::new();
    for block in &layout.blocks {
        if gradient.is_some() {
            inputs.push(x.clone());
        }
        x = model.block(x, block, &mut BlockCache::default())?;
    }
    let (memory_out, hidden) = x.split_at(memory * d);
    let audio = &hidden[sequence.history * d..];
    // The first chunk input is the start token; it is not part of the state.
    let state = next_state(memory_out.to_vec(), &audio[d..], d)?;

    let rows = sequence.labels.len();
    let counted: Vec<usize> = (0..rows).filter(|&t| sequence.mask[t]).collect();
    let mut loss = 0.0;
    let mut d_audio = vec![0.0; audio.len()];
    let mut selected = Vec::with_capacity(counted.len() * d);
    for &t in &counted {
        selected.extend_from_slice(&audio[t * d..(t + 1) * d]);
    }
    let mut d_selected = vec![0.0; selected.len()];
    let tables = CODEBOOKS * CODEBOOK_SIZE * d;
    let mut gradient = gradient;
    for book in 0..CODEBOOKS {
        if counted.is_empty() {
            break;
        }
        let head = &layout.heads[book * CODEBOOK_SIZE * d..][..CODEBOOK_SIZE * d];
        let logits = linear_fwd(&selected, head, counted.len(), d, CODEBOOK_SIZE)?;
        let targets: Vec<u32> = counted
            .iter()
            .map(|&t| u32::from(sequence.labels[t][book]))
            .collect();
        let (value, mut d_logits) = cross_entropy(&logits, &targets, counted.len(), CODEBOOK_SIZE)?;
        #[expect(clippy::cast_precision_loss, reason = "four codebooks")]
        let share = 1.0 / CODEBOOKS as f32;
        loss += value * share;
        if let Some(gradient) = gradient.as_deref_mut() {
            for v in &mut d_logits {
                *v *= share * sequence.weight;
            }
            let (d_hidden, d_head) =
                linear_bwd(&d_logits, &selected, head, counted.len(), d, CODEBOOK_SIZE)?;
            add(&mut d_selected, &d_hidden);
            add(
                &mut gradient[tables + book * CODEBOOK_SIZE * d..][..CODEBOOK_SIZE * d],
                &d_head,
            );
        }
    }
    let Some(gradient) = gradient else {
        return Ok(Outcome { loss, state });
    };

    for (row, &t) in d_selected.chunks_exact(d).zip(&counted) {
        d_audio[t * d..(t + 1) * d].copy_from_slice(row);
    }
    let mut dx = vec![0.0; (memory + sequence.history) * d];
    dx.extend(d_audio);
    let block_len = block_len(model);
    let blocks_start = 2 * tables;
    for (index, (block, input)) in layout.blocks.iter().zip(&inputs).enumerate().rev() {
        let target = &mut gradient[blocks_start + index * block_len..][..block_len];
        dx = backward_block(model, block, input, &dx, target)?;
    }

    // The frames' rows go to the embedding tables.
    for (frame, row) in sequence.frames.iter().zip(dx[memory * d..].chunks_exact(d)) {
        for (book, &id) in frame.iter().enumerate() {
            let id = usize::from(id);
            if id < CODEBOOK_SIZE {
                add(&mut gradient[(book * CODEBOOK_SIZE + id) * d..][..d], row);
            }
        }
    }
    // The memory rows go to the bank, or through the update block.
    let bank = blocks_start + config.layers * block_len;
    let d_memory = &dx[..memory * d];
    match sequence.state {
        None => add(&mut gradient[bank..][..memory * d], d_memory),
        Some(state) => {
            let target = &mut gradient[bank + memory * d..][..block_len];
            backward_block(model, &layout.memory_block, state, d_memory, target)?;
        }
    }
    Ok(Outcome { loss, state })
}

/// The gradient at the input of one block, given it at its output; adds the
/// gradients of its matrices to `gradient`, in the order of the file.
fn backward_block(
    model: &MusicTransformer,
    weights: &Block<'_>,
    input: &[f32],
    dy: &[f32],
    gradient: &mut [f32],
) -> Result<Vec<f32>, TrainError> {
    let config = model.config();
    let (width, ffn, heads) = (
        config.hidden_size,
        config.feed_forward_size,
        config.attention_heads,
    );
    let rows = input.len() / width;
    let head_dim = width / heads;
    let shape = AttentionShape {
        t_len: rows,
        window: rows,
        layout: HeadLayout {
            heads,
            kv_heads: heads,
            head_dim,
        },
    };

    let (n1, inv1) = rmsnorm_fwd(input, weights.norm1, rows, width, EPS)?;
    let queries = rotate(
        &linear_fwd(&n1, weights.q, rows, width, width)?,
        heads,
        head_dim,
        0,
    )?;
    let keys = rotate(
        &linear_fwd(&n1, weights.k, rows, width, width)?,
        heads,
        head_dim,
        0,
    )?;
    let values = linear_fwd(&n1, weights.v, rows, width, width)?;
    let (attended, probs) = attention_fwd(&queries, &keys, &values, shape)?;
    let mut x1 = input.to_vec();
    add(
        &mut x1,
        &linear_fwd(&attended, weights.o, rows, width, width)?,
    );
    let mut output = x1.clone();
    let FeedForward {
        normed: n2,
        inv_rms: inv2,
        gate,
        up,
        gated,
    } = feed_forward(&mut output, weights, width, ffn)?;

    let (d_gated, d_down) = linear_bwd(dy, &gated, weights.down, rows, ffn, width)?;
    let act = Activation::SwiGlu.backward(&d_gated, &gate, &up)?;
    let (mut d_n2, d_gate) = linear_bwd(&act.d_gate, &n2, weights.gate, rows, width, ffn)?;
    let (from_up, d_up) = linear_bwd(&act.d_up, &n2, weights.up, rows, width, ffn)?;
    add(&mut d_n2, &from_up);
    let (mut dx1, d_norm2) = rmsnorm_bwd(&d_n2, &x1, weights.norm2, &inv2, rows, width)?;
    add(&mut dx1, dy);

    let (d_attended, d_o) = linear_bwd(&dx1, &attended, weights.o, rows, width, width)?;
    let grads = attention_bwd(&d_attended, &queries, &keys, &values, &probs, shape)?;
    drop(probs);
    let (mut d_n1, d_v) = linear_bwd(&grads.dv, &n1, weights.v, rows, width, width)?;
    let (from_q, d_q) = linear_bwd(
        &rotate_back(grads.dq, heads, head_dim)?,
        &n1,
        weights.q,
        rows,
        width,
        width,
    )?;
    let (from_k, d_k) = linear_bwd(
        &rotate_back(grads.dk, heads, head_dim)?,
        &n1,
        weights.k,
        rows,
        width,
        width,
    )?;
    add(&mut d_n1, &from_q);
    add(&mut d_n1, &from_k);
    let (mut dx, d_norm1) = rmsnorm_bwd(&d_n1, input, weights.norm1, &inv1, rows, width)?;
    add(&mut dx, &dx1);

    let mut rest = gradient;
    for part in [
        &d_q, &d_k, &d_v, &d_o, &d_gate, &d_up, &d_down, &d_norm1, &d_norm2,
    ] {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(part.len());
        add(head, part);
        rest = tail;
    }
    Ok(dx)
}
