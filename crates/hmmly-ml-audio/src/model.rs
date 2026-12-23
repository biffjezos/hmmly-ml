//! The CPU reference forward pass, checked against fahrstuhlmusik's `PyTorch`
//! implementation. It keeps no cache; later kernels are checked against it.
//!
//! One chunk is `[memory tokens][frames]`, attended causally. The memory
//! tokens of the first chunk are a learned bank; after that they are computed
//! from the state the previous chunk returned.

use hmmly_ml_llm_ops::{
    Activation, ActivationError, HeadLayout, OpError, RopeError, attention_step, linear_fwd,
    rmsnorm_fwd, rope_apply,
};

use crate::artifact::FullSongModel;
use crate::config::{CODEBOOK_SIZE, CODEBOOKS};

/// The token that starts a chunk; it embeds as zero.
pub const BOS: u16 = 1024;
/// The token that ends a song; it embeds as zero.
pub const EOS: u16 = 1025;

const EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10_000.0;

/// One frame of audio: a token from each codebook.
pub type Frame = [u16; CODEBOOKS];

/// Why a forward pass is refused.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ForwardError {
    /// The frames, the state or the start of the memory update do not fit the
    /// model.
    #[error("invalid input: {0}")]
    Input(&'static str),
    /// A tensor operation failed, for example for lack of memory.
    #[error(transparent)]
    Op(#[from] OpError),
    /// The rotary embedding failed.
    #[error(transparent)]
    Rope(#[from] RopeError),
    /// The feed-forward activation failed.
    #[error(transparent)]
    Activation(#[from] ActivationError),
}

/// The result of one chunk.
#[derive(Debug, Clone)]
pub struct Chunk {
    /// The output vectors at the frame positions, `[frames, hidden_size]`.
    /// Row `t` predicts frame `t + 1`; see [`FullSongModel::logits`].
    pub hidden: Vec<f32>,
    /// The state to pass to the next chunk,
    /// `[memory_tokens, hidden_size]`.
    pub state: Vec<f32>,
}

/// The matrices of one transformer block.
struct Block<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    o: &'a [f32],
    gate: &'a [f32],
    up: &'a [f32],
    down: &'a [f32],
    norm1: &'a [f32],
    norm2: &'a [f32],
}

impl<'a> Block<'a> {
    /// Takes one block's matrices, in the order of the file.
    fn cut(take: &mut impl FnMut(usize) -> &'a [f32], hidden: usize, ffn: usize) -> Self {
        let square = hidden * hidden;
        Self {
            q: take(square),
            k: take(square),
            v: take(square),
            o: take(square),
            gate: take(ffn * hidden),
            up: take(ffn * hidden),
            down: take(hidden * ffn),
            norm1: take(hidden),
            norm2: take(hidden),
        }
    }
}

/// The weights, cut into the parts of the specification's layout.
struct Layout<'a> {
    embeddings: &'a [f32],
    heads: &'a [f32],
    blocks: Vec<Block<'a>>,
    memory_bank: &'a [f32],
    memory_block: Block<'a>,
}

impl FullSongModel {
    /// Runs one chunk of `frames` after the memory tokens. `state` is what the
    /// previous chunk returned, `None` for the first. The next state averages
    /// the outputs from `memory_update_start` on.
    ///
    /// # Errors
    /// [`ForwardError::Input`] if `frames` is empty, longer than the context,
    /// or holds a token above [`EOS`], `state` has the wrong length, or
    /// `memory_update_start` is past the frames.
    pub fn forward(
        &self,
        frames: &[Frame],
        state: Option<&[f32]>,
        memory_update_start: usize,
    ) -> Result<Chunk, ForwardError> {
        let config = self.config();
        let (d, memory) = (config.hidden_size, config.memory_tokens);
        if frames.is_empty() || frames.len() > config.context_frames {
            return Err(ForwardError::Input("frame count"));
        }
        if frames.iter().flatten().any(|&id| id > EOS) {
            return Err(ForwardError::Input("token"));
        }
        if memory_update_start >= frames.len() {
            return Err(ForwardError::Input("memory update start"));
        }
        if state.is_some_and(|s| s.len() != memory * d) {
            return Err(ForwardError::Input("state length"));
        }
        let layout = self.layout();
        let mut x = match state {
            Some(state) => self.block(state.to_vec(), &layout.memory_block)?,
            None => layout.memory_bank.to_vec(),
        };
        embed(&mut x, frames, layout.embeddings, d);
        for block in &layout.blocks {
            x = self.block(x, block)?;
        }
        let hidden = x.split_off(memory * d);
        let state = next_state(x, &hidden[memory_update_start * d..], d)?;
        Ok(Chunk { hidden, state })
    }

    /// The scores of the next frame's tokens, one vector per codebook, from
    /// one row of [`Chunk::hidden`].
    ///
    /// # Errors
    /// [`ForwardError::Input`] if `row` is not `hidden_size` long.
    pub fn logits(&self, row: &[f32]) -> Result<[Vec<f32>; CODEBOOKS], ForwardError> {
        let d = self.config().hidden_size;
        if row.len() != d {
            return Err(ForwardError::Input("row length"));
        }
        let heads = self.layout().heads;
        let mut logits: [Vec<f32>; CODEBOOKS] = Default::default();
        for (book, out) in logits.iter_mut().enumerate() {
            let head = &heads[book * CODEBOOK_SIZE * d..][..CODEBOOK_SIZE * d];
            *out = linear_fwd(row, head, 1, d, CODEBOOK_SIZE)?;
        }
        Ok(logits)
    }

    /// The parts of the weights. The loader guarantees their total length.
    fn layout(&self) -> Layout<'_> {
        let config = self.config();
        let (hidden, ffn) = (config.hidden_size, config.feed_forward_size);
        let mut rest = self.weights();
        let mut take = |len: usize| {
            let (part, tail) = rest.split_at(len);
            rest = tail;
            part
        };
        let tables = CODEBOOKS * CODEBOOK_SIZE * hidden;
        let embeddings = take(tables);
        let heads = take(tables);
        let blocks = (0..config.layers)
            .map(|_| Block::cut(&mut take, hidden, ffn))
            .collect();
        // The bank comes before the update block in the file.
        let memory_bank = take(config.memory_tokens * hidden);
        let memory_block = Block::cut(&mut take, hidden, ffn);
        Layout {
            embeddings,
            heads,
            blocks,
            memory_bank,
            memory_block,
        }
    }

    /// Causal self-attention and a gated feed-forward, each on a normalised
    /// input and added back to `x`.
    fn block(&self, mut x: Vec<f32>, weights: &Block<'_>) -> Result<Vec<f32>, ForwardError> {
        let config = self.config();
        let (hidden, ffn) = (config.hidden_size, config.feed_forward_size);
        let heads = config.attention_heads;
        let rows = x.len() / hidden;
        let layout = HeadLayout {
            heads,
            kv_heads: heads,
            head_dim: hidden / heads,
        };

        let (normed, _) = rmsnorm_fwd(&x, weights.norm1, rows, hidden, EPS)?;
        let rotated = |matrix| -> Result<Vec<f32>, ForwardError> {
            let mut rows_of_heads = interleave(
                &linear_fwd(&normed, matrix, rows, hidden, hidden)?,
                layout.head_dim,
            );
            rope_apply(
                &mut rows_of_heads,
                rows,
                heads,
                layout.head_dim,
                ROPE_THETA,
                false,
            )?;
            Ok(rows_of_heads)
        };
        let (queries, keys) = (rotated(weights.q)?, rotated(weights.k)?);
        let values = linear_fwd(&normed, weights.v, rows, hidden, hidden)?;
        // Row by row, so that no table of probabilities is kept.
        let mut attended = Vec::with_capacity(x.len());
        for (t, query) in queries.chunks_exact(hidden).enumerate() {
            let end = (t + 1) * hidden;
            attended.extend(attention_step(
                query,
                &keys[..end],
                &values[..end],
                t + 1,
                layout,
            )?);
        }
        add(
            &mut x,
            &linear_fwd(&attended, weights.o, rows, hidden, hidden)?,
        );

        let (normed, _) = rmsnorm_fwd(&x, weights.norm2, rows, hidden, EPS)?;
        let gate = linear_fwd(&normed, weights.gate, rows, hidden, ffn)?;
        let up = linear_fwd(&normed, weights.up, rows, hidden, ffn)?;
        let gated = Activation::SwiGlu.forward(&gate, &up)?;
        add(
            &mut x,
            &linear_fwd(&gated, weights.down, rows, ffn, hidden)?,
        );
        Ok(x)
    }
}

/// Appends each frame's embedding, the sum of its codebook entries, to `x`.
fn embed(x: &mut Vec<f32>, frames: &[Frame], tables: &[f32], d: usize) {
    for frame in frames {
        let start = x.len();
        x.resize(start + d, 0.0);
        for (book, &id) in frame.iter().enumerate() {
            let id = usize::from(id);
            if id < CODEBOOK_SIZE {
                add(
                    &mut x[start..],
                    &tables[(book * CODEBOOK_SIZE + id) * d..][..d],
                );
            }
        }
    }
}

/// Reorders each head from `[first half, second half]` to neighbouring pairs,
/// the order [`rope_apply`] rotates. Queries and keys are reordered alike, so
/// their dot products do not change.
fn interleave(x: &[f32], head_dim: usize) -> Vec<f32> {
    x.chunks_exact(head_dim)
        .flat_map(|head| {
            let (first, second) = head.split_at(head_dim / 2);
            first.iter().zip(second).flat_map(|(&a, &b)| [a, b])
        })
        .collect()
}

/// The memory outputs plus the mean frame output, each token scaled to unit
/// root mean square.
fn next_state(mut memory: Vec<f32>, frames: &[f32], d: usize) -> Result<Vec<f32>, ForwardError> {
    let mut mean = vec![0.0; d];
    let weight = 1.0 / count_as_f32(frames.len() / d);
    for row in frames.chunks_exact(d) {
        for (m, value) in mean.iter_mut().zip(row) {
            *m += value * weight;
        }
    }
    for token in memory.chunks_exact_mut(d) {
        add(token, &mean);
    }
    let rows = memory.len() / d;
    Ok(rmsnorm_fwd(&memory, &vec![1.0; d], rows, d, EPS)?.0)
}

/// A frame count, at most `MAX_CONTEXT_FRAMES`, as a float.
fn count_as_f32(count: usize) -> f32 {
    f32::from(u16::try_from(count).unwrap_or(u16::MAX))
}

fn add(to: &mut [f32], from: &[f32]) {
    for (a, b) in to.iter_mut().zip(from) {
        *a += b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tiny;

    const FRAMES: [Frame; 4] = [[BOS; 4], [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]];

    /// Equal up to rounding: Miri varies `sin`, `exp` and the like in their
    /// last bits from call to call.
    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    #[test]
    fn a_later_frame_does_not_change_earlier_outputs() {
        let model = tiny();
        let out = model.forward(&FRAMES, None, 1).unwrap();
        assert_eq!(out.hidden.len(), 4 * 4);
        assert_eq!(out.state.len(), 2 * 4);
        let mut changed = FRAMES;
        changed[3] = [500; 4];
        let other = model.forward(&changed, None, 1).unwrap();
        assert!(same(&out.hidden[..12], &other.hidden[..12]));
        assert!(!same(&out.hidden[12..], &other.hidden[12..]));
    }

    #[test]
    fn the_state_carries_into_the_next_chunk_and_is_normalised() {
        let model = tiny();
        let first = model.forward(&FRAMES, None, 1).unwrap();
        for token in first.state.chunks_exact(4) {
            let mean_square = token.iter().map(|v| v * v).sum::<f32>() / 4.0;
            assert!((mean_square - 1.0).abs() < 1e-3, "{mean_square}");
        }
        let second = model.forward(&FRAMES, Some(&first.state), 1).unwrap();
        assert!(!same(&first.hidden, &second.hidden));
    }

    #[test]
    fn start_and_end_tokens_embed_as_zero() {
        let model = tiny();
        let start = model.forward(&[[BOS; 4]], None, 0).unwrap();
        let end = model.forward(&[[EOS; 4]], None, 0).unwrap();
        assert!(same(&start.hidden, &end.hidden));
    }

    #[test]
    fn the_scores_have_one_entry_per_token_of_each_codebook() {
        let model = tiny();
        let out = model.forward(&FRAMES[..1], None, 0).unwrap();
        let logits = model.logits(&out.hidden).unwrap();
        assert!(logits.iter().all(|book| book.len() == CODEBOOK_SIZE));
        assert!(!same(&logits[0], &logits[1]));
        assert_eq!(
            model.logits(&[0.0; 3]),
            Err(ForwardError::Input("row length"))
        );
    }

    #[test]
    fn inputs_that_do_not_fit_are_refused() {
        let model = tiny();
        let refused = |frames: &[Frame], state: Option<&[f32]>, start| match model
            .forward(frames, state, start)
        {
            Err(ForwardError::Input(what)) => what,
            other => panic!("{other:?}"),
        };
        assert_eq!(refused(&[], None, 0), "frame count");
        assert_eq!(refused(&[[0; 4]; 5], None, 0), "frame count");
        assert_eq!(refused(&[[0, 0, 0, 1026]], None, 0), "token");
        assert_eq!(refused(&FRAMES, None, 4), "memory update start");
        assert_eq!(refused(&FRAMES, Some(&[0.0; 7]), 0), "state length");
    }

    #[test]
    fn heads_are_reordered_into_pairs() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert_eq!(interleave(&x, 4), [1.0, 3.0, 2.0, 4.0, 5.0, 7.0, 6.0, 8.0]);
    }
}
