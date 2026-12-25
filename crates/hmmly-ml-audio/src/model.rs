//! The CPU reference forward pass, checked against fahrstuhlmusik's `PyTorch`
//! implementation; later kernels are checked against it. A pass over a whole
//! chunk and one frame at a time run the same code.
//!
//! One chunk is `[memory tokens][frames]`, attended causally. The memory
//! tokens of the first chunk are a learned bank; after that they are computed
//! from the state the previous chunk returned.

use hmmly_ml_llm_ops::{
    Activation, ActivationError, HeadLayout, OpError, RopeError, attention_step, linear_fwd,
    rmsnorm_fwd, rope_apply_at,
};

use crate::artifact::MusicTransformer;
use crate::config::{CODEBOOK_SIZE, CODEBOOKS};

/// The token that starts a chunk; it embeds as zero.
pub const BOS: u16 = 1024;
/// The token that ends a song; it embeds as zero.
pub const EOS: u16 = 1025;

/// Added to the mean square before the square root of a normalisation.
pub const EPS: f32 = 1e-6;
/// The base of the rotary frequencies.
pub const ROPE_THETA: f32 = 10_000.0;

/// One frame of audio: a token from each codebook.
pub type Frame = [u16; CODEBOOKS];

/// Why a forward pass is refused.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ForwardError {
    /// The frames, the state or the start of the memory update do not fit the
    /// model.
    #[error("invalid input: {0}")]
    Input(&'static str),
    /// The cache of keys and values could not be allocated.
    #[error("not enough memory for the attention cache")]
    Memory,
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

/// The keys and values a block has seen since the chunk started.
#[derive(Debug, Default)]
pub(crate) struct BlockCache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// The positions of one chunk processed so far.
#[derive(Debug)]
pub(crate) struct Cache {
    blocks: Vec<BlockCache>,
}

/// The result of one chunk.
#[derive(Debug, Clone)]
pub struct Chunk {
    /// The output vectors at the frame positions, `[frames, hidden_size]`.
    /// Row `t` predicts frame `t + 1`; see [`MusicTransformer::logits`].
    pub hidden: Vec<f32>,
    /// The state to pass to the next chunk,
    /// `[memory_tokens, hidden_size]`.
    pub state: Vec<f32>,
}

/// The matrices of one transformer block, all `[out, in]` row-major.
#[derive(Debug, Clone, Copy)]
pub struct Block<'a> {
    /// Query projection, `hidden x hidden`.
    pub q: &'a [f32],
    /// Key projection, `hidden x hidden`.
    pub k: &'a [f32],
    /// Value projection, `hidden x hidden`.
    pub v: &'a [f32],
    /// Attention output, `hidden x hidden`.
    pub o: &'a [f32],
    /// Gate projection, `feed_forward x hidden`.
    pub gate: &'a [f32],
    /// Up projection, `feed_forward x hidden`.
    pub up: &'a [f32],
    /// Down projection, `hidden x feed_forward`.
    pub down: &'a [f32],
    /// Gain of the first normalisation, `hidden`.
    pub norm1: &'a [f32],
    /// Gain of the second normalisation, `hidden`.
    pub norm2: &'a [f32],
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
#[derive(Debug, Clone)]
pub struct Layout<'a> {
    /// The four embedding tables, each `1024 x hidden`.
    pub embeddings: &'a [f32],
    /// The four output heads, each `1024 x hidden`.
    pub heads: &'a [f32],
    /// The transformer blocks in order.
    pub blocks: Vec<Block<'a>>,
    /// The memory tokens of the first chunk, `memory_tokens x hidden`.
    pub memory_bank: &'a [f32],
    /// The block that computes later memory tokens.
    pub memory_block: Block<'a>,
}

impl MusicTransformer {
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
        let mut cache = self.cache();
        let mut x = self.memory_tokens(state)?;
        self.embed(&mut x, frames);
        let mut x = self.run(x, &mut cache)?;
        let hidden = x.split_off(memory * d);
        let state = next_state(x, &hidden[memory_update_start * d..], d)?;
        Ok(Chunk { hidden, state })
    }

    /// An empty cache for one chunk.
    pub(crate) fn cache(&self) -> Cache {
        Cache {
            blocks: (0..self.config().layers)
                .map(|_| BlockCache::default())
                .collect(),
        }
    }

    /// The memory tokens a chunk starts with.
    pub(crate) fn memory_tokens(&self, state: Option<&[f32]>) -> Result<Vec<f32>, ForwardError> {
        let layout = self.layout();
        match state {
            Some(state) => self.block(
                state.to_vec(),
                &layout.memory_block,
                &mut BlockCache::default(),
            ),
            None => Ok(layout.memory_bank.to_vec()),
        }
    }

    /// Appends each frame's embedding to `x`.
    pub fn embed(&self, x: &mut Vec<f32>, frames: &[Frame]) {
        embed(
            x,
            frames,
            self.layout().embeddings,
            self.config().hidden_size,
        );
    }

    /// Runs the rows of `x`, which follow the positions already in `cache`,
    /// through all blocks.
    pub(crate) fn run(&self, mut x: Vec<f32>, cache: &mut Cache) -> Result<Vec<f32>, ForwardError> {
        let layout = self.layout();
        for (block, cache) in layout.blocks.iter().zip(&mut cache.blocks) {
            x = self.block(x, block, cache)?;
        }
        Ok(x)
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

    /// The parts of the weights, whose total length the constructors check.
    #[must_use]
    pub fn layout(&self) -> Layout<'_> {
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
    /// input and added back to `x`. The rows of `x` come after the positions
    /// already in `cache`, which gains their keys and values.
    pub(crate) fn block(
        &self,
        mut x: Vec<f32>,
        weights: &Block<'_>,
        cache: &mut BlockCache,
    ) -> Result<Vec<f32>, ForwardError> {
        let config = self.config();
        let (hidden, ffn) = (config.hidden_size, config.feed_forward_size);
        let heads = config.attention_heads;
        let rows = x.len() / hidden;
        let past = cache.keys.len() / hidden;
        let layout = HeadLayout {
            heads,
            kv_heads: heads,
            head_dim: hidden / heads,
        };

        let (normed, _) = rmsnorm_fwd(&x, weights.norm1, rows, hidden, EPS)?;
        let rotated = |matrix| -> Result<Vec<f32>, ForwardError> {
            let projected = linear_fwd(&normed, matrix, rows, hidden, hidden)?;
            rotate(&projected, heads, layout.head_dim, past)
        };
        let queries = rotated(weights.q)?;
        append(&mut cache.keys, &rotated(weights.k)?)?;
        let values = linear_fwd(&normed, weights.v, rows, hidden, hidden)?;
        append(&mut cache.values, &values)?;
        // Row by row, so that no table of probabilities is kept.
        let mut attended = Vec::with_capacity(x.len());
        for (t, query) in queries.chunks_exact(hidden).enumerate() {
            let seen = past + t + 1;
            let end = seen * hidden;
            attended.extend(attention_step(
                query,
                &cache.keys[..end],
                &cache.values[..end],
                seen,
                layout,
            )?);
        }
        add(
            &mut x,
            &linear_fwd(&attended, weights.o, rows, hidden, hidden)?,
        );

        feed_forward(&mut x, weights, hidden, ffn)?;
        Ok(x)
    }
}

/// What the feed-forward half of a block computed on the way, for the
/// backward pass.
pub(crate) struct FeedForward {
    pub(crate) normed: Vec<f32>,
    pub(crate) inv_rms: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) gated: Vec<f32>,
}

/// The second half of a block: the gated feed-forward on the normalised `x`,
/// added back to it.
pub(crate) fn feed_forward(
    x: &mut [f32],
    weights: &Block<'_>,
    hidden: usize,
    ffn: usize,
) -> Result<FeedForward, ForwardError> {
    let rows = x.len() / hidden;
    let (normed, inv_rms) = rmsnorm_fwd(x, weights.norm2, rows, hidden, EPS)?;
    let gate = linear_fwd(&normed, weights.gate, rows, hidden, ffn)?;
    let up = linear_fwd(&normed, weights.up, rows, hidden, ffn)?;
    let gated = Activation::SwiGlu.forward(&gate, &up)?;
    add(x, &linear_fwd(&gated, weights.down, rows, ffn, hidden)?);
    Ok(FeedForward {
        normed,
        inv_rms,
        gate,
        up,
        gated,
    })
}

/// The projections of queries or keys, `[rows, heads * head_dim]`, reordered
/// into pairs and rotated by their positions from `past` on.
pub(crate) fn rotate(
    projected: &[f32],
    heads: usize,
    head_dim: usize,
    past: usize,
) -> Result<Vec<f32>, ForwardError> {
    let mut pairs = interleave(projected, head_dim, 1);
    let rows = pairs.len() / (heads * head_dim);
    rope_apply_at(&mut pairs, rows, heads, head_dim, ROPE_THETA, past, false)?;
    Ok(pairs)
}

/// The gradient of [`rotate`] with `past` zero: rotate back and undo the
/// reordering.
pub(crate) fn rotate_back(
    mut gradient: Vec<f32>,
    heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, ForwardError> {
    let rows = gradient.len() / (heads * head_dim);
    rope_apply_at(&mut gradient, rows, heads, head_dim, ROPE_THETA, 0, true)?;
    let half = head_dim / 2;
    let mut out = gradient.clone();
    for (to, from) in out
        .chunks_exact_mut(head_dim)
        .zip(gradient.chunks_exact(head_dim))
    {
        for (i, pair) in from.chunks_exact(2).enumerate() {
            to[i] = pair[0];
            to[half + i] = pair[1];
        }
    }
    Ok(out)
}

/// Appends `from` to `to`, refusing instead of aborting when memory is short.
fn append(to: &mut Vec<f32>, from: &[f32]) -> Result<(), ForwardError> {
    to.try_reserve(from.len())
        .map_err(|_| ForwardError::Memory)?;
    to.extend_from_slice(from);
    Ok(())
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

/// Reorders each head of `x` from `[first half, second half]` to neighbouring
/// pairs, the order [`rope_apply_at`] rotates. A head has `head_dim` elements
/// of `width` values each: 1 for a row of outputs, the input size for the rows
/// of a projection's matrix, which puts its outputs in that order. Queries and
/// keys are reordered alike, so their dot products do not change.
#[must_use]
pub fn interleave(x: &[f32], head_dim: usize, width: usize) -> Vec<f32> {
    x.chunks_exact(head_dim * width)
        .flat_map(|head| {
            let (first, second) = head.split_at(head_dim / 2 * width);
            first
                .chunks_exact(width)
                .zip(second.chunks_exact(width))
                .flat_map(|(a, b)| a.iter().chain(b).copied())
        })
        .collect()
}

/// Puts what [`interleave`] reordered back.
#[must_use]
pub fn deinterleave(x: &[f32], head_dim: usize, width: usize) -> Vec<f32> {
    let pick = |head: &[f32], side: usize| -> Vec<f32> {
        head.chunks_exact(2 * width)
            .flat_map(|pair| pair[side * width..][..width].iter().copied())
            .collect()
    };
    x.chunks_exact(head_dim * width)
        .flat_map(|head| [pick(head, 0), pick(head, 1)].concat())
        .collect()
}

/// A chunk's next state: the memory outputs plus the mean of the frame
/// outputs, each token scaled to unit root mean square.
///
/// # Errors
/// [`ForwardError`] if the normalisation fails.
pub fn next_state(
    mut memory: Vec<f32>,
    frames: &[f32],
    d: usize,
) -> Result<Vec<f32>, ForwardError> {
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

pub(crate) fn add(to: &mut [f32], from: &[f32]) {
    for (a, b) in to.iter_mut().zip(from) {
        *a += b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tiny;

    const FRAMES: [Frame; 4] = [[BOS; 4], [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]];

    #[test]
    fn deinterleave_puts_back_what_interleave_reordered() {
        let values: Vec<f32> = (0u8..24).map(f32::from).collect();
        let paired = interleave(&values, 4, 3);
        assert!(!same(&paired, &values));
        assert!(same(&deinterleave(&paired, 4, 3), &values));
    }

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
        assert_eq!(
            interleave(&x, 4, 1),
            [1.0, 3.0, 2.0, 4.0, 5.0, 7.0, 6.0, 8.0]
        );
        // Elements of two values stay whole.
        assert_eq!(
            interleave(&x, 4, 2),
            [1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]
        );
    }
}
