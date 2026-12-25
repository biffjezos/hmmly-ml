//! Generating a song chunk by chunk.
//!
//! A chunk is `[memory tokens][history][BOS][new frames]`. The history is the
//! end of the earlier frames, at most `context_frames - chunk_frames - 1` of
//! them; the memory carries what lies before it. Each new frame is sampled
//! from the output at the position before it and then appended to the cache.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};

use hmmly_ml_llm_ops::Rng;

use crate::artifact::MusicTransformer;
use crate::config::{CODEBOOK_SIZE, CODEBOOKS, FRAME_RATE, GeneratorConfig};
use crate::model::{BOS, Cache, ForwardError, Frame, next_state};

/// The longest song of a fixed length: one hour.
pub const MAX_SECONDS: u32 = 3600;
/// The lowest sampling temperature.
pub const MIN_TEMPERATURE: f32 = 0.05;
/// The highest sampling temperature.
pub const MAX_TEMPERATURE: f32 = 2.0;

/// How to generate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerateOptions {
    /// Length in seconds, at most [`MAX_SECONDS`]; 0 runs until cancelled.
    pub seconds: u32,
    /// From [`MIN_TEMPERATURE`] to [`MAX_TEMPERATURE`].
    pub temperature: f32,
    /// Sample among this many most likely tokens; 0 means all of them.
    pub top_k: usize,
    /// The same model, options and seed give the same song.
    pub seed: u64,
}

/// Why generation is refused or stopped.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GenerateError {
    /// An option is out of range.
    #[error("{0} is out of range")]
    Option(&'static str),
    /// The model's scores are not finite.
    #[error("the model produced a score that is not finite")]
    NotFinite,
    /// An engine's device failed.
    #[error("{0}")]
    Engine(String),
    /// The forward pass failed.
    #[error(transparent)]
    Forward(#[from] ForwardError),
}

/// The passes generation needs, so that the CPU and a GPU run the same loop.
/// They are asynchronous because a browser cannot wait for its GPU.
#[expect(
    async_fn_in_trait,
    reason = "a browser's futures are not Send, so the trait does not ask for it"
)]
pub trait Engine {
    /// The model being run.
    fn model(&self) -> &MusicTransformer;

    /// Starts a chunk: forgets the last one, takes the memory tokens of
    /// `state` and runs them followed by `frames`. Returns the output rows of
    /// all of these, `[memory_tokens + frames, hidden_size]`.
    async fn start(
        &mut self,
        state: Option<&[f32]>,
        frames: &[Frame],
    ) -> Result<Vec<f32>, GenerateError>;

    /// Runs one more frame of the chunk and returns its output row.
    async fn step(&mut self, frame: Frame) -> Result<Vec<f32>, GenerateError>;

    /// The scores of the next frame from one output row.
    async fn logits(&mut self, row: &[f32]) -> Result<[Vec<f32>; CODEBOOKS], GenerateError>;
}

/// The CPU reference engine.
pub struct CpuEngine<'a> {
    model: &'a MusicTransformer,
    cache: Cache,
}

impl<'a> CpuEngine<'a> {
    /// An engine that runs `model` on the CPU.
    #[must_use]
    pub fn new(model: &'a MusicTransformer) -> Self {
        Self {
            model,
            cache: model.cache(),
        }
    }
}

impl Engine for CpuEngine<'_> {
    fn model(&self) -> &MusicTransformer {
        self.model
    }

    async fn start(
        &mut self,
        state: Option<&[f32]>,
        frames: &[Frame],
    ) -> Result<Vec<f32>, GenerateError> {
        self.cache = self.model.cache();
        let mut x = self.model.memory_tokens(state)?;
        self.model.embed(&mut x, frames);
        Ok(self.model.run(x, &mut self.cache)?)
    }

    async fn step(&mut self, frame: Frame) -> Result<Vec<f32>, GenerateError> {
        let mut x = Vec::new();
        self.model.embed(&mut x, &[frame]);
        Ok(self.model.run(x, &mut self.cache)?)
    }

    async fn logits(&mut self, row: &[f32]) -> Result<[Vec<f32>; CODEBOOKS], GenerateError> {
        Ok(self.model.logits(row)?)
    }
}

impl MusicTransformer {
    /// [`generate`] on the CPU.
    ///
    /// # Errors
    /// As [`generate`].
    pub async fn generate(
        &self,
        options: GenerateOptions,
        cancel: &AtomicBool,
        on_chunk: impl AsyncFnMut(&[Frame]) -> ControlFlow<()>,
    ) -> Result<(), GenerateError> {
        let mut engine = CpuEngine::new(self);
        generate(&mut engine, options, cancel, on_chunk).await
    }
}

/// Generates a song on `engine` and hands it to `on_chunk` in pieces of
/// `chunk_frames` frames (the last one may be shorter). Returns when the
/// length is reached, `on_chunk` breaks, or `cancel` is set; a chunk cut off
/// by `cancel` is not handed out. `on_chunk` is asynchronous so that a browser
/// can decode or play a chunk before the next one is made.
///
/// # Errors
/// [`GenerateError`] if an option is out of range or a pass fails.
pub async fn generate(
    engine: &mut impl Engine,
    options: GenerateOptions,
    cancel: &AtomicBool,
    on_chunk: impl AsyncFnMut(&[Frame]) -> ControlFlow<()>,
) -> Result<(), GenerateError> {
    if options.seconds > MAX_SECONDS {
        return Err(GenerateError::Option("seconds"));
    }
    if !(MIN_TEMPERATURE..=MAX_TEMPERATURE).contains(&options.temperature) {
        return Err(GenerateError::Option("temperature"));
    }
    if options.top_k > CODEBOOK_SIZE {
        return Err(GenerateError::Option("top_k"));
    }
    // At most 3600 * 150, which fits every usize this builds for.
    let frames = (options.seconds > 0)
        .then(|| usize::try_from(options.seconds * FRAME_RATE).unwrap_or(usize::MAX));
    song(engine, frames, options, cancel, on_chunk).await
}

/// The most positions one chunk holds: the memory tokens, the history, the
/// start token and the new frames.
#[must_use]
pub fn chunk_positions(config: &GeneratorConfig) -> usize {
    config.memory_tokens + max_history(config) + 1 + config.chunk_frames
}

/// The longest history a chunk carries.
#[must_use]
pub fn max_history(config: &GeneratorConfig) -> usize {
    config
        .context_frames
        .saturating_sub(config.chunk_frames + 1)
}

/// [`generate`] with the length in frames, `None` for no end.
async fn song(
    engine: &mut impl Engine,
    mut left: Option<usize>,
    options: GenerateOptions,
    cancel: &AtomicBool,
    mut on_chunk: impl AsyncFnMut(&[Frame]) -> ControlFlow<()>,
) -> Result<(), GenerateError> {
    let config = engine.model().config().clone();
    let (d, memory) = (config.hidden_size, config.memory_tokens);
    let max_history = max_history(&config);
    let mut rng = Rng::seed_from_u64(options.seed);
    let mut history: Vec<Frame> = Vec::new();
    let mut state: Option<Vec<f32>> = None;

    while left != Some(0) {
        let count = left.map_or(config.chunk_frames, |n| n.min(config.chunk_frames));
        let mut frames = history.clone();
        frames.push([BOS; CODEBOOKS]);
        let mut memory_out = engine.start(state.as_deref(), &frames).await?;
        let mut row = memory_out[memory_out.len() - d..].to_vec();
        memory_out.truncate(memory * d);

        let mut chunk = Vec::with_capacity(count);
        let mut frame_outputs = Vec::new();
        for _ in 0..count {
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            let mut frame = [0; CODEBOOKS];
            for (token, logits) in frame.iter_mut().zip(engine.logits(&row).await?) {
                *token = sample(&logits, options.temperature, options.top_k, &mut rng)?;
            }
            chunk.push(frame);
            // The output at the new frame predicts the next one, and the
            // last one still counts towards the memory.
            row = engine.step(frame).await?;
            frame_outputs.extend_from_slice(&row);
        }

        state = Some(next_state(memory_out, &frame_outputs, d)?);
        history.extend_from_slice(&chunk);
        history.drain(..history.len().saturating_sub(max_history));
        left = left.map(|n| n - count);
        if on_chunk(&chunk).await.is_break() {
            break;
        }
    }
    Ok(())
}

/// Draws one token from `logits` at `temperature`, among the `top_k` highest
/// (0: all).
fn sample(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    rng: &mut Rng,
) -> Result<u16, GenerateError> {
    if logits.iter().any(|l| !l.is_finite()) {
        return Err(GenerateError::NotFinite);
    }
    let mut order: Vec<(u16, f32)> = (0..).zip(logits.iter().copied()).collect();
    // Highest first; equal scores keep the order of their ids.
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 {
        order.truncate(top_k);
    }
    let highest = order[0].1;
    for (_, score) in &mut order {
        *score = ((*score - highest) / temperature).exp();
    }
    let total: f32 = order.iter().map(|(_, p)| p).sum();
    let mut draw = rng.next_f32() * total;
    for &(id, p) in &order {
        draw -= p;
        if draw < 0.0 {
            return Ok(id);
        }
    }
    // Rounding can leave a sliver: it belongs to the most likely token.
    Ok(order[0].0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tiny;
    use pollster::block_on;

    const GREEDY: GenerateOptions = GenerateOptions {
        seconds: 0,
        temperature: 1.0,
        top_k: 1,
        seed: 1,
    };

    fn most_likely(model: &MusicTransformer, row: &[f32]) -> Frame {
        model.logits(row).unwrap().map(|scores| {
            let best = (0u16..).zip(scores).max_by(|a, b| a.1.total_cmp(&b.1));
            best.unwrap().0
        })
    }

    #[test]
    fn frame_by_frame_agrees_with_the_whole_chunk_pass() {
        let model = tiny();
        let mut chunks = Vec::new();
        block_on(
            model.generate(GREEDY, &AtomicBool::new(false), async |chunk| {
                chunks.push(chunk.to_vec());
                if chunks.len() < 2 {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            }),
        )
        .unwrap();

        // Context 4 and chunks of 2 leave one frame of history.
        let mut state: Option<Vec<f32>> = None;
        let mut history: Vec<Frame> = Vec::new();
        for chunk in &chunks {
            let mut frames = history.clone();
            frames.push([BOS; CODEBOOKS]);
            frames.extend_from_slice(chunk);
            let start = history.len() + 1;
            let out = model.forward(&frames, state.as_deref(), start).unwrap();
            for (i, frame) in chunk.iter().enumerate() {
                let row = &out.hidden[(start - 1 + i) * 4..][..4];
                assert_eq!(most_likely(&model, row), *frame);
            }
            state = Some(out.state);
            history = chunk[1..].to_vec();
        }
    }

    #[test]
    fn a_fixed_length_ends_with_a_shorter_chunk() {
        let model = tiny();
        let mut lengths = Vec::new();
        let mut engine = CpuEngine::new(&model);
        block_on(song(
            &mut engine,
            Some(3),
            GREEDY,
            &AtomicBool::new(false),
            async |chunk| {
                lengths.push(chunk.len());
                ControlFlow::Continue(())
            },
        ))
        .unwrap();
        assert_eq!(lengths, [2, 1]);
    }

    #[test]
    fn a_cancelled_song_hands_out_nothing_more() {
        let model = tiny();
        let cancel = AtomicBool::new(false);
        let mut chunks = 0;
        block_on(model.generate(GREEDY, &cancel, async |_| {
            chunks += 1;
            cancel.store(true, Ordering::Relaxed);
            ControlFlow::Continue(())
        }))
        .unwrap();
        assert_eq!(chunks, 1);
    }

    #[test]
    fn options_out_of_range_are_refused() {
        let model = tiny();
        let refused = |change: fn(&mut GenerateOptions)| {
            let mut options = GREEDY;
            change(&mut options);
            let run = block_on(model.generate(options, &AtomicBool::new(true), async |_| {
                ControlFlow::Break(())
            }));
            match run {
                Err(GenerateError::Option(what)) => what,
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(refused(|o| o.seconds = 3601), "seconds");
        assert_eq!(refused(|o| o.temperature = 0.01), "temperature");
        assert_eq!(refused(|o| o.temperature = f32::NAN), "temperature");
        assert_eq!(refused(|o| o.top_k = 1025), "top_k");
    }

    #[test]
    fn sampling_follows_the_seed_and_keeps_to_the_top_k() {
        let logits = [0.0, 3.0, 2.9, -1.0];
        let draw = |top_k, seed| {
            let mut rng = Rng::seed_from_u64(seed);
            (0..32)
                .map(|_| sample(&logits, 1.0, top_k, &mut rng).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(2, 7), draw(2, 7));
        assert_ne!(draw(0, 7), draw(0, 8));
        assert!(draw(2, 7).iter().all(|&id| id == 1 || id == 2));
        assert!(draw(1, 7).iter().all(|&id| id == 1));
        let mut rng = Rng::seed_from_u64(0);
        assert_eq!(
            sample(&[f32::NAN], 1.0, 0, &mut rng),
            Err(GenerateError::NotFinite)
        );
    }
}
