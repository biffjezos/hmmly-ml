//! Training the music Transformer: clipped `AdamW` steps chunk by chunk, with
//! the history and memory of each recording, validation after every epoch,
//! checkpoints, settings that can change while it runs, and resume. It
//! follows fahrstuhlmusik's reference trainer. Reading and splitting the
//! training data is the caller's.

mod backward;
mod cards;
mod checkpoint;
mod cpu;
mod host;
mod step;

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};

use hmmly_ml_ops::{ActivationError, AdamW, LossError, OpError};
use thiserror::Error;

use crate::artifact::{ArtifactError, MusicTransformer};
use crate::config::{CODEBOOK_SIZE, GeneratorConfig};
use crate::generate::max_history;
use crate::model::{BOS, EOS, ForwardError, Frame};

pub use cards::{Cards, Replicated, step_cards};
pub use checkpoint::{load_optimizer, save_optimizer};
pub use cpu::CpuTrainer;
pub use host::{check_chunk, embedding_gradient, resumed, row_weights, targets};
pub use step::{LossScale, batch_weights, counted, update_factor};

/// The largest norm of a step's gradient.
pub const MAX_GRADIENT_NORM: f32 = 1.0;

/// Why training stopped with an error.
#[derive(Debug, Error)]
pub enum TrainError {
    /// An example does not fit the model, or a split is empty.
    #[error("invalid training data: {0}")]
    Data(&'static str),
    /// The loss or a gradient is infinite or not a number.
    #[error("training diverged: the loss or gradient is not finite")]
    Diverged,
    /// The forward pass failed.
    #[error(transparent)]
    Forward(#[from] ForwardError),
    /// A matrix operation failed.
    #[error(transparent)]
    Op(#[from] OpError),
    /// The loss could not be computed.
    #[error("the loss could not be computed: {0:?}")]
    Loss(LossError),
    /// The activation failed.
    #[error(transparent)]
    Activation(#[from] ActivationError),
    /// A model or checkpoint was refused.
    #[error(transparent)]
    Artifact(#[from] ArtifactError),
    /// The caller's event handler failed, or a device did.
    #[error("{0}")]
    Other(String),
}

impl From<LossError> for TrainError {
    fn from(error: LossError) -> Self {
        Self::Loss(error)
    }
}

/// One chunk of one recording.
#[derive(Debug, Clone, PartialEq)]
pub struct Example {
    /// The recording.
    pub item_id: String,
    /// The chunk's place in the recording.
    pub chunk_index: u32,
    /// The start token, then the chunk's frames but the last.
    pub input: Vec<Frame>,
    /// The frame each input should predict.
    pub labels: Vec<Frame>,
    /// Which positions count.
    pub mask: Vec<bool>,
}

/// The settings that may change while a run goes on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Passes over the training data, 1 to 100.
    pub epochs: u32,
    /// 1e-7 to 1e-2.
    pub learning_rate: f32,
    /// Steps between checkpoints, 1 to 100000.
    pub checkpoint_every: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            epochs: 1,
            learning_rate: 1e-4,
            checkpoint_every: 200,
        }
    }
}

impl Settings {
    /// `self` with every value of `requested` that is in range.
    #[must_use]
    pub fn updated(self, requested: Self) -> Self {
        let pick = |ok: bool, new, old| if ok { new } else { old };
        Self {
            epochs: pick(
                (1..=100).contains(&requested.epochs),
                requested.epochs,
                self.epochs,
            ),
            learning_rate: if (1e-7..=1e-2).contains(&requested.learning_rate) {
                requested.learning_rate
            } else {
                self.learning_rate
            },
            checkpoint_every: pick(
                (1..=100_000).contains(&requested.checkpoint_every),
                requested.checkpoint_every,
                self.checkpoint_every,
            ),
        }
    }
}

/// A device that trains one model.
#[expect(
    async_fn_in_trait,
    reason = "a browser's futures are not Send, so the trait does not ask for it"
)]
pub trait TrainEngine {
    /// How many chunks a step is meant to take: one for each device that
    /// computes gradients.
    fn batch(&self) -> usize;

    /// Takes one step on a batch of chunks of different recordings and
    /// returns each chunk's loss and its recording's next state. The step
    /// follows the mean loss over every counted frame of the batch.
    ///
    /// # Errors
    /// [`TrainError`] if the step failed; the weights are then unchanged.
    async fn step_batch(
        &mut self,
        chunks: &[Chunk<'_>],
        learning_rate: f32,
    ) -> Result<Vec<(f32, Vec<f32>)>, TrainError>;

    /// The loss and next state of a chunk, without a step.
    ///
    /// # Errors
    /// [`TrainError`] if the pass failed.
    async fn evaluate(&mut self, chunk: &Chunk<'_>) -> Result<(f32, Vec<f32>), TrainError>;

    /// The model and optimizer as they are now.
    ///
    /// # Errors
    /// [`TrainError`] if they cannot be read from the device.
    async fn snapshot(&mut self) -> Result<(&MusicTransformer, &AdamW), TrainError>;

    /// The number of steps taken, including those before a resume.
    fn steps(&self) -> u64;

    /// The model's configuration.
    fn config(&self) -> GeneratorConfig;
}

/// An example with the history and state of its recording.
#[derive(Debug, Clone)]
pub struct Chunk<'a> {
    /// History frames, then the example's input.
    pub frames: Vec<Frame>,
    /// How many of `frames` are history.
    pub history: usize,
    /// The example.
    pub example: &'a Example,
    /// The state of the recording's previous chunk.
    pub state: Option<Vec<f32>>,
}

/// What a run reports.
#[derive(Debug)]
pub enum Event<'a> {
    /// A step was taken.
    Step {
        /// From 1.
        epoch: u32,
        /// Examples done in this epoch.
        done: usize,
        /// Steps in all.
        step: u64,
        /// The mean training loss of this epoch so far.
        loss: f32,
    },
    /// Time to save: after every `checkpoint_every` steps, after each epoch
    /// and when cancelled.
    Checkpoint {
        /// The model so far.
        model: &'a MusicTransformer,
        /// The optimizer's state for it.
        optimizer: &'a AdamW,
    },
    /// An epoch and its validation are done.
    Validated {
        /// From 1.
        epoch: u32,
        /// The mean validation loss.
        loss: f32,
    },
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RunEnd {
    /// All epochs are done; the last validation loss.
    Completed {
        /// Mean loss over the validation examples.
        validation_loss: f32,
    },
    /// The cancel flag was set.
    Cancelled,
}

/// The data of a run.
#[derive(Debug, Clone, Copy)]
pub struct Data<'a> {
    /// Examples to learn from.
    pub train: &'a [Example],
    /// Examples to measure with.
    pub validation: &'a [Example],
}

/// The scale to decode a model trained on audio whose `EnCodec` segments had
/// these loudness scales: their median, or the default without any.
#[must_use]
pub fn decode_scale(scales: &[f32]) -> f32 {
    let mut scales: Vec<f32> = scales
        .iter()
        .copied()
        .filter(|s| s.is_finite() && *s > 0.0)
        .collect();
    scales.sort_by(f32::total_cmp);
    scales
        .get(scales.len() / 2)
        .copied()
        .unwrap_or(crate::artifact::DEFAULT_DECODE_SCALE)
}

/// The rules every example must meet for `config`'s model: the chunk's
/// length, its tokens and the labels that count.
///
/// # Errors
/// [`TrainError::Data`] naming the rule broken.
pub fn check_example(example: &Example, config: &GeneratorConfig) -> Result<(), TrainError> {
    let length = example.input.len();
    if length < 2 || length > config.chunk_frames + 1 || length > config.context_frames {
        return Err(TrainError::Data("chunk length"));
    }
    if example.labels.len() != length || example.mask.len() != length {
        return Err(TrainError::Data("labels or mask length"));
    }
    if example.input.iter().flatten().any(|&id| id > EOS) || example.input[0] != [BOS; 4] {
        return Err(TrainError::Data("input token"));
    }
    let mut counted = example.labels.iter().zip(&example.mask);
    if counted.any(|(label, &m)| m && label.iter().any(|&id| usize::from(id) >= CODEBOOK_SIZE)) {
        return Err(TrainError::Data("label"));
    }
    Ok(())
}

/// Checks a split and returns it ordered by recording and chunk.
fn ordered<'a>(
    examples: &'a [Example],
    config: &GeneratorConfig,
) -> Result<Vec<&'a Example>, TrainError> {
    if examples.is_empty() {
        return Err(TrainError::Data("a split is empty"));
    }
    for example in examples {
        check_example(example, config)?;
    }
    let mut ordered: Vec<&Example> = examples.iter().collect();
    ordered.sort_by(|a, b| (&a.item_id, a.chunk_index).cmp(&(&b.item_id, b.chunk_index)));
    Ok(ordered)
}

/// The order of a pass in batches: up to `width` recordings run side by side,
/// each giving its next chunk, and a finished one makes room for the next. One
/// wide, it is the recordings one after another.
struct Batches<'a> {
    waiting: std::vec::IntoIter<VecDeque<&'a Example>>,
    open: Vec<VecDeque<&'a Example>>,
    width: usize,
}

impl<'a> Batches<'a> {
    /// `ordered` must be sorted by recording.
    fn new(ordered: &[&'a Example], width: usize) -> Self {
        let waiting: Vec<VecDeque<&Example>> = ordered
            .chunk_by(|a, b| a.item_id == b.item_id)
            .map(|recording| recording.iter().copied().collect())
            .collect();
        Self {
            waiting: waiting.into_iter(),
            open: Vec::new(),
            width: width.max(1),
        }
    }
}

impl<'a> Iterator for Batches<'a> {
    type Item = Vec<&'a Example>;

    fn next(&mut self) -> Option<Self::Item> {
        self.open.retain(|recording| !recording.is_empty());
        let free = self.width - self.open.len();
        self.open.extend(self.waiting.by_ref().take(free));
        let batch: Vec<&Example> = self
            .open
            .iter_mut()
            .filter_map(VecDeque::pop_front)
            .collect();
        (!batch.is_empty()).then_some(batch)
    }
}

/// What each recording carries from chunk to chunk within one pass.
#[derive(Default)]
struct Recordings<'a> {
    carried: HashMap<&'a str, (Vec<Frame>, Option<Vec<f32>>)>,
}

impl<'a> Recordings<'a> {
    fn chunk(&mut self, example: &'a Example) -> Chunk<'a> {
        let (history, state) = self
            .carried
            .remove(example.item_id.as_str())
            .unwrap_or_default();
        let mut frames = history;
        let history = frames.len();
        frames.extend_from_slice(&example.input);
        Chunk {
            frames,
            history,
            example,
            state,
        }
    }

    /// Keeps the latest frames, without the start token, and the state.
    fn keep(&mut self, chunk: Chunk<'a>, state: Vec<f32>, config: &GeneratorConfig) {
        let mut frames = chunk.frames;
        frames.remove(chunk.history);
        let excess = frames.len().saturating_sub(max_history(config));
        frames.drain(..excess);
        self.carried
            .insert(&chunk.example.item_id, (frames, Some(state)));
    }
}

/// Trains until the settings' epochs are done. `settings` is asked before
/// every step; values out of range are ignored. `cancel` is checked before
/// every example. An error from `on_event` stops the run.
///
/// A resumed engine keeps its step count and optimizer state, but epochs are
/// counted from zero again: a run resumed with the same settings does all its
/// epochs once more.
///
/// # Errors
/// [`TrainError`] for data that does not fit, a diverged loss, a failed pass
/// or a failed handler.
pub async fn train(
    engine: &mut impl TrainEngine,
    data: Data<'_>,
    settings: &mut dyn FnMut() -> Settings,
    cancel: &AtomicBool,
    on_event: &mut dyn FnMut(Event<'_>) -> Result<(), String>,
) -> Result<RunEnd, TrainError> {
    let config = engine.config();
    let train = ordered(data.train, &config)?;
    let validation = ordered(data.validation, &config)?;
    let mut current = Settings::default().updated(settings());
    let mut epoch = 0;
    let mut validation_loss = 0.0;
    loop {
        current = current.updated(settings());
        if epoch >= current.epochs {
            return Ok(RunEnd::Completed { validation_loss });
        }
        let mut recordings = Recordings::default();
        let mut total = 0.0;
        let mut done = 0;
        for batch in Batches::new(&train, engine.batch()) {
            if cancel.load(Ordering::Relaxed) {
                if engine.steps() > 0 {
                    save(engine, on_event).await?;
                }
                return Ok(RunEnd::Cancelled);
            }
            current = current.updated(settings());
            let chunks: Vec<Chunk<'_>> = batch.iter().map(|&e| recordings.chunk(e)).collect();
            let outcomes = engine.step_batch(&chunks, current.learning_rate).await?;
            done += chunks.len();
            for (chunk, (loss, state)) in chunks.into_iter().zip(outcomes) {
                recordings.keep(chunk, state, &config);
                total += loss;
            }
            let step = engine.steps();
            if step.is_multiple_of(u64::from(current.checkpoint_every)) {
                save(engine, on_event).await?;
            }
            #[expect(clippy::cast_precision_loss, reason = "a mean for reporting")]
            let loss = total / done as f32;
            on_event(Event::Step {
                epoch: epoch + 1,
                done,
                step,
                loss,
            })
            .map_err(TrainError::Other)?;
        }
        save(engine, on_event).await?;
        // Validation runs through each recording again, from its start.
        let mut recordings = Recordings::default();
        let mut total = 0.0;
        for &example in &validation {
            if cancel.load(Ordering::Relaxed) {
                return Ok(RunEnd::Cancelled);
            }
            let chunk = recordings.chunk(example);
            let (loss, state) = engine.evaluate(&chunk).await?;
            recordings.keep(chunk, state, &config);
            total += loss;
        }
        #[expect(clippy::cast_precision_loss, reason = "a mean for reporting")]
        let mean = total / validation.len() as f32;
        validation_loss = mean;
        epoch += 1;
        on_event(Event::Validated { epoch, loss: mean }).map_err(TrainError::Other)?;
    }
}

async fn save(
    engine: &mut impl TrainEngine,
    on_event: &mut dyn FnMut(Event<'_>) -> Result<(), String>,
) -> Result<(), TrainError> {
    let (model, optimizer) = engine.snapshot().await?;
    on_event(Event::Checkpoint { model, optimizer }).map_err(TrainError::Other)
}

#[cfg(test)]
mod tests;
