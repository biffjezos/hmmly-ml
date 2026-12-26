//! A model reading tokens one by one.

use hmmly_tokenizer::BOS;

use crate::config::ModelConfig;
use crate::model::{GenCache, ModelError, ModelWeights, decode_step, prefill};

/// A model that has read some tokens.
pub trait Decoder {
    /// The logits of the next token, one per id of the vocabulary.
    fn logits(&self) -> &[f32];

    /// The tokens in the context.
    fn tokens(&self) -> &[u32];
}

/// A [`Decoder`] that reads a token without waiting.
pub trait Advance: Decoder {
    /// Reads one more token.
    ///
    /// # Errors
    /// [`ModelError`] for a token the model refuses.
    fn advance(&mut self, token: u32) -> Result<(), ModelError>;
}

/// What a decoder reads of `prompt` first: its newest `context_len` tokens,
/// or the start-of-text token if it is empty.
#[must_use]
pub fn prompt_window(prompt: &[u32], context_len: usize) -> &[u32] {
    if prompt.is_empty() {
        &[BOS]
    } else {
        &prompt[prompt.len().saturating_sub(context_len)..]
    }
}

/// What a decoder whose context is full reads again before its next token:
/// the newest half of `tokens`. `None` while there is room.
///
/// A cached key carries the rotation of its position, so a full context cannot
/// slide: the cache is rebuilt, once per half context, and every position
/// stays in the trained range.
#[must_use]
pub fn restart_window(tokens: &[u32], context_len: usize) -> Option<&[u32]> {
    (tokens.len() >= context_len).then(|| {
        let keep = (context_len / 2).max(1);
        &tokens[tokens.len().saturating_sub(keep)..]
    })
}

/// The CPU decoder, with cached keys and values.
///
/// A full context starts again as [`restart_window`] says.
pub struct CpuDecoder<'a> {
    weights: &'a ModelWeights,
    config: &'a ModelConfig,
    cache: GenCache,
    logits: Vec<f32>,
}

impl<'a> CpuDecoder<'a> {
    /// Reads `prompt`: its last `context_len` tokens, or the start-of-text
    /// token if it is empty. `core_loops` is the depth of a recurrent core
    /// for this whole text, `None` for its maximum.
    ///
    /// # Errors
    /// As [`prefill`].
    pub fn new(
        weights: &'a ModelWeights,
        config: &'a ModelConfig,
        prompt: &[u32],
        core_loops: Option<usize>,
    ) -> Result<Self, ModelError> {
        config.validate()?;
        let tokens = prompt_window(prompt, config.context_len);
        let layout = config.layer_layout(core_loops);
        let (logits, cache) = prefill(weights, config, tokens, &layout)?;
        Ok(Self {
            weights,
            config,
            cache,
            logits,
        })
    }
}

impl Decoder for CpuDecoder<'_> {
    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn tokens(&self) -> &[u32] {
        self.cache.tokens()
    }
}

impl Advance for CpuDecoder<'_> {
    fn advance(&mut self, token: u32) -> Result<(), ModelError> {
        if let Some(newest) = restart_window(self.cache.tokens(), self.config.context_len) {
            let layout = self.cache.layout().clone();
            (self.logits, self.cache) = prefill(self.weights, self.config, newest, &layout)?;
        }
        self.logits = decode_step(self.weights, self.config, &mut self.cache, token)?;
        Ok(())
    }
}
