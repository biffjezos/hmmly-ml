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

/// The CPU decoder, with cached keys and values.
///
/// A cached key carries the rotation of its position, so a full context cannot
/// slide: the cache is rebuilt from the newest half of the text, one prefill
/// per half context, and every position stays in the trained range.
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
        let start = prompt.len().saturating_sub(config.context_len);
        let tokens = if prompt.is_empty() {
            &[BOS][..]
        } else {
            &prompt[start..]
        };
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
        if self.cache.position() >= self.config.context_len {
            let tokens = self.cache.tokens();
            let keep = (self.config.context_len / 2).max(1);
            let newest = &tokens[tokens.len().saturating_sub(keep)..];
            let layout = self.cache.layout().clone();
            (self.logits, self.cache) = prefill(self.weights, self.config, newest, &layout)?;
        }
        self.logits = decode_step(self.weights, self.config, &mut self.cache, token)?;
        Ok(())
    }
}
