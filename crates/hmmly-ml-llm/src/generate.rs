//! Writing text token by token.
//!
//! A [`Decoder`] holds a model that has read some tokens and gives the logits
//! of the next one; [`CpuDecoder`] is the reference, a GPU backend another.
//! One that reads synchronously is also [`Advance`].
//! [`Generation`] samples from any of them, turns the tokens into text and
//! decides when to stop.

mod decoder;
mod error;
mod length;
#[cfg(test)]
mod tests;
mod text;

use std::sync::Arc;

use hmmly_ml_ops::{PseudoRandom, SampleFilter, sample};
use hmmly_tokenizer::{EOS, Tokenizer};

pub use decoder::{Advance, CpuDecoder, Decoder, prompt_window, restart_window};
pub use error::GenerateError;
pub use length::LengthGuard;
pub use text::take_complete_chars;

/// How a token is picked.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    /// The cuts and the temperature.
    pub filter: SampleFilter,
    /// Divides the logit of a recent token (multiplies a negative one), once
    /// for every time it is in the window; 1 for none. The cheap defence
    /// against a small model repeating itself.
    pub repetition_penalty: f32,
    /// How many tokens back the penalty looks.
    pub repetition_window: usize,
    /// The same seed draws the same text.
    pub seed: u64,
    /// One flag per id of the tokens the model may write; `None` for all. The
    /// end of text is always allowed. A vocabulary holds every byte, a corpus
    /// uses few of them, and an early model still draws the rest.
    pub allowed: Option<Arc<[bool]>>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            filter: SampleFilter {
                temperature: 0.9,
                top_k: 40,
                min_p: 0.0,
                top_p: 0.95,
            },
            repetition_penalty: 1.1,
            repetition_window: 128,
            seed: 0,
            allowed: None,
        }
    }
}

impl Sampling {
    /// The highest logit every time, with no penalty.
    #[must_use]
    pub fn greedy() -> Self {
        Self {
            filter: SampleFilter {
                temperature: 0.0,
                ..SampleFilter::default()
            },
            repetition_penalty: 1.0,
            ..Self::default()
        }
    }

    /// Picks the next token from `logits`, after the tokens `recent`.
    ///
    /// # Errors
    /// Bad settings, or logits without a distribution.
    pub fn pick(
        &self,
        logits: &[f32],
        recent: &[u32],
        rng: &mut PseudoRandom,
    ) -> Result<u32, GenerateError> {
        let penalty = self.repetition_penalty;
        if !(penalty.is_finite() && penalty > 0.0) {
            return Err(GenerateError::Penalty);
        }
        let mut work = logits.to_vec();
        if let Some(allowed) = self.allowed.as_deref() {
            for (id, logit) in work.iter_mut().enumerate() {
                if id != EOS as usize && !allowed.get(id).copied().unwrap_or(true) {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
        let start = recent.len().saturating_sub(self.repetition_window);
        for &id in &recent[start..] {
            if let Some(logit) = work.get_mut(id as usize) {
                // Both move it down.
                *logit = if *logit > 0.0 {
                    *logit / penalty
                } else {
                    *logit * penalty
                };
            }
        }
        let index = sample(&work, &self.filter, rng)?;
        u32::try_from(index).map_err(|_| GenerateError::Vocabulary)
    }
}

/// When a text ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Limits {
    /// A hard ceiling of tokens; `None` for the budget of
    /// [`LengthGuard::token_budget`].
    pub max_tokens: Option<usize>,
    /// Stops at the first sentence end from this many words on.
    pub target_words: Option<usize>,
}

/// What ended a generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model wrote the end-of-text token.
    EndOfText,
    /// The token ceiling.
    Budget,
    /// The word target.
    Length,
    /// The caller stopped it.
    Caller,
}

/// What [`Generation::pick`] chose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pick {
    /// A token for the decoder to read, then [`Generation::accept`].
    Token(u32),
    /// The text has ended: what was still pending, and why.
    End(String, StopReason),
}

/// One text being written. A host that must yield between tokens calls
/// [`Generation::step`]; others call [`Generation::run`]. With a decoder that
/// reads asynchronously: [`Generation::pick`], advance
/// [`Generation::decoder_mut`], [`Generation::accept`].
pub struct Generation<'a, D> {
    decoder: D,
    tokenizer: &'a Tokenizer,
    sampling: Sampling,
    rng: PseudoRandom,
    max_tokens: usize,
    guard: LengthGuard,
    tokens: Vec<u32>,
    text: String,
    /// The bytes of a character the last token did not finish.
    pending: Vec<u8>,
    stopped: Option<StopReason>,
}

impl<'a, D: Decoder> Generation<'a, D> {
    /// Goes on from what `decoder` has read.
    ///
    /// # Errors
    /// [`GenerateError`] for a tokenizer of another vocabulary than the
    /// decoder's, or bad sampling settings.
    pub fn new(
        decoder: D,
        tokenizer: &'a Tokenizer,
        sampling: Sampling,
        limits: Limits,
    ) -> Result<Self, GenerateError> {
        if decoder.logits().len() != tokenizer.vocab_size() {
            return Err(GenerateError::Vocabulary);
        }
        sampling.filter.check()?;
        let guard = LengthGuard::new(limits.target_words);
        Ok(Self {
            rng: PseudoRandom::seed_from_u64(sampling.seed),
            max_tokens: limits.max_tokens.unwrap_or_else(|| guard.token_budget()),
            decoder,
            tokenizer,
            sampling,
            guard,
            tokens: Vec::new(),
            text: String::new(),
            pending: Vec::new(),
            stopped: None,
        })
    }

    /// Chooses the next token, without reading it.
    ///
    /// # Errors
    /// Logits without a distribution.
    pub fn pick(&mut self) -> Result<Pick, GenerateError> {
        if let Some(reason) = self.stopped {
            return Ok(Pick::End(String::new(), reason));
        }
        if self.tokens.len() >= self.max_tokens {
            return Ok(self.finish(StopReason::Budget));
        }
        let token =
            self.sampling
                .pick(self.decoder.logits(), self.decoder.tokens(), &mut self.rng)?;
        if token == EOS {
            return Ok(self.finish(StopReason::EndOfText));
        }
        Ok(Pick::Token(token))
    }

    /// The decoder, to read the picked token with.
    pub fn decoder_mut(&mut self) -> &mut D {
        &mut self.decoder
    }

    /// Writes the picked `token`, which the decoder has read. Returns as
    /// [`Generation::step`].
    ///
    /// # Errors
    /// A token outside the vocabulary.
    pub fn accept(&mut self, token: u32) -> Result<(String, Option<StopReason>), GenerateError> {
        let bytes = self
            .tokenizer
            .piece(token)
            .ok_or(GenerateError::Vocabulary)?;
        self.tokens.push(token);
        self.pending.extend_from_slice(bytes);
        let piece = take_complete_chars(&mut self.pending);
        if !self.guard.observe(&piece) {
            return Ok(self.end(piece, StopReason::Length));
        }
        self.text.push_str(&piece);
        Ok((piece, None))
    }

    fn finish(&mut self, reason: StopReason) -> Pick {
        let (rest, _) = self.end(String::new(), reason);
        Pick::End(rest, reason)
    }

    /// Stops the generation, and returns the text that was still pending.
    pub fn cancel(&mut self) -> String {
        if self.stopped.is_some() {
            return String::new();
        }
        self.end(String::new(), StopReason::Caller).0
    }

    /// The text written so far, without the prompt.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The tokens written so far.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The words written so far.
    #[must_use]
    pub fn words(&self) -> usize {
        self.guard.words()
    }

    /// Ends the text: `piece`, then what no token finished.
    fn end(&mut self, mut piece: String, reason: StopReason) -> (String, Option<StopReason>) {
        if !self.pending.is_empty() {
            let rest = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear();
            self.guard.observe(&rest);
            piece.push_str(&rest);
        }
        self.text.push_str(&piece);
        self.stopped = Some(reason);
        (piece, self.stopped)
    }
}

impl<D: Advance> Generation<'_, D> {
    /// Writes one token. Returns the text it completed and, once the
    /// generation has ended, why; further calls return that and no text.
    ///
    /// # Errors
    /// A token the model or the vocabulary refuses.
    pub fn step(&mut self) -> Result<(String, Option<StopReason>), GenerateError> {
        match self.pick()? {
            Pick::End(rest, reason) => Ok((rest, Some(reason))),
            Pick::Token(token) => {
                self.decoder.advance(token)?;
                self.accept(token)
            }
        }
    }

    /// Writes until the text ends. `on_piece` gets each new piece and the
    /// words so far; `false` stops.
    ///
    /// # Errors
    /// As [`Generation::step`].
    pub fn run(
        &mut self,
        mut on_piece: impl FnMut(&str, usize) -> bool,
    ) -> Result<StopReason, GenerateError> {
        loop {
            let (piece, stopped) = self.step()?;
            if let Some(reason) = stopped {
                if !piece.is_empty() {
                    on_piece(&piece, self.words());
                }
                return Ok(reason);
            }
            if !on_piece(&piece, self.words()) {
                let rest = self.cancel();
                if !rest.is_empty() {
                    on_piece(&rest, self.words());
                }
                return Ok(StopReason::Caller);
            }
        }
    }
}
