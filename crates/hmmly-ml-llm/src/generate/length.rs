//! When a text has reached the length asked for.

/// Words asked for when no target is given, for the token budget.
const DEFAULT_WORDS: usize = 600;

/// Counts the words of a text as it arrives, and says when to stop: from the
/// target on at the next sentence or paragraph end, so the text ends on a
/// finished sentence, and in any case 40 % over it.
#[derive(Debug, Clone, Default)]
pub struct LengthGuard {
    target: Option<usize>,
    words: usize,
    /// The last piece ended inside a word.
    in_word: bool,
}

impl LengthGuard {
    /// A guard for `target` words; `None` only counts.
    #[must_use]
    pub fn new(target: Option<usize>) -> Self {
        Self {
            target,
            ..Self::default()
        }
    }

    /// Tokens enough to reach the target and find an end, from 32 to 8192:
    /// about 1.6 tokens a word, and 1.6 times that.
    #[must_use]
    pub fn token_budget(&self) -> usize {
        let words = self.target.unwrap_or(DEFAULT_WORDS);
        (words.saturating_mul(64) / 25).clamp(32, 8192)
    }

    /// Takes the next piece. `false` when the text should stop.
    pub fn observe(&mut self, piece: &str) -> bool {
        if piece.is_empty() {
            return true;
        }
        let mut words = piece.split_whitespace().count();
        // The first run finishes the previous word.
        if self.in_word && !piece.starts_with(char::is_whitespace) {
            words = words.saturating_sub(1);
        }
        self.words += words;
        self.in_word = !piece.ends_with(char::is_whitespace);
        let Some(target) = self.target else {
            return true;
        };
        let at_end = piece.trim_end().ends_with(['.', '!', '?', '"']) || piece.contains("\n\n");
        !(self.words >= target && at_end) && self.words < target.saturating_mul(7) / 5
    }

    /// Words so far.
    #[must_use]
    pub fn words(&self) -> usize {
        self.words
    }
}
