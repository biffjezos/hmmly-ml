//! Splitting text into chunks that no token may span.

/// Longest word chunk, in bytes, leading space included. A longer run of
/// letters is split every `MAX_WORD_BYTES` bytes, which bounds the work of
/// encoding any one chunk (it is quadratic in the chunk length).
pub const MAX_WORD_BYTES: usize = 128;

/// Split `text` into chunks; learned tokens never cross a chunk boundary.
///
/// Without this, BPE happily learns one token for `". He said"`, which wastes
/// vocabulary on phrases that appear in one context only. The chunks are "a
/// word with at most one leading space (at most `MAX_WORD_BYTES` bytes)", "a run of at most three digits", "a
/// run of whitespace (at most 32 bytes)" and "a run of at most eight
/// punctuation or non-ASCII characters".
///
/// Whitespace runs are their own chunk instead of being trimmed: plain-text
/// screenplays use indentation as the only signal separating scene headings,
/// character cues, dialogue and action, so `"\n\n          "` becoming one
/// token is how a model learns what a character cue looks like.
///
/// The chunks cover the input exactly and a boundary never falls inside a
/// multi-byte character.
#[must_use]
pub fn pretokenize(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut chunks = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        let b = bytes[i];
        let word_stop = (start + MAX_WORD_BYTES).min(bytes.len());
        if b == b' ' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic() {
            i += 1;
            while i < word_stop && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
        } else if b.is_ascii_alphabetic() {
            while i < word_stop && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
        } else if b.is_ascii_digit() {
            let stop = (i + 3).min(bytes.len());
            while i < stop && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else if b.is_ascii_whitespace() {
            let stop = (i + 32).min(bytes.len());
            while i < stop && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
        } else {
            // Punctuation and all non-ASCII text, stepped by whole characters.
            let mut chars = 0;
            while i < bytes.len()
                && chars < 8
                && !bytes[i].is_ascii_alphanumeric()
                && !bytes[i].is_ascii_whitespace()
            {
                i += text[i..].chars().next().map_or(1, char::len_utf8);
                chars += 1;
            }
        }
        chunks.push(&text[start..i]);
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::{MAX_WORD_BYTES, pretokenize};

    #[test]
    fn keeps_indentation_as_its_own_chunk() {
        let chunks = pretokenize("ACTION\n\n     SOCRATES\n");
        assert!(chunks.contains(&"\n\n     "), "{chunks:?}");
        assert!(chunks.contains(&"SOCRATES"), "{chunks:?}");
    }

    #[test]
    fn attaches_one_leading_space_to_a_word() {
        assert_eq!(pretokenize("the cave"), vec!["the", " cave"]);
    }

    #[test]
    fn covers_the_input_exactly() {
        let s = "INT. CAVE - DAY\n\n  He said: \"42 shadows\", then left.\u{1f980}\n";
        assert_eq!(pretokenize(s).concat(), s);
        assert!(pretokenize("").is_empty());
    }

    #[test]
    fn a_long_letter_run_is_split_into_bounded_chunks() {
        let run = "a".repeat(if cfg!(miri) { 1_000 } else { 100_000 });
        let chunks = pretokenize(&run);
        assert_eq!(chunks.concat(), run);
        assert!(chunks.iter().all(|c| c.len() <= MAX_WORD_BYTES));
        assert_eq!(chunks[0].len(), MAX_WORD_BYTES);
        // The leading space counts towards the limit.
        let spaced = format!(" {}", "b".repeat(300));
        let chunks = pretokenize(&spaced);
        assert_eq!(chunks.concat(), spaced);
        assert_eq!(chunks[0].len(), MAX_WORD_BYTES);
        assert!(chunks.iter().all(|c| c.len() <= MAX_WORD_BYTES));
    }

    #[test]
    fn long_runs_are_capped_and_never_split_a_character() {
        let digits = "1234567";
        assert_eq!(pretokenize(digits), vec!["123", "456", "7"]);
        let crabs = "\u{1f980}".repeat(20);
        let chunks = pretokenize(&crabs);
        assert_eq!(chunks.concat(), crabs);
        assert!(chunks.iter().all(|c| c.chars().count() <= 8));
    }
}
