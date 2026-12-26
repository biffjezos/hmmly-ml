//! Text from bytes that arrive token by token: a character can span several.

/// Takes the complete characters off the front of `bytes`, leaving an
/// unfinished one for the next token. Invalid bytes become U+FFFD as
/// [`String::from_utf8_lossy`] does, so the pieces add up to the text of all
/// bytes at once.
pub fn take_complete_chars(bytes: &mut Vec<u8>) -> String {
    let mut out = String::new();
    let mut taken = 0;
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
        taken += chunk.valid().len();
        let invalid = chunk.invalid();
        if invalid.is_empty() {
            continue;
        }
        // At the very end it may only be unfinished.
        let at_end = taken + invalid.len() == bytes.len();
        if at_end && std::str::from_utf8(invalid).is_err_and(|e| e.error_len().is_none()) {
            break;
        }
        out.push(char::REPLACEMENT_CHARACTER);
        taken += invalid.len();
    }
    bytes.drain(..taken);
    out
}
