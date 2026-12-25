// Values stored as f32, one to a word.
const PER_WORD: u32 = 1u;
const BITS: u32 = 0u;

// Element `at` of a buffer, given the word that holds it.
fn stored(word: u32, at: u32) -> f32 {
    return bitcast<f32>(word);
}

fn rounded(value: f32, unit: f32) -> u32 {
    return bitcast<u32>(value);
}
