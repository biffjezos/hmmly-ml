// What the half formats share: reading an element and rounding one as
// `round_stochastic` does, to one of its two neighbours, the farther from zero
// with the probability that keeps the expected value.

// Element `at` of a buffer, given the word that holds it.
fn stored(word: u32, at: u32) -> f32 {
    return widened((word >> (BITS * (at % PER_WORD))) & 0xffffu);
}

fn rounded(value: f32, unit: f32) -> u32 {
    let raw = bitcast<u32>(value);
    let sign = (raw >> 16u) & 0x8000u;
    var bits = truncated(raw & 0x7fffffffu);
    let near = widened(bits);
    if (bits + 1u < INFINITE && unit < (abs(value) - near) / (widened(bits + 1u) - near)) {
        bits += 1u;
    }
    return bits | sign;
}
