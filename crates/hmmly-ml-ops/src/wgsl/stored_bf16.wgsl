// Values stored as bf16, two to a word, the even one in the low half.
const PER_WORD: u32 = 2u;
const BITS: u32 = 16u;
const INFINITE: u32 = 0x7f80u;

fn widened(bits: u32) -> f32 {
    return bitcast<f32>(bits << 16u);
}

// The bits of the value of the format next to `magnitude` towards zero.
fn truncated(magnitude: u32) -> u32 {
    return magnitude >> 16u;
}
