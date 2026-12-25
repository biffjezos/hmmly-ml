// Values stored as fp16, two to a word, the even one in the low half. Core
// WGSL: no `SHADER_F16` is needed.
const PER_WORD: u32 = 2u;
const BITS: u32 = 16u;
const INFINITE: u32 = 0x7c00u;

fn widened(bits: u32) -> f32 {
    return unpack2x16float(bits).x;
}

// The bits of the value of the format next to `magnitude` towards zero.
// An infinity stays one and no number stays none, as in `round_stochastic`.
fn truncated(magnitude: u32) -> u32 {
    if (magnitude > 0x7f800000u) {
        return INFINITE | 0x200u;
    }
    if (magnitude == 0x7f800000u) {
        return INFINITE;
    }
    if (magnitude >= 0x47800000u) {
        return INFINITE - 1u;
    }
    if (magnitude >= 0x38800000u) {
        return (magnitude - (112u << 23u)) >> 13u;
    }
    return u32(bitcast<f32>(magnitude) * 16777216.0);
}
