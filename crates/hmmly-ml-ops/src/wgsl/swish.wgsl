// The gate of SwiGLU and its slope.
// Past 80 the quotient is zero in f32 and the exponential overflows.
fn gate_value(x: f32) -> f32 {
    return x / (1.0 + exp(min(-x, 80.0)));
}

fn gate_slope(x: f32) -> f32 {
    let s = 1.0 / (1.0 + exp(min(-x, 80.0)));
    return s + x * s * (1.0 - s);
}
