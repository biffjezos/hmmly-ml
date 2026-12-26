// The gate of GeGLU, the tanh approximation of GELU, and its slope.
const SCALE: f32 = 0.7978846;
const CUBIC: f32 = 0.044715;

fn gate_value(x: f32) -> f32 {
    return 0.5 * x * (1.0 + tanh(SCALE * (x + CUBIC * x * x * x)));
}

fn gate_slope(x: f32) -> f32 {
    let t = tanh(SCALE * (x + CUBIC * x * x * x));
    let inner = SCALE * (1.0 + 3.0 * CUBIC * x * x);
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * inner;
}
