// The gradients of out = silu(gate) * up at gate and up.
struct Params {
    first: u32,
    count: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read> up: array<f32>;
@group(0) @binding(4) var<storage, read_write> d_gate: array<f32>;
@group(0) @binding(5) var<storage, read_write> d_up: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let i = p.first + id.x;
    let x = gate[i];
    // As in the forward kernel, the exponential must not overflow.
    let s = 1.0 / (1.0 + exp(min(-x, 80.0)));
    d_gate[i] = dy[i] * up[i] * (s + x * s * (1.0 - s));
    d_up[i] = dy[i] * x * s;
}
