// out = silu(gate) * up, as `Activation::SwiGlu`.
struct Params {
    first: u32,
    count: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let i = p.first + id.x;
    // Past 80 the quotient is zero in f32 and the exponential overflows.
    out[i] = gate[i] / (1.0 + exp(min(-gate[i], 80.0))) * up[i];
}
