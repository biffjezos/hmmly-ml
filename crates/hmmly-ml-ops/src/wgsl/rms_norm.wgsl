// y[row] = x[row] / sqrt(mean(x[row]^2) + eps) * gain, as `rmsnorm_fwd`.
struct Params {
    first: u32,
    count: u32,
    dim: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gain: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let start = (p.first + id.x) * p.dim;
    var sum = 0.0;
    for (var i = 0u; i < p.dim; i++) {
        sum += x[start + i] * x[start + i];
    }
    let scale = inverseSqrt(sum / f32(p.dim) + p.eps);
    for (var i = 0u; i < p.dim; i++) {
        y[start + i] = x[start + i] * scale * stored(gain[i / PER_WORD], i);
    }
}
