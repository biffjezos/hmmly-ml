// Rotates the pairs (2k, 2k + 1) of each head, as `rope_apply_at`. The
// cosines and sines come from the host, so that they are the reference's and
// not the device's, whose precision WGSL leaves open.
struct Params {
    first: u32,
    count: u32,
    heads: u32,
    head_dim: u32,
    pos0: u32,
    inverse: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> turns: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let head = id.x;
    if (head >= p.heads || id.y >= p.count) { return; }
    let row = p.first + id.y;
    let half = p.head_dim / 2u;
    let base = (row * p.heads + head) * p.head_dim;
    let turn = (p.pos0 + row) * half;
    var sign = 1.0;
    if (p.inverse == 1u) {
        sign = -1.0;
    }
    for (var k = 0u; k < half; k++) {
        let c = turns[(turn + k) * 2u];
        let s = turns[(turn + k) * 2u + 1u] * sign;
        let a = x[base + 2u * k];
        let b = x[base + 2u * k + 1u];
        x[base + 2u * k] = a * c - b * s;
        x[base + 2u * k + 1u] = a * s + b * c;
    }
}
