// Partial sums of the squares of x, for the host to add up.
struct Params {
    blocks: u32,
    stretch: u32,
    len: u32,
    offset: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> partial: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.blocks) { return; }
    let start = id.x * p.stretch;
    let end = min(start + p.stretch, p.len);
    var sum = 0.0;
    for (var i = start; i < end; i++) {
        sum += x[i] * x[i];
    }
    partial[p.offset + id.x] = sum;
}
