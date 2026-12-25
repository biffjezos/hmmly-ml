// As `rmsnorm_bwd`; the gain's gradient is the sum of `per_row` over rows.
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
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> gain: array<u32>;
@group(0) @binding(4) var<storage, read_write> dx: array<f32>;
@group(0) @binding(5) var<storage, read_write> per_row: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let start = (p.first + id.x) * p.dim;
    var square = 0.0;
    var dot = 0.0;
    for (var i = 0u; i < p.dim; i++) {
        square += x[start + i] * x[start + i];
        dot += dy[start + i] * stored(gain[i / PER_WORD], i) * x[start + i];
    }
    let n = inverseSqrt(square / f32(p.dim) + p.eps);
    let back = n * n * n / f32(p.dim) * dot;
    for (var i = 0u; i < p.dim; i++) {
        dx[start + i] = n * stored(gain[i / PER_WORD], i) * dy[start + i] - back * x[start + i];
        per_row[start + i] = dy[start + i] * x[start + i] * n;
    }
}
