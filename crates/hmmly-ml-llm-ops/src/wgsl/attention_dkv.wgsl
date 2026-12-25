// The gradients at the keys, ds^T q, and at the values, p^T d_out, gathered
// from every query row that sees the key row, with the figures
// `attention_dq.wgsl` left in `stats`.
struct Params {
    first: u32,
    count: u32,
    rows: u32,
    heads: u32,
    head_dim: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read> d_out: array<f32>;
@group(0) @binding(5) var<storage, read> stats: array<f32>;
@group(0) @binding(6) var<storage, read_write> dk: array<f32>;
@group(0) @binding(7) var<storage, read_write> dv: array<f32>;

const MAX_HEAD_DIM: u32 = 256u;

@compute @workgroup_size(8, 4, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let head = id.x;
    if (head >= p.heads || id.y >= p.count) { return; }
    let row = p.first + id.y;
    let width = p.heads * p.head_dim;
    let at = row * width + head * p.head_dim;
    let scale = inverseSqrt(f32(p.head_dim));

    var key_sum: array<f32, MAX_HEAD_DIM>;
    var value_sum: array<f32, MAX_HEAD_DIM>;
    for (var d = 0u; d < p.head_dim; d++) {
        key_sum[d] = 0.0;
        value_sum[d] = 0.0;
    }
    for (var t = row; t < p.rows; t++) {
        let other = t * width + head * p.head_dim;
        let stat = (t * p.heads + head) * 3u;
        var score = 0.0;
        var pull = 0.0;
        for (var d = 0u; d < p.head_dim; d++) {
            score += q[other + d] * keys[at + d];
            pull += values[at + d] * d_out[other + d];
        }
        let weight = exp(score * scale - stats[stat]) / stats[stat + 1u];
        let ds = weight * (pull - stats[stat + 2u]) * scale;
        for (var d = 0u; d < p.head_dim; d++) {
            key_sum[d] += ds * q[other + d];
            value_sum[d] += weight * d_out[other + d];
        }
    }
    for (var d = 0u; d < p.head_dim; d++) {
        dk[at + d] = key_sum[d];
        dv[at + d] = value_sum[d];
    }
}
