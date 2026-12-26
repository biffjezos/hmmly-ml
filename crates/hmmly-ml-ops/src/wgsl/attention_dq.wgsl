// With p the weights of causal self-attention and
// ds = p * (values . d_out - out . d_out) * scale, the gradient at the
// queries is ds keys, as `attention_bwd`. No table of weights is kept: a
// first pass finds each row's highest score and the sum of the exponentials.
struct Params {
    first: u32,
    count: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    window: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read> out: array<f32>;
@group(0) @binding(5) var<storage, read> d_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> stats: array<f32>;
@group(0) @binding(7) var<storage, read_write> dq: array<f32>;

@compute @workgroup_size(8, 4, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let head = id.x;
    if (head >= p.heads || id.y >= p.count) { return; }
    let row = p.first + id.y;
    let width = p.heads * p.head_dim;
    let at = row * width + head * p.head_dim;
    let scale = inverseSqrt(f32(p.head_dim));
    let key_width = p.kv_heads * p.head_dim;
    let kv_head = head / (p.heads / p.kv_heads);
    let lowest = row + 1u - min(p.window, row + 1u);

    var high = -3.0e38;
    var total = 0.0;
    for (var s = lowest; s <= row; s++) {
        let other = s * key_width + kv_head * p.head_dim;
        var score = 0.0;
        for (var d = 0u; d < p.head_dim; d++) {
            score += q[at + d] * keys[other + d];
        }
        score *= scale;
        let next = max(high, score);
        total = total * exp(high - next) + exp(score - next);
        high = next;
    }

    var centre = 0.0;
    var acc: array<f32, MAX_HEAD_DIM>;
    for (var d = 0u; d < p.head_dim; d++) {
        centre += out[at + d] * d_out[at + d];
        acc[d] = 0.0;
    }
    for (var s = lowest; s <= row; s++) {
        let other = s * key_width + kv_head * p.head_dim;
        var score = 0.0;
        var pull = 0.0;
        for (var d = 0u; d < p.head_dim; d++) {
            score += q[at + d] * keys[other + d];
            pull += values[other + d] * d_out[at + d];
        }
        let weight = exp(score * scale - high) / total;
        let ds = weight * (pull - centre) * scale;
        for (var d = 0u; d < p.head_dim; d++) {
            acc[d] += ds * keys[other + d];
        }
    }
    let stat = (row * p.heads + head) * 3u;
    stats[stat] = high;
    stats[stat + 1u] = total;
    stats[stat + 2u] = centre;
    for (var d = 0u; d < p.head_dim; d++) {
        dq[at + d] = acc[d];
    }
}
