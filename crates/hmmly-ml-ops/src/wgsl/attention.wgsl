// Causal attention of the rows [past + first, past + first + count) against
// the caches, as `attention_step`: one pass with a running maximum, so that
// no table of scores is kept. Each row sees itself and the window - 1 rows
// before it. Query head h reads key head h / (heads / kv_heads). With one row
// and past one less than the cached keys, this is a decode step, in whatever
// order a ring holds the keys, since all of them are in the window.
struct Params {
    first: u32,
    count: u32,
    past: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    window: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(8, 4, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let head = id.x;
    if (head >= p.heads || id.y >= p.count) { return; }
    let row = p.first + id.y;
    let width = p.kv_heads * p.head_dim;
    let kv_head = head / (p.heads / p.kv_heads);
    let at = (row * p.heads + head) * p.head_dim;
    let scale = inverseSqrt(f32(p.head_dim));

    var acc: array<f32, MAX_HEAD_DIM>;
    for (var d = 0u; d < p.head_dim; d++) {
        acc[d] = 0.0;
    }
    var high = -3.0e38;
    var total = 0.0;
    let newest = p.past + row;
    for (var s = newest + 1u - min(p.window, newest + 1u); s <= newest; s++) {
        let other = s * width + kv_head * p.head_dim;
        var score = 0.0;
        for (var d = 0u; d < p.head_dim; d++) {
            score += q[at + d] * keys[other + d];
        }
        score *= scale;
        let next = max(high, score);
        let rescale = exp(high - next);
        let weight = exp(score - next);
        total = total * rescale + weight;
        for (var d = 0u; d < p.head_dim; d++) {
            acc[d] = acc[d] * rescale + weight * values[other + d];
        }
        high = next;
    }
    for (var d = 0u; d < p.head_dim; d++) {
        out[at + d] = acc[d] / total;
    }
}
