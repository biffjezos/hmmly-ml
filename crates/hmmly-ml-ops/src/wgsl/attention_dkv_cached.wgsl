// ATTENTION_DKV with the weights ATTENTION_CACHED kept and the `d_scores`
// ATTENTION_DQ_CACHED left for every row. A workgroup owns a (key head, key
// row): each invocation owns features of it and gathers them from every query
// row whose window holds the key row.
struct Params {
    first: u32,
    count: u32,
    rows: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    window: u32,
    band: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> table: array<f32>;
@group(0) @binding(3) var<storage, read> d_scores: array<f32>;
@group(0) @binding(4) var<storage, read> d_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> dk: array<f32>;
@group(0) @binding(6) var<storage, read_write> dv: array<f32>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let kv_head = wid.x;
    if (kv_head >= p.kv_heads || wid.y >= p.count) { return; }
    let row = p.first + wid.y;
    let group = p.heads / p.kv_heads;
    let width = p.heads * p.head_dim;
    let at = (row * p.kv_heads + kv_head) * p.head_dim;
    let end = min(p.rows, row + min(p.window, p.rows));

    for (var d = lid.x; d < p.head_dim; d += 64u) {
        var key_sum = 0.0;
        var value_sum = 0.0;
        for (var head = kv_head * group; head < (kv_head + 1u) * group; head++) {
            for (var t = row; t < end; t++) {
                let lowest = t + 1u - min(p.window, t + 1u);
                let entry = (t * p.heads + head) * p.band + row - lowest;
                let other = t * width + head * p.head_dim + d;
                key_sum += d_scores[entry] * q[other];
                value_sum += table[entry] * d_out[other];
            }
        }
        dk[at + d] = key_sum;
        dv[at + d] = value_sum;
    }
}
