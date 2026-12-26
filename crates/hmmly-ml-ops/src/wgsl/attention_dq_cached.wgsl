// ATTENTION_DQ with the weights ATTENTION_CACHED kept: leaves
// ds = p * (values . d_out - out . d_out) * scale in `d_scores`, shaped as the
// table, and ds keys in `dq`. A workgroup owns a (head, row).
struct Params {
    first: u32,
    count: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    window: u32,
    band: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read> table: array<f32>;
@group(0) @binding(4) var<storage, read> d_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> d_scores: array<f32>;
@group(0) @binding(6) var<storage, read_write> dq: array<f32>;

const CHUNK: u32 = 256u;
const OWNED: u32 = (MAX_HEAD_DIM + LANES - 1u) / LANES;

var<workgroup> gradient: array<f32, MAX_HEAD_DIM>;
var<workgroup> scores: array<f32, CHUNK>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wid.x;
    if (head >= p.heads || wid.y >= p.count) { return; }
    let lane = lid.x;
    let row = p.first + wid.y;
    let at = (row * p.heads + head) * p.head_dim;
    let slot = (row * p.heads + head) * p.band;
    let width = p.kv_heads * p.head_dim;
    let kv_head = head / (p.heads / p.kv_heads);
    let seen = min(p.window, row + 1u);
    let first_key = (row + 1u - seen) * width + kv_head * p.head_dim;
    let scale = inverseSqrt(f32(p.head_dim));

    for (var d = lane; d < p.head_dim; d += LANES) {
        gradient[d] = d_out[at + d];
    }
    workgroupBarrier();

    // Each key's pull, and their mean under the weights: out . d_out.
    var mean = 0.0;
    for (var j = lane; j < seen; j += LANES) {
        var pull = 0.0;
        for (var d = 0u; d < p.head_dim; d++) {
            pull += gradient[d] * values[first_key + j * width + d];
        }
        d_scores[slot + j] = pull;
        mean += table[slot + j] * pull;
    }
    let centre = lanes_sum(lane, mean);

    var acc: array<f32, OWNED>;
    for (var i = 0u; i < OWNED; i++) {
        acc[i] = 0.0;
    }
    for (var base = 0u; base < seen; base += CHUNK) {
        let count = min(CHUNK, seen - base);
        for (var j = lane; j < count; j += LANES) {
            let entry = slot + base + j;
            let ds = table[entry] * (d_scores[entry] - centre) * scale;
            d_scores[entry] = ds;
            scores[j] = ds;
        }
        workgroupBarrier();
        var i = 0u;
        for (var d = lane; d < p.head_dim; d += LANES) {
            var value = acc[i];
            for (var j = 0u; j < count; j++) {
                value += scores[j] * keys[first_key + (base + j) * width + d];
            }
            acc[i] = value;
            i++;
        }
        workgroupBarrier();
    }
    var i = 0u;
    for (var d = lane; d < p.head_dim; d += LANES) {
        dq[at + d] = acc[i];
        i++;
    }
}
