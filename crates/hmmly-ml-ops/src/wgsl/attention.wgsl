// Causal attention of the rows [past + first, past + first + count) against
// the caches, as `attention_step`. Each row sees itself and the window - 1
// rows before it. Query head h reads key head h / (heads / kv_heads). With one
// row and past one less than the cached keys, this is a decode step, in
// whatever order a ring holds the keys, since all of them are in the window.
// A workgroup owns a (head, row): its invocations split the window for the
// scores and the head's features for the values, a CHUNK of keys at a time
// under a running maximum, so that any window needs the same memory.
struct Params {
    first: u32,
    count: u32,
    past: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    window: u32,
    // Entries of one row of the table ATTENTION_CACHED keeps.
    band: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

const CHUNK: u32 = 256u;
// Features of a head one invocation owns, at most.
const OWNED: u32 = (MAX_HEAD_DIM + LANES - 1u) / LANES;

var<workgroup> query: array<f32, MAX_HEAD_DIM>;
var<workgroup> weights: array<f32, CHUNK>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wid.x;
    if (head >= p.heads || wid.y >= p.count) { return; }
    let lane = lid.x;
    let row = p.first + wid.y;
    let width = p.kv_heads * p.head_dim;
    let kv_head = head / (p.heads / p.kv_heads);
    let at = (row * p.heads + head) * p.head_dim;
    let slot = (row * p.heads + head) * p.band;
    let scale = inverseSqrt(f32(p.head_dim));
    let newest = p.past + row;
    let seen = min(p.window, newest + 1u);
    let lowest = newest + 1u - seen;

    for (var d = lane; d < p.head_dim; d += LANES) {
        query[d] = q[at + d];
    }
    workgroupBarrier();

    var acc: array<f32, OWNED>;
    for (var i = 0u; i < OWNED; i++) {
        acc[i] = 0.0;
    }
    var high = -3.0e38;
    var total = 0.0;
    for (var base = 0u; base < seen; base += CHUNK) {
        let count = min(CHUNK, seen - base);
        let other = (lowest + base) * width + kv_head * p.head_dim;
        var top = -3.0e38;
        for (var j = lane; j < count; j += LANES) {
            var score = 0.0;
            for (var d = 0u; d < p.head_dim; d++) {
                score += query[d] * keys[other + j * width + d];
            }
            score *= scale;
            weights[j] = score;
            keep_score(slot + base + j, score);
            top = max(top, score);
        }
        let next = max(high, lanes_max(lane, top));
        let rescale = exp(high - next);
        var sum = 0.0;
        for (var j = lane; j < count; j += LANES) {
            let weight = exp(weights[j] - next);
            weights[j] = weight;
            sum += weight;
        }
        total = total * rescale + lanes_sum(lane, sum);
        var i = 0u;
        for (var d = lane; d < p.head_dim; d += LANES) {
            var value = acc[i] * rescale;
            for (var j = 0u; j < count; j++) {
                value += weights[j] * values[other + j * width + d];
            }
            acc[i] = value;
            i++;
        }
        high = next;
        workgroupBarrier();
    }
    var i = 0u;
    for (var d = lane; d < p.head_dim; d += LANES) {
        out[at + d] = acc[i] / total;
        i++;
    }
    keep_weights(slot, seen, lane, high, total);
}
