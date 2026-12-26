// Cross entropy of each row of logits[rows, vocab] against its target, times
// the row's weight, as `cross_entropy` with a weighted mean. A workgroup owns
// a row and its invocations split the vocabulary.
struct Params {
    first: u32,
    count: u32,
    vocab: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> d_logits: array<f32>;
@group(0) @binding(5) var<storage, read_write> losses: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (wid.x >= p.count) { return; }
    let lane = lid.x;
    let row = p.first + wid.x;
    let start = row * p.vocab;
    var top = -3.0e38;
    for (var i = lane; i < p.vocab; i += LANES) {
        top = max(top, logits[start + i]);
    }
    let high = lanes_max(lane, top);
    var part = 0.0;
    for (var i = lane; i < p.vocab; i += LANES) {
        part += exp(logits[start + i] - high);
    }
    let sum = lanes_sum(lane, part);
    // `target` is reserved in WGSL.
    let label = u32(targets[row]);
    let weight = weights[row];
    for (var i = lane; i < p.vocab; i += LANES) {
        var hit = 0.0;
        if (i == label) {
            hit = 1.0;
        }
        d_logits[start + i] = weight * (exp(logits[start + i] - high) / sum - hit);
    }
    if (lane == 0u) {
        losses[row] = weight * (log(sum) + high - logits[start + label]);
    }
}
