// Cross entropy of each row of logits[rows, vocab] against its target, times
// the row's weight, as `cross_entropy` with a weighted mean.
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

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let row = p.first + id.x;
    let start = row * p.vocab;
    var high = -3.0e38;
    for (var i = 0u; i < p.vocab; i++) {
        high = max(high, logits[start + i]);
    }
    var sum = 0.0;
    for (var i = 0u; i < p.vocab; i++) {
        sum += exp(logits[start + i] - high);
    }
    // `target` is reserved in WGSL.
    let label = u32(targets[row]);
    let weight = weights[row];
    for (var i = 0u; i < p.vocab; i++) {
        var hit = 0.0;
        if (i == label) {
            hit = 1.0;
        }
        d_logits[start + i] = weight * (exp(logits[start + i] - high) / sum - hit);
    }
    losses[row] = weight * (log(sum) + high - logits[start + label]);
}
