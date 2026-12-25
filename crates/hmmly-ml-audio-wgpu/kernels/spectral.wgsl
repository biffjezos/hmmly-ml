// The Spectral model's kernels. `hmmly_ml_audio::spectral::cpu` is the
// reference; `shape.rs` checks every index before a dispatch.

struct Params {
    bins: u32,
    // Frames of this dispatch, or pairs.
    count: u32,
    // Transitions, or the frames of the whole song.
    rows: u32,
    // The frame the spectra buffer starts at.
    first_frame: u32,
    nfft: u32,
    hop: u32,
    // The first sample of this dispatch, and how many.
    start: u32,
    samples: u32,
    temperature: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> first: array<f32>;
@group(0) @binding(3) var<storage, read> second: array<f32>;

const TAU: f32 = 6.28318530718;
const PI: f32 = 3.14159265359;

fn hash_u32(value: u32) -> u32 {
    var x = value;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// Adds `count` frames in `first` to the running sum of each value.
@compute @workgroup_size(64)
fn mean_add(@builtin(global_invocation_id) id: vec3<u32>) {
    let bin = id.x;
    if (bin >= params.bins) { return; }
    var sum = output[bin];
    for (var f = 0u; f < params.count; f++) {
        sum += first[f * params.bins + bin];
    }
    output[bin] = sum;
}

// `first` holds `count` pairs of adjacent frames, one after the other.
@compute @workgroup_size(64)
fn transitions(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair = id.x;
    if (pair >= params.count) { return; }
    let a = pair * 2u * params.bins;
    let b = a + params.bins;
    var max_a = 1e-6;
    var max_b = 1e-6;
    for (var k = 0u; k < params.bins; k++) {
        max_a = max(max_a, first[a + k]);
        max_b = max(max_b, first[b + k]);
    }
    for (var k = 0u; k < params.bins; k++) {
        output[pair * params.bins + k] = (first[a + k] / max_a + first[b + k] / max_b) * 0.5;
    }
}

// `count` frames from `first_frame` on; `first` is the mean, `second` the
// transitions.
@compute @workgroup_size(64)
fn spectra(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= params.count * params.bins) { return; }
    let frame = params.first_frame + index / params.bins;
    let bin = index % params.bins;
    let mean = first[bin];
    var value = mean;
    if (params.rows > 0u) {
        let seed = frame + 12345u;
        let a = hash_u32(seed) % params.rows;
        let b = hash_u32(seed + 98765u) % params.rows;
        value = second[a * params.bins + bin] * 0.92
            + second[b * params.bins + bin] * 0.08 * params.temperature;
    }
    let envelope = max(mean, 0.0);
    output[index] = max(value, 0.0) * (0.2 + min(envelope, 3.0) * 0.8);
}

// Inverse transform and overlap-add of `samples` samples from `start` on;
// `first` holds the spectra from `first_frame` on.
@compute @workgroup_size(64)
fn synthesis(@builtin(global_invocation_id) id: vec3<u32>) {
    let offset = id.x;
    if (offset >= params.samples) { return; }
    let sample = params.start + offset;
    var from_frame = 0u;
    if (sample + 1u > params.nfft) {
        from_frame = (sample + 1u - params.nfft) / params.hop;
    }
    let to_frame = min(sample / params.hop, params.rows - 1u);
    var sum = 0.0;
    var normalization = 0.0;
    for (var frame = from_frame; frame <= to_frame; frame++) {
        let position = sample - frame * params.hop;
        if (position >= params.nfft) { continue; }
        var value = 0.0;
        for (var k = 0u; k < params.bins; k++) {
            let seed = frame * 104729u + k * 7919u + 1u;
            let phase = f32(hash_u32(seed)) / 4294967295.0 * TAU;
            // Whole turns are dropped in integers, and the rest brought to
            // [-pi, pi], where WGSL states how exact `cos` is.
            var angle = TAU * f32((k * position) % params.nfft) / f32(params.nfft) + phase;
            angle -= TAU * floor((angle + PI) / TAU);
            value += first[(frame - params.first_frame) * params.bins + k] * cos(angle);
        }
        value /= f32(params.bins);
        var turn = TAU * f32(position) / f32(params.nfft - 1u);
        turn -= TAU * floor((turn + PI) / TAU);
        let window = 0.5 - 0.5 * cos(turn);
        sum += value * window;
        normalization += window * window;
    }
    if (normalization > 1e-6) {
        output[offset] = sum / normalization;
    } else {
        output[offset] = 0.0;
    }
}
