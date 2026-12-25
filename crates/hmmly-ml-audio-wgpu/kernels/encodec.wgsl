// `EnCodec`'s layers. Signals are [channels, time], row-major. Matrix
// products and sums are the shared kernels. `shape.rs` checks every index
// before a dispatch.

struct Params {
    channels: u32,
    time: u32,
    kernel: u32,
    stride: u32,
    left: u32,
    length: u32,
    // The first row, step or element of this dispatch.
    first: u32,
    count: u32,
    // Values one block of a sum adds, and the normalisation's epsilon.
    block: u32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> c: array<f32>;
@group(0) @binding(5) var<storage, read_write> cell: array<f32>;

// out[t, channel * kernel + tap]: the samples output step t of a convolution
// sees, from a[channels, time] with `left` reflected samples in front. A
// signal shorter than `length` is first extended with zeros. Grid: (samples
// of a step, steps from `first`).
@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let inner = p.channels * p.kernel;
    if (id.x >= inner || id.y >= p.count) { return; }
    let t = p.first + id.y;
    let channel = id.x / p.kernel;
    let index = t * p.stride + id.x % p.kernel;
    let last = p.length - 1u;
    var at: u32;
    if (index < p.left) {
        at = p.left - index;
    } else {
        let inside = index - p.left;
        if (inside <= last) {
            at = inside;
        } else {
            at = u32(max(2 * i32(last) - i32(inside), 0));
        }
    }
    var value = 0.0;
    if (at < p.time) {
        value = a[channel * p.time + at];
    }
    out[t * inner + id.x] = value;
}

// out[time, channels] = a[channels, time]^T. Grid: (channels, time).
@compute @workgroup_size(64)
fn transpose(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.channels || id.y >= p.time) { return; }
    out[id.y * p.channels + id.x] = a[id.x * p.time + id.y];
}

// A transposed convolution's output [channels, length] from
// a[channels * kernel, time], plus the bias b of each channel. Grid:
// (length, channels).
@compute @workgroup_size(64)
fn overlap(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.length || id.y >= p.channels) { return; }
    var sum = 0.0;
    for (var tap = 0u; tap < p.kernel && tap <= id.x; tap++) {
        let from_step = id.x - tap;
        if (from_step % p.stride == 0u && from_step / p.stride < p.time) {
            sum += a[(id.y * p.kernel + tap) * p.time + from_step / p.stride];
        }
    }
    out[id.y * p.length + id.x] = sum + b[id.y];
}

// out[channels, time] += a[channels]. Grid: (time, channels).
@compute @workgroup_size(64)
fn add_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.time || id.y >= p.channels) { return; }
    out[id.y * p.time + id.x] += a[id.y];
}

// out[channels, time]: the columns of a[channels, length] from `left` on.
// Grid: (time, channels).
@compute @workgroup_size(64)
fn trim(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.time || id.y >= p.channels) { return; }
    out[id.y * p.time + id.x] = a[id.y * p.length + p.left + id.x];
}

// The normalisation over the whole signal sums blocks of values, then blocks
// of those sums, until one is left: as exact in f32 as the reference's mean
// and variance need. `length` values of a; one sum per block.
@compute @workgroup_size(64)
fn sum(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    var total = 0.0;
    for (var i = id.x * p.block; i < min((id.x + 1u) * p.block, p.length); i++) {
        total += a[i];
    }
    out[id.x] = total;
}

// The same of the squared distance from the mean b[0].
@compute @workgroup_size(64)
fn squares(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    var total = 0.0;
    for (var i = id.x * p.block; i < min((id.x + 1u) * p.block, p.length); i++) {
        let from_mean = a[i] - b[0];
        total += from_mean * from_mean;
    }
    out[id.x] = total;
}

// out[0]: the mean of `length` values that sum to a[0].
@compute @workgroup_size(1)
fn mean() {
    out[0] = a[0] / f32(p.length);
}

// out[1]: the inverse standard deviation from the sum of squares a[0].
@compute @workgroup_size(1)
fn inverse() {
    out[1] = inverseSqrt(a[0] / f32(p.length) + p.eps);
}

// The rest of the normalisation: b = [mean, inverse deviation], then gain a
// and shift c of each channel. Grid: (time, channels).
@compute @workgroup_size(64)
fn group_norm(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.time || id.y >= p.channels) { return; }
    let at = id.y * p.time + id.x;
    out[at] = (out[at] - b[0]) * b[1] * a[id.y] + c[id.y];
}

// ELU with alpha 1, from `first` on. Near zero e^x - 1 is taken from its
// series, which subtracting would round away.
@compute @workgroup_size(64)
fn elu(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let i = p.first + id.x;
    let x = out[i];
    if (x >= 0.0) { return; }
    if (x > -0.1) {
        out[i] = x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0))));
    } else {
        out[i] = exp(x) - 1.0;
    }
}

// Time step `first` of an LSTM layer of `channels` units. a is the input's
// part of the gates [4 * channels, time], b their weights of the previous
// output, c their biases, in the order input, forget, cell, output. The
// previous output is column first - 1 of out [channels, time].
@compute @workgroup_size(64)
fn lstm_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let unit = id.x;
    let size = p.channels;
    let t = p.first;
    if (unit >= size) { return; }
    var gate: array<f32, 4>;
    for (var g = 0u; g < 4u; g++) {
        let row = g * size + unit;
        var sum = 0.0;
        if (t > 0u) {
            for (var j = 0u; j < size; j++) {
                sum += b[row * size + j] * out[j * p.time + t - 1u];
            }
        }
        gate[g] = a[row * p.time + t] + sum + c[row];
    }
    let input = 1.0 / (1.0 + exp(-gate[0]));
    let forget = 1.0 / (1.0 + exp(-gate[1]));
    let output = 1.0 / (1.0 + exp(-gate[3]));
    var before = 0.0;
    if (t > 0u) {
        before = cell[unit];
    }
    let next = forget * before + input * tanh(gate[2]);
    cell[unit] = next;
    out[unit * p.time + t] = output * tanh(next);
}
