// One step of `AdamW::update` on the gradient times `clip`, rounded as
// `AdamW::round_to` rounds: in a half format the second moment is stored as
// its square root, and what is rounded up is chosen by `unit`, from the step,
// the array and the element's place in the file's order. One thread per word,
// so that no two write the same one.
struct Params {
    first: u32,
    count: u32,
    // Place of element 0 in the file's order.
    start: u32,
    // Elements of one row, whose rows are held as `rows` says.
    width: u32,
    rate: f32,
    clip: f32,
    correct1: f32,
    correct2: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
    step: u32,
    len: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> w: array<u32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<u32>;
@group(0) @binding(4) var<storage, read_write> v: array<u32>;
// The row of the file that each row of the buffer is.
@group(0) @binding(5) var<storage, read> rows: array<u32>;

// 64-bit numbers are (low, high).
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    return vec2<u32>(low, a.y + b.y + u32(low < a.x));
}

fn shr64(a: vec2<u32>, n: u32) -> vec2<u32> {
    return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}

// The low 64 bits of the product.
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let a0 = a.x & 0xffffu;
    let a1 = a.x >> 16u;
    let b0 = b.x & 0xffffu;
    let b1 = b.x >> 16u;
    let low = a0 * b0;
    let mid = a1 * b0 + (low >> 16u);
    let other = a0 * b1 + (mid & 0xffffu);
    let carried = a1 * b1 + (mid >> 16u) + (other >> 16u);
    return vec2<u32>(a.x * b.x, carried + a.x * b.y + a.y * b.x);
}

// `number::unit`: the first output of SplitMix64 seeded with the step, the
// array and the index, as a float in [0, 1).
fn unit(array_of: u32, index: u32) -> f32 {
    let seed = vec2<u32>((array_of << 29u) ^ index, p.step);
    var z = add64(seed, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
    z = mul64(z ^ shr64(z, 30u), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    z = mul64(z ^ shr64(z, 27u), vec2<u32>(0x133111ebu, 0x94d049bbu));
    z = z ^ shr64(z, 31u);
    return f32(z.y >> 8u) / 16777216.0;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let word = p.first + id.x;
    var weights = 0u;
    var firsts = 0u;
    var seconds = 0u;
    for (var h = 0u; h < PER_WORD; h++) {
        let i = word * PER_WORD + h;
        if (i >= p.len) { break; }
        let grad = g[i] * p.clip;
        var held = stored(v[word], i);
        if (BITS != 0u) {
            held = held * held;
        }
        let first = p.beta1 * stored(m[word], i) + (1.0 - p.beta1) * grad;
        let second = p.beta2 * held + (1.0 - p.beta2) * grad * grad;
        let root = sqrt(second / p.correct2) + p.eps;
        let weight = stored(w[word], i) * (1.0 - p.rate * p.decay)
            - p.rate * (first / p.correct1) / root;
        var kept = second;
        if (BITS != 0u) {
            kept = sqrt(second);
        }
        let at = p.start + rows[i / p.width] * p.width + i % p.width;
        let shift = BITS * h;
        weights |= rounded(weight, unit(0u, at)) << shift;
        firsts |= rounded(first, unit(1u, at)) << shift;
        seconds |= rounded(kept, unit(2u, at)) << shift;
    }
    w[word] = weights;
    m[word] = firsts;
    v[word] = seconds;
}
