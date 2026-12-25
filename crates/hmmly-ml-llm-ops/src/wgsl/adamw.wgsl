// One step of `AdamW::update` on the gradient times `clip`.
struct Params {
    first: u32,
    count: u32,
    rate: f32,
    clip: f32,
    correct1: f32,
    correct2: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> w: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let i = p.first + id.x;
    let grad = g[i] * p.clip;
    let first = p.beta1 * m[i] + (1.0 - p.beta1) * grad;
    let second = p.beta2 * v[i] + (1.0 - p.beta2) * grad * grad;
    m[i] = first;
    v[i] = second;
    let root = sqrt(second / p.correct2) + p.eps;
    w[i] = w[i] * (1.0 - p.rate * p.decay) - p.rate * (first / p.correct1) / root;
}
