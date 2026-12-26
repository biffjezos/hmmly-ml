// out[row] = table[ids[row]], an embedding's lookup; the table is stored.
struct Params {
    first: u32,
    count: u32,
    width: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> table: array<u32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let i = p.first + id.x;
    let at = ids[i / p.width] * p.width + i % p.width;
    out[i] = stored(table[at / PER_WORD], at);
}
