// The gradient of GATHER, added to the table's: row rows[g] gets the sum of
// the rows of dy at positions[offsets[g] .. offsets[g + 1]]. The caller lists
// each id once, so no two threads share an element and no atomics are needed.
struct Params {
    first: u32,
    count: u32,
    width: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> dy: array<f32>;
@group(0) @binding(2) var<storage, read> rows: array<u32>;
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;
@group(0) @binding(5) var<storage, read_write> d_table: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let i = p.first + id.x;
    let group = i / p.width;
    let column = i % p.width;
    var sum = 0.0;
    for (var at = offsets[group]; at < offsets[group + 1u]; at++) {
        sum += dy[positions[at] * p.width + column];
    }
    d_table[rows[group] * p.width + column] += sum;
}
