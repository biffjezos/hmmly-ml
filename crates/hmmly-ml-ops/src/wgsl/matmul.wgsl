// y[row, col] = sum_k x(row, k) * w(col, k), as `linear_fwd`. Element (row, k)
// of x lies at `row * x_row + k * x_inner`, element (col, k) of w at
// `col * w_col + k * w_inner`, so either may be read transposed, as
// `linear_bwd` needs. A workgroup owns a
// 64 x 64 tile of y; each thread keeps an 8 x 8 block of it and walks the
// contraction in slabs of 16 held in workgroup memory.
struct Params {
    first: u32,
    count: u32,
    inner: u32,
    cols: u32,
    x_row: u32,
    x_inner: u32,
    w_col: u32,
    w_inner: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

const TILE: u32 = 64u;
const DEPTH: u32 = 16u;
const PER: u32 = 8u;

var<workgroup> tile_x: array<f32, 1024>;
var<workgroup> tile_w: array<f32, 1024>;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row_base = wid.y * TILE;
    let col_base = wid.x * TILE;
    let tid = lid.y * 8u + lid.x;

    var acc: array<f32, 64>;
    for (var n = 0u; n < 64u; n++) {
        acc[n] = 0.0;
    }

    let slabs = (p.inner + DEPTH - 1u) / DEPTH;
    for (var s = 0u; s < slabs; s++) {
        let k_base = s * DEPTH;
        for (var f = 0u; f < 16u; f++) {
            let index = tid + f * 64u;
            let i = index / DEPTH;
            let k = k_base + index % DEPTH;

            var xv = 0.0;
            let xr = row_base + i;
            if (xr < p.count && k < p.inner) {
                xv = x[(p.first + xr) * p.x_row + k * p.x_inner];
            }
            tile_x[index] = xv;

            var wv = 0.0;
            let wr = col_base + i;
            if (wr < p.cols && k < p.inner) {
                let at = wr * p.w_col + k * p.w_inner;
                wv = stored(w[at / PER_WORD], at);
            }
            tile_w[index] = wv;
        }
        workgroupBarrier();

        for (var k = 0u; k < DEPTH; k++) {
            var a: array<f32, 8>;
            var b: array<f32, 8>;
            for (var i = 0u; i < PER; i++) {
                a[i] = tile_x[(lid.y * PER + i) * DEPTH + k];
                b[i] = tile_w[(lid.x * PER + i) * DEPTH + k];
            }
            for (var i = 0u; i < PER; i++) {
                for (var j = 0u; j < PER; j++) {
                    acc[i * PER + j] += a[i] * b[j];
                }
            }
        }
        workgroupBarrier();
    }

    for (var i = 0u; i < PER; i++) {
        let row = row_base + lid.y * PER + i;
        if (row >= p.count) {
            continue;
        }
        for (var j = 0u; j < PER; j++) {
            let col = col_base + lid.x * PER + j;
            if (col < p.cols) {
                y[(p.first + row) * p.cols + col] = acc[i * PER + j];
            }
        }
    }
}
