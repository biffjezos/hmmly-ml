// ATTENTION_CACHED keeps each row's weights: entry j of (row, head) is that of
// the j-th position the row sees, at (row * heads + head) * band + j.
@group(0) @binding(5) var<storage, read_write> table: array<f32>;

fn keep_score(slot: u32, score: f32) {
    table[slot] = score;
}

fn keep_weights(slot: u32, seen: u32, lane: u32, high: f32, total: f32) {
    for (var j = lane; j < seen; j += LANES) {
        table[slot + j] = exp(table[slot + j] - high) / total;
    }
}
