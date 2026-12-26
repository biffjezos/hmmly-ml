// The distillation loss of each row of logits[rows, vocab], times the row's
// weight, and its gradient at the student's logits, as `distill_loss`: cross
// entropy against the target blended by alpha with the teacher's softened
// distribution.
struct Params {
    first: u32,
    count: u32,
    vocab: u32,
    alpha: f32,
    temperature: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> teacher: array<f32>;
@group(0) @binding(3) var<storage, read> targets: array<f32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> d_logits: array<f32>;
@group(0) @binding(6) var<storage, read_write> losses: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.count) { return; }
    let row = p.first + id.x;
    let start = row * p.vocab;
    let inverse = 1.0 / p.temperature;
    var high = -3.0e38;
    var teacher_high = -3.0e38;
    for (var i = 0u; i < p.vocab; i++) {
        high = max(high, logits[start + i]);
        teacher_high = max(teacher_high, teacher[start + i]);
    }
    var hard_sum = 0.0;
    var soft_sum = 0.0;
    var teacher_sum = 0.0;
    for (var i = 0u; i < p.vocab; i++) {
        hard_sum += exp(logits[start + i] - high);
        soft_sum += exp((logits[start + i] - high) * inverse);
        teacher_sum += exp((teacher[start + i] - teacher_high) * inverse);
    }
    let log_soft = log(soft_sum);
    let log_teacher = log(teacher_sum);

    // `target` is reserved in WGSL.
    let label = u32(targets[row]);
    let weight = weights[row];
    var divergence = 0.0;
    for (var i = 0u; i < p.vocab; i++) {
        let student = (logits[start + i] - high) * inverse - log_soft;
        let wanted = (teacher[start + i] - teacher_high) * inverse - log_teacher;
        // A token the teacher rules out costs nothing.
        divergence += exp(wanted) * (wanted - student);
        var hit = 0.0;
        if (i == label) {
            hit = 1.0;
        }
        let hard = exp(logits[start + i] - high) / hard_sum - hit;
        let soft = exp(student) - exp(wanted);
        d_logits[start + i] = weight * ((1.0 - p.alpha) * hard + p.alpha * p.temperature * soft);
    }
    let cross = log(hard_sum) + high - logits[start + label];
    let scaled = p.temperature * p.temperature * divergence;
    losses[row] = weight * ((1.0 - p.alpha) * cross + p.alpha * scaled);
}
