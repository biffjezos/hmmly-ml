// The distillation loss of each row of logits[rows, vocab], times the row's
// weight, and its gradient at the student's logits, as `distill_loss`: cross
// entropy against the target blended by alpha with the teacher's softened
// distribution. A workgroup owns a row and its invocations split the
// vocabulary.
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

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (wid.x >= p.count) { return; }
    let lane = lid.x;
    let row = p.first + wid.x;
    let start = row * p.vocab;
    let inverse = 1.0 / p.temperature;
    var top = -3.0e38;
    var teacher_top = -3.0e38;
    for (var i = lane; i < p.vocab; i += LANES) {
        top = max(top, logits[start + i]);
        teacher_top = max(teacher_top, teacher[start + i]);
    }
    let high = lanes_max(lane, top);
    let teacher_high = lanes_max(lane, teacher_top);
    var hard_part = 0.0;
    var soft_part = 0.0;
    var teacher_part = 0.0;
    for (var i = lane; i < p.vocab; i += LANES) {
        hard_part += exp(logits[start + i] - high);
        soft_part += exp((logits[start + i] - high) * inverse);
        teacher_part += exp((teacher[start + i] - teacher_high) * inverse);
    }
    let hard_sum = lanes_sum(lane, hard_part);
    let soft_sum = lanes_sum(lane, soft_part);
    let teacher_sum = lanes_sum(lane, teacher_part);
    let log_soft = log(soft_sum);
    let log_teacher = log(teacher_sum);

    // `target` is reserved in WGSL.
    let label = u32(targets[row]);
    let weight = weights[row];
    var divergence = 0.0;
    for (var i = lane; i < p.vocab; i += LANES) {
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
    let kl = lanes_sum(lane, divergence);
    if (lane == 0u) {
        let cross = log(hard_sum) + high - logits[start + label];
        let scaled = p.temperature * p.temperature * kl;
        losses[row] = weight * ((1.0 - p.alpha) * cross + p.alpha * scaled);
    }
}
