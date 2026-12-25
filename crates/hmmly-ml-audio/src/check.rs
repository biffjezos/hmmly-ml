//! What the card checks of the backends share: how a result is compared with
//! the CPU reference, and the comparisons themselves, so that every backend is
//! held to the same ones. It reads no files and needs no network.

use std::sync::atomic::AtomicBool;

use hmmly_audio::Planar;
use hmmly_ml_ops::Rng;

use crate::artifact::MusicTransformer;
use crate::codec::{SAMPLES_PER_FRAME, SEGMENT_FRAMES};
use crate::config::{
    ARCHITECTURE_ID, CODEBOOK_SIZE, CODEBOOKS, CODEC_FORMAT_VERSION, CODEC_ID, FRAME_RATE,
    GeneratorConfig, Precision, SAMPLE_RATE,
};
use crate::generate::{CpuEngine, Engine, max_history};
use crate::model::{BOS, Frame};
use crate::spectral::{self, Frames, Preprocessing};
use crate::train::{Chunk, CpuTrainer, Example, Replicated, TrainEngine, TrainError};

/// The largest relative difference a card may show in full precision.
pub const TOLERANCE: f32 = 1e-3;

/// The same with a model held in a half format, or with TF32 and half matrix
/// products, whose factors keep three or four digits.
pub const COARSE_TOLERANCE: f32 = 3e-2;

/// The half formats a model may be held in, each with the names of its two
/// comparisons. Every device runs both, whichever it would pick.
pub const HALVES: [(Precision, &str, &str); 2] = [
    (Precision::Float16, "fp16 model", "training, fp16 model"),
    (Precision::Bfloat16, "bf16 model", "training, bf16 model"),
];

/// The name of the Spectral model's comparison.
pub const SPECTRAL: &str = "spectral";

/// What one comparison with the CPU reference found.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseReport {
    /// Which model.
    pub name: &'static str,
    /// Who computed the matrix products.
    pub matmul: &'static str,
    /// The largest difference, relative to the largest reference value.
    pub difference: f32,
    /// Whether the difference is within the tolerance.
    pub passed: bool,
}

/// The models compared: a small one, sizes that are no multiple of a tile,
/// and one whose attention crosses several blocks of keys.
pub const CASES: [Case; 3] = [
    Case {
        name: "small",
        training: "training, small",
        layers: 2,
        hidden: 64,
        heads: 4,
        ffn: 128,
        context: 64,
        chunk: 16,
        memory: 8,
    },
    Case {
        name: "odd sizes",
        training: "training, odd sizes",
        layers: 2,
        hidden: 120,
        heads: 5,
        ffn: 200,
        context: 50,
        chunk: 7,
        memory: 3,
    },
    Case {
        name: "long context",
        training: "training, long context",
        layers: 2,
        hidden: 128,
        heads: 2,
        ffn: 256,
        context: 600,
        chunk: 20,
        memory: 40,
    },
];

/// The sizes of a model of random weights to compare with.
pub struct Case {
    /// Its comparison's name.
    pub name: &'static str,
    /// The name of its training comparison.
    pub training: &'static str,
    /// Transformer layers.
    pub layers: usize,
    /// Hidden size.
    pub hidden: usize,
    /// Attention heads.
    pub heads: usize,
    /// Feed-forward size.
    pub ffn: usize,
    /// Context frames.
    pub context: usize,
    /// Frames of a chunk.
    pub chunk: usize,
    /// Memory tokens.
    pub memory: usize,
}

/// The model of `case`, its weights random and the same every time.
///
/// # Errors
/// If the sizes are refused.
pub fn model(
    case: &Case,
    precision: Precision,
) -> Result<MusicTransformer, Box<dyn std::error::Error>> {
    let config = GeneratorConfig {
        architecture_id: ARCHITECTURE_ID.to_owned(),
        codec_id: CODEC_ID.to_owned(),
        codec_format_version: CODEC_FORMAT_VERSION,
        sample_rate: SAMPLE_RATE,
        codebook_count: CODEBOOKS,
        codebook_size: CODEBOOK_SIZE,
        code_frame_rate: FRAME_RATE,
        layers: case.layers,
        hidden_size: case.hidden,
        attention_heads: case.heads,
        feed_forward_size: case.ffn,
        context_frames: case.context,
        chunk_frames: case.chunk,
        memory_tokens: case.memory,
        precision,
    };
    let (d, f) = (case.hidden, case.ffn);
    let mut rng = Rng::seed_from_u64(1);
    let mut weights = Vec::new();
    let mut random = |weights: &mut Vec<f32>, len: usize| {
        let spread = 2.0 / u16::try_from(d).map_or(1.0, |d| f32::from(d).sqrt());
        weights.extend((0..len).map(|_| (rng.next_f32() - 0.5) * spread));
    };
    let block = |weights: &mut Vec<f32>, random: &mut dyn FnMut(&mut Vec<f32>, usize)| {
        random(weights, 4 * d * d + 3 * d * f);
        weights.extend(std::iter::repeat_n(1.0, 2 * d));
    };
    random(&mut weights, 2 * CODEBOOKS * CODEBOOK_SIZE * d);
    for _ in 0..case.layers {
        block(&mut weights, &mut random);
    }
    random(&mut weights, case.memory * d);
    block(&mut weights, &mut random);
    Ok(MusicTransformer::from_weights(
        "gpu-check",
        config,
        weights,
    )?)
}

/// A made-up frame of codes.
#[must_use]
pub fn frame(i: usize) -> Frame {
    std::array::from_fn(|book| u16::try_from((i * 31 + book * 257) % 1024).unwrap_or(0))
}

/// Generation on `engine` against the CPU reference, with the engine's own
/// model: two chunks, the second with a state, then single frames with their
/// scores. The largest difference.
///
/// # Errors
/// Whatever either side refuses.
pub async fn compare_inference(
    gpu: &mut impl Engine,
    case: &Case,
) -> Result<f32, Box<dyn std::error::Error>> {
    let model = gpu.model().clone();
    let mut cpu = CpuEngine::new(&model);
    let mut frames: Vec<Frame> = (0..max_history(model.config())).map(frame).collect();
    frames.push([BOS; CODEBOOKS]);

    let state: Vec<f32> = (0..case.memory * case.hidden)
        .map(|i| if i % 3 == 0 { 1.5 } else { -0.5 })
        .collect();
    let mut worst = 0.0f32;
    for state in [None, Some(state.as_slice())] {
        let mut a = cpu.start(state, &frames).await?;
        let mut b = gpu.start(state, &frames).await?;
        worst = worst.max(difference(&a, &b, 1.0));
        for step in 0..case.chunk {
            let last = |rows: &[f32]| rows[rows.len() - case.hidden..].to_vec();
            let row = last(&a);
            for (x, y) in cpu.logits(&row).await?.iter().zip(&gpu.logits(&row).await?) {
                worst = worst.max(difference(x, y, 1.0));
            }
            a = cpu.step(frame(step)).await?;
            b = gpu.step(frame(step)).await?;
            worst = worst.max(difference(&a, &b, 1.0));
        }
    }
    Ok(worst)
}

/// One second of a made-up stereo tone, for the `EnCodec` encoder.
///
/// # Errors
/// If the audio is refused.
pub fn codec_audio() -> Result<Planar, hmmly_audio::AudioError> {
    #[expect(clippy::cast_precision_loss, reason = "a test tone")]
    let wave: Vec<f32> = (0..SEGMENT_FRAMES * SAMPLES_PER_FRAME)
        .map(|i| (i as f32 * 0.0576).sin() * 0.3)
        .collect();
    Planar::from_channels(vec![wave.clone(), wave])
}

/// One segment of made-up codes, for the `EnCodec` decoder.
#[must_use]
pub fn codec_frames() -> Vec<Frame> {
    (0..SEGMENT_FRAMES).map(frame).collect()
}

/// The names of the `EnCodec` comparisons, encoder first.
pub const CODEC: [&str; 2] = ["EnCodec encoder", "EnCodec decoder"];

/// Judges one comparison against `tolerance` and logs the verdict.
pub fn judge(
    log: &mut dyn FnMut(&str),
    name: &'static str,
    matmul: &'static str,
    difference: f32,
    tolerance: f32,
) -> CaseReport {
    let passed = difference <= tolerance;
    log(&format!(
        "{name}, {matmul}: {} (largest difference {difference:e})",
        if passed { "PASS" } else { "FAIL" }
    ));
    CaseReport {
        name,
        matmul,
        difference,
        passed,
    }
}

/// The largest difference between `other` and `reference`, relative to the
/// largest reference value or to `floor`; infinite for another length or a
/// value that is not a number.
#[must_use]
pub fn difference(reference: &[f32], other: &[f32], floor: f32) -> f32 {
    if reference.len() != other.len() {
        return f32::INFINITY;
    }
    let largest = reference.iter().fold(floor, |m: f32, v| m.max(v.abs()));
    let worst = reference
        .iter()
        .zip(other)
        .map(|(a, b)| (a - b).abs())
        .fold(
            0.0,
            |m: f32, d| if d.is_nan() { f32::INFINITY } else { m.max(d) },
        );
    worst / largest
}

/// The Spectral model trained and played on `engine` and on the CPU, from the
/// same random frames: the larger difference of the two.
///
/// # Errors
/// Whatever either side refuses.
pub async fn compare_spectral<E: spectral::Engine>(
    engine: &E,
) -> Result<f32, Box<dyn std::error::Error>>
where
    E::Error: 'static,
{
    let preprocessing = Preprocessing {
        sample_rate: spectral::SAMPLE_RATE,
        fft_size: 256,
        hop_size: 64,
    };
    let mut rng = Rng::seed_from_u64(7);
    let bytes: Vec<u8> = (0..40 * preprocessing.bins()?)
        .flat_map(|_| rng.next_f32().to_le_bytes())
        .collect();
    let frames = Frames::from_le_bytes(&bytes, &preprocessing)?;
    let mut reference = spectral::Model::new("check", frames.bins())?;
    let mut card = reference.clone();
    // Twice, so that the second batch continues from the first.
    for _ in 0..2 {
        spectral::cpu::train(&mut reference, &frames)?;
        engine.train(&mut card, &frames).await?;
    }
    let values = |m: &spectral::Model| [m.mean(), m.transitions()].concat();
    let trained = difference(&values(&reference), &values(&card), 1e-3);
    let run = AtomicBool::new(false);
    let expected = spectral::cpu::generate(&reference, 0.1, 0.8, &run)?;
    let played = engine.generate(&reference, 0.1, 0.8, &run).await?;
    Ok(trained.max(difference(&expected, &played, 1e-3)))
}

/// A full chunk of made-up codes after `history` earlier frames.
#[must_use]
pub fn example(chunk: usize, history: usize) -> Example {
    let mut input = vec![[BOS; CODEBOOKS]];
    input.extend((1..chunk).map(|i| frame(history + i)));
    Example {
        item_id: "check".to_owned(),
        chunk_index: u32::from(history > 0),
        input,
        labels: (0..chunk).map(|i| frame(history + i + 1)).collect(),
        // The last frame does not count, as at the end of a recording.
        mask: (0..chunk).map(|i| i + 1 < chunk).collect(),
    }
}

/// The chunk of `example` with its history and state.
#[must_use]
pub fn chunk_of(example: &Example, history: usize, state: Option<Vec<f32>>) -> Chunk<'_> {
    let mut frames: Vec<Frame> = (0..history).map(frame).collect();
    frames.extend_from_slice(&example.input);
    Chunk {
        frames,
        history,
        example,
        state,
    }
}

/// A step on a batch of one chunk: its loss and next state.
///
/// # Errors
/// [`TrainError`] if the step failed.
pub async fn one_step(
    engine: &mut impl TrainEngine,
    chunk: &Chunk<'_>,
) -> Result<(f32, Vec<f32>), TrainError> {
    let outcomes = engine.step_batch(std::slice::from_ref(chunk), 1e-4).await?;
    outcomes
        .into_iter()
        .next()
        .ok_or(TrainError::Data("an empty batch"))
}

/// Two training steps, the second with history and a state, and a loss
/// without a step: losses, states, gradients (as the first moment) and
/// weights of `device`, a trainer of `model`, against the CPU's.
///
/// # Errors
/// If either of the two cannot train.
pub async fn compare_training(
    device: &mut impl TrainEngine,
    model: MusicTransformer,
    case: &Case,
) -> Result<f32, Box<dyn std::error::Error>> {
    let history = max_history(model.config());
    let mut cpu = CpuTrainer::new(model, None)?;
    let mut worst = 0.0f32;
    let mut state = None;
    for history in [0, history] {
        let example = example(case.chunk, history);
        let chunk = chunk_of(&example, history, state);
        let (loss, next) = one_step(&mut cpu, &chunk).await?;
        let (other, other_next) = one_step(device, &chunk).await?;
        worst = worst.max(difference(&[loss], &[other], 1.0));
        worst = worst.max(difference(&next, &other_next, 1.0));
        let (model, optimizer) = cpu.snapshot().await?;
        let (other_model, other_optimizer) = device.snapshot().await?;
        worst = worst.max(difference(model.weights(), other_model.weights(), 1.0));
        let floor = f32::MIN_POSITIVE;
        worst = worst.max(difference(&optimizer.first, &other_optimizer.first, floor));
        let (loss, _) = cpu.evaluate(&chunk).await?;
        let (other, _) = device.evaluate(&chunk).await?;
        worst = worst.max(difference(&[loss], &[other], 1.0));
        state = Some(next);
    }
    Ok(worst)
}

/// The models two replicas are trained with, each with its comparison's name
/// on one card and across the cards.
pub const REPLICAS: [(Precision, &str, &str); 2] = [
    (Precision::Float32, "two replicas", "all cards"),
    (
        Precision::Float16,
        "two replicas, fp16 model",
        "all cards, fp16 model",
    ),
];

/// Three steps on a batch of two different chunks, on `device`'s cards and on
/// the CPU: losses, states, weights and first moments, and that every card
/// holds the same. `model` is the one `device` was made with. Differences
/// between replicas count as infinite.
///
/// # Errors
/// What a trainer fails with.
pub async fn compare_replicas(
    device: &mut impl Replicated,
    model: MusicTransformer,
    case: &Case,
) -> Result<f32, Box<dyn std::error::Error>> {
    let history = max_history(model.config());
    let mut cpu = CpuTrainer::new(model, None)?;
    let examples = [example(case.chunk, 0), example(case.chunk, history)];
    let chunks = [
        chunk_of(&examples[0], 0, None),
        chunk_of(&examples[1], history, None),
    ];
    let mut worst = 0.0f32;
    for _ in 0..3 {
        let reference = cpu.step_batch(&chunks, 1e-4).await?;
        let other = device.step_batch(&chunks, 1e-4).await?;
        for ((loss, state), (other_loss, other_state)) in reference.iter().zip(&other) {
            worst = worst.max(difference(&[*loss], &[*other_loss], 1.0));
            worst = worst.max(difference(state, other_state, 1.0));
        }
        if !device.replicas_match().await? {
            return Ok(f32::INFINITY);
        }
    }
    let (model, optimizer) = cpu.snapshot().await?;
    let (other_model, other_optimizer) = device.snapshot().await?;
    worst = worst.max(difference(model.weights(), other_model.weights(), 1.0));
    let floor = f32::MIN_POSITIVE;
    worst = worst.max(difference(&optimizer.first, &other_optimizer.first, floor));
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_verdict_is_logged_as_it_is_recorded() {
        let mut lines = Vec::new();
        let mut log = |line: &str| lines.push(line.to_owned());
        assert!(judge(&mut log, "a", "kernel", 0.5, 0.5).passed);
        assert!(!judge(&mut log, "b", "kernel", f32::INFINITY, 0.5).passed);
        assert!(lines[0].starts_with("a, kernel: PASS"));
        assert!(lines[1].starts_with("b, kernel: FAIL"));
    }

    #[test]
    fn a_difference_is_relative_and_never_hidden() {
        assert_eq!(
            difference(&[2.0, 4.0], &[2.0, 3.0], 1e-3).to_bits(),
            0.25f32.to_bits()
        );
        assert!(difference(&[1.0], &[f32::NAN], 1e-3).is_infinite());
        assert!(difference(&[1.0], &[], 1e-3).is_infinite());
    }
}
