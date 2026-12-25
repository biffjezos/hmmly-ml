//! The check of the installed cards: the CUDA engine, trainer and `EnCodec`
//! against the CPU reference on random models, and their speed. It reads no files, takes no input and needs no network. Its [`Report`] and the lines it
//! logs hold only the cards' names, sizes, results and error texts.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use hmmly_audio::Planar;
use hmmly_compute::ComputeDevice;
use hmmly_compute_cuda::{CudaRuntime, device_count};
use hmmly_ml_audio::artifact::MusicTransformer;
use hmmly_ml_audio::codec::{EncodecDecoder, EncodecEncoder, SAMPLES_PER_FRAME, SEGMENT_FRAMES};
use hmmly_ml_audio::config::{
    ARCHITECTURE_ID, CODEBOOK_SIZE, CODEBOOKS, CODEC_FORMAT_VERSION, CODEC_ID, FRAME_RATE,
    GeneratorConfig, Precision, SAMPLE_RATE,
};
use hmmly_ml_audio::generate::{CpuEngine, Engine, GenerateOptions, generate, max_history};
use hmmly_ml_audio::model::{BOS, Frame};
use hmmly_ml_audio::spectral::{self, Frames, Preprocessing};
use hmmly_ml_audio::train::{Chunk, CpuTrainer, Example, TrainEngine, TrainError};
use hmmly_ml_llm_ops::Rng;

use crate::{
    CudaEncodecDecoder, CudaEncodecEncoder, CudaEngine, CudaTrainer, Matmul, SpectralEngine,
};

/// What one comparison with the CPU reference found.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseReport {
    /// Which model.
    pub name: &'static str,
    /// Who computed the matrix products.
    pub matmul: Matmul,
    /// The largest difference, relative to the largest reference value.
    pub difference: f32,
    /// Whether the difference is within the tolerance.
    pub passed: bool,
}

/// The check of one card.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CardReport {
    /// The driver's number of the card.
    pub ordinal: u32,
    /// The card's name; empty if it could not be opened.
    pub name: String,
    /// The kernel class, for example `pascal`.
    pub class: Option<&'static str>,
    /// Total memory in bytes.
    pub memory_bytes: Option<u64>,
    /// The choices of matrix products the card offers.
    pub matmuls: Vec<Matmul>,
    /// The comparisons that ran.
    pub cases: Vec<CaseReport>,
    /// Frames generated per second with the default preset.
    pub frames_per_second: Option<f64>,
    /// Seconds for one training step on a full chunk with the default preset.
    pub seconds_per_step: Option<f64>,
    /// The speeds with each cuBLAS choice the card offers.
    pub cublas_speeds: Vec<CublasSpeed>,
    /// Seconds to encode one second of audio with `EnCodec`.
    pub encode_seconds: Option<f64>,
    /// Seconds to decode one second of audio with `EnCodec`.
    pub decode_seconds: Option<f64>,
    /// What stopped the check of this card.
    pub error: Option<String>,
}

impl CardReport {
    /// Whether every comparison ran and passed and every speed was measured.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.error.is_none()
            && self.cases.len()
                == COMPARISONS * self.matmuls.len()
                    + 2 * half_runs(&self.matmuls).count()
                    + REPLICAS.len()
                    + 1
            && self.cublas_speeds.len() + 1 == self.matmuls.len()
            && self.cases.iter().all(|case| case.passed)
            && self.frames_per_second.is_some()
            && self.seconds_per_step.is_some()
            && self.encode_seconds.is_some()
            && self.decode_seconds.is_some()
    }
}

/// The speeds of the default preset with one cuBLAS choice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CublasSpeed {
    /// Who computed the matrix products.
    pub matmul: Matmul,
    /// Frames generated per second.
    pub frames_per_second: f64,
    /// Seconds for one training step on a full chunk.
    pub seconds_per_step: f64,
    /// Seconds to encode one second of audio with `EnCodec`.
    pub encode_seconds: f64,
    /// Seconds to decode one second of audio with `EnCodec`.
    pub decode_seconds: f64,
}

/// The check of all installed cards.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Report {
    /// One entry per card that was started.
    pub cards: Vec<CardReport>,
    /// Training across all cards at once, if there are several.
    pub together: Vec<CaseReport>,
    /// Why no card could be listed.
    pub error: Option<String>,
    /// Whether the check was cancelled before it finished.
    pub cancelled: bool,
}

impl Report {
    /// Whether there is a card and every card passed, with nothing cancelled.
    #[must_use]
    pub fn passed(&self) -> bool {
        !self.cancelled
            && self.error.is_none()
            && !self.cards.is_empty()
            && self.cards.iter().all(CardReport::passed)
            && self.together.len()
                == if self.cards.len() > 1 {
                    REPLICAS.len()
                } else {
                    0
                }
            && self.together.iter().all(|case| case.passed)
    }
}

/// The models compared: a small one, sizes that are no multiple of a tile,
/// and one whose attention crosses several blocks of keys.
const CASES: [Case; 3] = [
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

/// For each choice of matrix products: every case's inference and training,
/// and `EnCodec`'s encoder and decoder.
const COMPARISONS: usize = 2 * CASES.len() + 2;

/// The name of the Spectral model's comparison, which has no matrix products.
const SPECTRAL: &str = "spectral";

/// The models two replicas are trained with, each with its comparison's name
/// on one card and across the cards.
const REPLICAS: [(Precision, &str, &str); 2] = [
    (Precision::Float32, "two replicas", "all cards"),
    (
        Precision::Float16,
        "two replicas, fp16 model",
        "all cards, fp16 model",
    ),
];

/// The half formats a model may be held in, each with the names of its two
/// comparisons. Every card runs both, whichever its class would pick.
const HALVES: [(Precision, &str, &str); 2] = [
    (Precision::Float16, "fp16 model", "training, fp16 model"),
    (Precision::Bfloat16, "bf16 model", "training, bf16 model"),
];

/// The half models to compare and who computes their products: the own
/// kernels, and cuBLAS in the same format where the card has it.
fn half_runs(
    matmuls: &[Matmul],
) -> impl Iterator<Item = ((Precision, &'static str, &'static str), Matmul)> {
    HALVES.into_iter().flat_map(move |half| {
        matmuls
            .iter()
            .copied()
            .filter(move |&matmul| {
                matmul == Matmul::Kernel || matmul.half_format() == Some(half.0.dtype())
            })
            .map(move |matmul| (half, matmul))
    })
}

/// Largest allowed difference, relative to the largest reference value.
const TOLERANCE: f32 = 1e-3;

/// The same with TF32 and half matrix products, whose factors keep three or
/// four digits.
const COARSE_TOLERANCE: f32 = 3e-2;

struct Case {
    name: &'static str,
    /// The name of its training comparison.
    training: &'static str,
    layers: usize,
    hidden: usize,
    heads: usize,
    ffn: usize,
    context: usize,
    chunk: usize,
    memory: usize,
}

fn model(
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

/// The largest difference relative to the largest reference value, but to no
/// less than `floor`.
fn difference(reference: &[f32], other: &[f32], floor: f32) -> f32 {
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

/// Two chunks, the second with a state, then a few single frames with scores.
async fn compare(
    runtime: &CudaRuntime,
    case: &Case,
    precision: Precision,
    matmul: Matmul,
) -> Result<f32, Box<dyn std::error::Error>> {
    let model = model(case, precision)?;
    let mut cpu = CpuEngine::new(&model);
    let mut gpu = CudaEngine::with_matmul(runtime, &model, matmul)?;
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

/// A made-up frame of codes.
fn frame(i: usize) -> Frame {
    std::array::from_fn(|book| u16::try_from((i * 31 + book * 257) % 1024).unwrap_or(0))
}

/// A full chunk of made-up codes after `history` earlier frames.
fn example(chunk: usize, history: usize) -> Example {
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

fn chunk_of(example: &Example, history: usize, state: Option<Vec<f32>>) -> Chunk<'_> {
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
async fn one_step(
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
/// weights.
async fn compare_training(
    runtime: &CudaRuntime,
    case: &Case,
    precision: Precision,
    matmul: Matmul,
) -> Result<f32, Box<dyn std::error::Error>> {
    let model = model(case, precision)?;
    let history = max_history(model.config());
    let mut cpu = CpuTrainer::new(model.clone(), None)?;
    let mut gpu = CudaTrainer::with_matmul(std::slice::from_ref(runtime), model, None, matmul)?;
    let mut worst = 0.0f32;
    let mut state = None;
    for history in [0, history] {
        let example = example(case.chunk, history);
        let chunk = chunk_of(&example, history, state);
        let (loss, next) = one_step(&mut cpu, &chunk).await?;
        let (other, other_next) = one_step(&mut gpu, &chunk).await?;
        worst = worst.max(difference(&[loss], &[other], 1.0));
        worst = worst.max(difference(&next, &other_next, 1.0));
        let (model, optimizer) = cpu.snapshot().await?;
        let (other_model, other_optimizer) = gpu.snapshot().await?;
        worst = worst.max(difference(model.weights(), other_model.weights(), 1.0));
        let floor = f32::MIN_POSITIVE;
        worst = worst.max(difference(&optimizer.first, &other_optimizer.first, floor));
        let (loss, _) = cpu.evaluate(&chunk).await?;
        let (other, _) = gpu.evaluate(&chunk).await?;
        worst = worst.max(difference(&[loss], &[other], 1.0));
        state = Some(next);
    }
    Ok(worst)
}

/// Three steps on a batch of two different chunks, on `cards` and on the CPU:
/// losses, states, weights and first moments, and that every card holds the
/// same. Differences between replicas count as infinite.
async fn compare_replicas(
    cards: &[CudaRuntime],
    case: &Case,
    precision: Precision,
) -> Result<f32, Box<dyn std::error::Error>> {
    let model = model(case, precision)?;
    let history = max_history(model.config());
    let mut cpu = CpuTrainer::new(model.clone(), None)?;
    let mut gpu = CudaTrainer::new(cards, model, None)?;
    let examples = [example(case.chunk, 0), example(case.chunk, history)];
    let chunks = [
        chunk_of(&examples[0], 0, None),
        chunk_of(&examples[1], history, None),
    ];
    let mut worst = 0.0f32;
    for _ in 0..3 {
        let reference = cpu.step_batch(&chunks, 1e-4).await?;
        let other = gpu.step_batch(&chunks, 1e-4).await?;
        for ((loss, state), (other_loss, other_state)) in reference.iter().zip(&other) {
            worst = worst.max(difference(&[*loss], &[*other_loss], 1.0));
            worst = worst.max(difference(state, other_state, 1.0));
        }
        if !gpu.replicas_match()? {
            return Ok(f32::INFINITY);
        }
    }
    let (model, optimizer) = cpu.snapshot().await?;
    let (other_model, other_optimizer) = gpu.snapshot().await?;
    worst = worst.max(difference(model.weights(), other_model.weights(), 1.0));
    let floor = f32::MIN_POSITIVE;
    worst = worst.max(difference(&optimizer.first, &other_optimizer.first, floor));
    Ok(worst)
}

/// Seconds for one training step of `case`'s model on a full chunk after a
/// full history, the longest there is.
async fn training_speed(
    runtime: &CudaRuntime,
    case: &Case,
    matmul: Matmul,
) -> Result<f64, Box<dyn std::error::Error>> {
    let model = model(case, Precision::Float32)?;
    let history = max_history(model.config());
    let state = vec![1.0; case.memory * case.hidden];
    let example = example(case.chunk, history);
    let chunk = chunk_of(&example, history, Some(state));
    let mut trainer = CudaTrainer::with_matmul(std::slice::from_ref(runtime), model, None, matmul)?;
    let started = Instant::now();
    one_step(&mut trainer, &chunk).await?;
    Ok(started.elapsed().as_secs_f64())
}

/// The model the speeds are measured with: the default preset.
const SPEED: Case = Case {
    name: "speed",
    training: "speed",
    layers: 12,
    hidden: 768,
    heads: 12,
    ffn: 3072,
    context: 4500,
    chunk: 300,
    memory: 256,
};

/// Frames per second while generating a few seconds with the default preset,
/// `None` if cancelled.
async fn speed(
    runtime: &CudaRuntime,
    matmul: Matmul,
    cancel: &AtomicBool,
    log: &mut dyn FnMut(&str),
) -> Result<Option<f64>, Box<dyn std::error::Error>> {
    let model = model(&SPEED, Precision::Float32)?;
    let mut engine = CudaEngine::with_matmul(runtime, &model, matmul)?;
    let options = GenerateOptions {
        seconds: 8,
        temperature: 1.0,
        top_k: 100,
        seed: 1,
    };
    let started = Instant::now();
    let mut frames = 0;
    generate(&mut engine, options, cancel, |chunk| {
        frames += chunk.len();
        log(&format!(
            "  {frames} frames after {:.1} s",
            started.elapsed().as_secs_f64()
        ));
        ControlFlow::Continue(())
    })
    .await?;
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    Ok(Some(
        f64::from(u32::try_from(frames)?) / started.elapsed().as_secs_f64(),
    ))
}

/// Logs one comparison and adds it to `card`.
fn record(
    card: &mut CardReport,
    log: &mut dyn FnMut(&str),
    name: &'static str,
    matmul: Matmul,
    difference: f32,
) {
    let half_model = HALVES
        .iter()
        .chain(&REPLICAS[1..])
        .any(|&(_, run, other)| name == run || name == other);
    let tolerance = match matmul {
        Matmul::Kernel | Matmul::CublasF32 if !half_model => TOLERANCE,
        _ => COARSE_TOLERANCE,
    };
    let passed = difference <= tolerance;
    log(&format!(
        "{name}, {}: {} (largest difference {difference:e})",
        matmul.name(),
        if passed { "PASS" } else { "FAIL" }
    ));
    card.cases.push(CaseReport {
        name,
        matmul,
        difference,
        passed,
    });
}

/// `EnCodec` on one second of a made-up tone, with made-up weights of the real
/// sizes: the encoder's output and the decoded audio against the CPU's, and
/// the card's time for each.
async fn check_codec(
    card: &mut CardReport,
    runtime: &CudaRuntime,
    matmul: Matmul,
    log: &mut dyn FnMut(&str),
) -> Result<[f64; 2], Box<dyn std::error::Error>> {
    #[expect(clippy::cast_precision_loss, reason = "a test tone")]
    let wave: Vec<f32> = (0..SEGMENT_FRAMES * SAMPLES_PER_FRAME)
        .map(|i| (i as f32 * 0.0576).sin() * 0.3)
        .collect();
    let audio = Planar::from_channels(vec![wave.clone(), wave])?;
    let encoder = EncodecEncoder::random(1)?;
    let device = CudaEncodecEncoder::with_matmul(runtime, &encoder, matmul)?;
    let reference = encoder.embedding(&audio)?;
    let started = Instant::now();
    let other = device.embedding(&audio)?;
    let encode = started.elapsed().as_secs_f64();
    let floor = f32::MIN_POSITIVE;
    let worst = difference(&reference.data, &other.data, floor);
    record(card, log, "EnCodec encoder", matmul, worst);

    let frames: Vec<Frame> = (0..SEGMENT_FRAMES).map(frame).collect();
    let decoder = EncodecDecoder::random(2)?;
    let device = CudaEncodecDecoder::with_matmul(runtime, &decoder, matmul)?;
    let [left, right] = decoder.decode_segment(&frames)?;
    let started = Instant::now();
    let [other_left, other_right] = device.decode_segment(&frames).await?;
    let decode = started.elapsed().as_secs_f64();
    let worst = difference(&left, &other_left, floor).max(difference(&right, &other_right, floor));
    record(card, log, "EnCodec decoder", matmul, worst);

    log(&format!(
        "EnCodec speed, {}: 1 s of audio encodes in {encode:.2} s and decodes in {decode:.2} s",
        matmul.name()
    ));
    Ok([encode, decode])
}

/// Fills `card` as the checks of one card run.
async fn check_card(
    card: &mut CardReport,
    cancel: &AtomicBool,
    log: &mut dyn FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    let runtime = CudaRuntime::new(card.ordinal)?;
    let (major, minor) = runtime.capability();
    let info = runtime.info();
    card.name.clone_from(&info.name);
    card.memory_bytes = info.total_memory_bytes;
    let memory = card
        .memory_bytes
        .map_or_else(|| "unknown".to_owned(), |b| format!("{} MiB", b >> 20));
    let class = runtime.class()?.name();
    card.class = Some(class);
    log(&format!(
        "device {}: {} (sm_{major}{minor}, class {class}, memory {memory})",
        card.ordinal, card.name
    ));
    card.matmuls = Matmul::available(&runtime)?;
    if card.matmuls == [Matmul::Kernel] {
        log("cuBLAS is not installed: only the own kernel is checked");
    }
    let mut codec_seconds = Vec::new();
    for matmul in card.matmuls.clone() {
        for case in &CASES {
            for (name, training) in [(case.name, false), (case.training, true)] {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let precision = Precision::Float32;
                let difference = if training {
                    compare_training(&runtime, case, precision, matmul).await?
                } else {
                    compare(&runtime, case, precision, matmul).await?
                };
                record(card, log, name, matmul, difference);
            }
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        codec_seconds.push(check_codec(card, &runtime, matmul, log).await?);
    }
    for ((precision, run, training), matmul) in half_runs(&card.matmuls.clone()) {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let difference = compare(&runtime, &CASES[0], precision, matmul).await?;
        record(card, log, run, matmul, difference);
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let difference = compare_training(&runtime, &CASES[0], precision, matmul).await?;
        record(card, log, training, matmul, difference);
    }
    check_once(card, &runtime, cancel, log).await?;
    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    log(&format!(
        "speed: 12 layers, width 768, context 4500 (real time needs {FRAME_RATE} frames/s)"
    ));
    for (matmul, [encode, decode]) in card.matmuls.clone().into_iter().zip(codec_seconds) {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let name = matmul.name();
        let Some(frames) = speed(&runtime, matmul, cancel, log).await? else {
            return Ok(());
        };
        log(&format!("speed, {name}: {frames:.0} frames/s"));
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let seconds = training_speed(&runtime, &SPEED, matmul).await?;
        log(&format!("training speed, {name}: {seconds:.1} s per step"));
        if matmul == Matmul::Kernel {
            card.frames_per_second = Some(frames);
            card.seconds_per_step = Some(seconds);
            card.encode_seconds = Some(encode);
            card.decode_seconds = Some(decode);
        } else {
            card.cublas_speeds.push(CublasSpeed {
                matmul,
                frames_per_second: frames,
                seconds_per_step: seconds,
                encode_seconds: encode,
                decode_seconds: decode,
            });
        }
    }
    Ok(())
}

/// The comparisons that run once on a card, whatever its matrix products.
async fn check_once(
    card: &mut CardReport,
    runtime: &CudaRuntime,
    cancel: &AtomicBool,
    log: &mut dyn FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    let difference = compare_spectral(runtime).await?;
    record(card, log, SPECTRAL, Matmul::Kernel, difference);
    // Two copies of the model on one card run the path of several cards.
    let twice = [
        CudaRuntime::new(card.ordinal)?,
        CudaRuntime::new(card.ordinal)?,
    ];
    for (precision, name, _) in REPLICAS {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let difference = compare_replicas(&twice, &CASES[0], precision).await?;
        record(card, log, name, Matmul::Kernel, difference);
    }
    Ok(())
}

/// The Spectral model trained and played on the card and on the CPU, from the
/// same random frames: the larger difference of the two.
async fn compare_spectral(runtime: &CudaRuntime) -> Result<f32, Box<dyn std::error::Error>> {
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
    let engine = SpectralEngine::new(runtime)?;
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

/// Training with a replica on every card that was checked.
async fn check_together(
    report: &mut Report,
    cancel: &AtomicBool,
    log: &mut dyn FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    let cards = report
        .cards
        .iter()
        .map(|card| CudaRuntime::new(card.ordinal))
        .collect::<Result<Vec<_>, _>>()?;
    for (precision, _, name) in REPLICAS {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let difference = compare_replicas(&cards, &CASES[0], precision).await?;
        let mut card = CardReport::default();
        record(&mut card, log, name, Matmul::Kernel, difference);
        report.together.append(&mut card.cases);
    }
    Ok(())
}

/// Checks every installed NVIDIA card, handing each line of the report to
/// `log` as it happens. Setting `cancel` stops it between comparisons and
/// between generated frames. It blocks for a while and uses the cards'
/// memory, so run nothing else on them.
pub async fn check_all(cancel: &AtomicBool, log: &mut dyn FnMut(&str)) -> Report {
    let mut report = Report::default();
    match device_count() {
        Ok(0) => report.error = Some("no NVIDIA card found".to_owned()),
        Ok(count) => {
            for ordinal in 0..count {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let mut card = CardReport {
                    ordinal,
                    ..CardReport::default()
                };
                if let Err(error) = check_card(&mut card, cancel, log).await {
                    log(&format!("device {ordinal}: ERROR: {error}"));
                    card.error = Some(error.to_string());
                }
                report.cards.push(card);
            }
        }
        Err(error) => report.error = Some(error.to_string()),
    }
    if report.cards.len() > 1
        && !cancel.load(Ordering::Relaxed)
        && let Err(error) = check_together(&mut report, cancel, log).await
    {
        log(&format!("all cards: ERROR: {error}"));
        report.error = Some(error.to_string());
    }
    if let Some(error) = &report.error {
        log(&format!("ERROR: {error}"));
    }
    report.cancelled = cancel.load(Ordering::Relaxed);
    log(if report.cancelled {
        "RESULT: CANCELLED"
    } else if report.passed() {
        "RESULT: PASS"
    } else {
        "RESULT: FAIL"
    });
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_complete_check_of_some_card_passes() {
        let case = |passed| CaseReport {
            name: "c",
            matmul: Matmul::Kernel,
            difference: 0.0,
            passed,
        };
        let card = CardReport {
            matmuls: vec![Matmul::Kernel],
            cases: vec![case(true); COMPARISONS + 7],
            frames_per_second: Some(1.0),
            seconds_per_step: Some(1.0),
            encode_seconds: Some(1.0),
            decode_seconds: Some(1.0),
            ..CardReport::default()
        };
        let report = |card: CardReport| Report {
            cards: vec![card],
            ..Report::default()
        };
        assert!(report(card.clone()).passed());
        assert!(!Report::default().passed());
        let mut failed = card.clone();
        failed.cases[1] = case(false);
        assert!(!report(failed).passed());
        let mut unfinished = card.clone();
        unfinished.cases.pop();
        assert!(!report(unfinished).passed());
        // A card with cuBLAS needs its comparisons and speeds too.
        let mut half = card.clone();
        half.matmuls.push(Matmul::CublasF16);
        assert!(!report(half.clone()).passed());
        // Its own comparisons and the fp16 model's two with it.
        half.cases.extend(vec![case(true); COMPARISONS + 2]);
        assert!(!report(half.clone()).passed());
        half.cublas_speeds.push(CublasSpeed {
            matmul: Matmul::CublasF16,
            frames_per_second: 1.0,
            seconds_per_step: 1.0,
            encode_seconds: 1.0,
            decode_seconds: 1.0,
        });
        assert!(report(half).passed());
        let mut cancelled = report(card);
        cancelled.cancelled = true;
        assert!(!cancelled.passed());
    }
}
