//! The check of the installed cards: the CUDA engine against the CPU
//! reference on random models, and the speed of generation. It reads no
//! files and needs no network; its lines hold only the cards' names, sizes
//! and results, so they can go into a log.

use std::ops::ControlFlow;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use hmmly_compute::ComputeDevice;
use hmmly_compute_cuda::{CudaRuntime, device_count};
use hmmly_ml_audio::artifact::FullSongModel;
use hmmly_ml_audio::config::{
    ARCHITECTURE_ID, CODEBOOK_SIZE, CODEBOOKS, CODEC_FORMAT_VERSION, CODEC_ID, FRAME_RATE,
    GeneratorConfig, Precision, SAMPLE_RATE,
};
use hmmly_ml_audio::generate::{CpuEngine, Engine, GenerateOptions, generate, max_history};
use hmmly_ml_audio::model::{BOS, Frame};
use hmmly_ml_llm_ops::Rng;

use crate::CudaEngine;

/// The models compared: a small one, sizes that are no multiple of a tile,
/// and one whose attention crosses several blocks of keys.
const CASES: [Case; 3] = [
    Case {
        name: "small",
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
        layers: 2,
        hidden: 128,
        heads: 2,
        ffn: 256,
        context: 600,
        chunk: 20,
        memory: 40,
    },
];

/// Largest allowed difference, relative to the largest reference value.
const TOLERANCE: f32 = 1e-3;

struct Case {
    name: &'static str,
    layers: usize,
    hidden: usize,
    heads: usize,
    ffn: usize,
    context: usize,
    chunk: usize,
    memory: usize,
}

fn model(case: &Case) -> Result<FullSongModel, Box<dyn std::error::Error>> {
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
        precision: Precision::Float32,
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
    Ok(FullSongModel::from_weights("gpu-check", config, weights)?)
}

fn difference(reference: &[f32], other: &[f32]) -> f32 {
    if reference.len() != other.len() {
        return f32::INFINITY;
    }
    let largest = reference.iter().fold(1.0, |m: f32, v| m.max(v.abs()));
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
fn compare(runtime: &CudaRuntime, case: &Case) -> Result<f32, Box<dyn std::error::Error>> {
    let model = model(case)?;
    let mut cpu = CpuEngine::new(&model);
    let mut gpu = CudaEngine::new(runtime, &model)?;
    let frame = |i: usize| -> Frame {
        std::array::from_fn(|book| u16::try_from((i * 31 + book * 257) % 1024).unwrap_or(0))
    };
    let mut frames: Vec<Frame> = (0..max_history(model.config())).map(frame).collect();
    frames.push([BOS; CODEBOOKS]);

    let state: Vec<f32> = (0..case.memory * case.hidden)
        .map(|i| if i % 3 == 0 { 1.5 } else { -0.5 })
        .collect();
    let mut worst = 0.0f32;
    for state in [None, Some(state.as_slice())] {
        let mut a = cpu.start(state, &frames)?;
        let mut b = gpu.start(state, &frames)?;
        worst = worst.max(difference(&a, &b));
        for step in 0..case.chunk {
            let last = |rows: &[f32]| rows[rows.len() - case.hidden..].to_vec();
            let row = last(&a);
            for (x, y) in cpu.logits(&row)?.iter().zip(&gpu.logits(&row)?) {
                worst = worst.max(difference(x, y));
            }
            a = cpu.step(frame(step))?;
            b = gpu.step(frame(step))?;
            worst = worst.max(difference(&a, &b));
        }
    }
    Ok(worst)
}

/// Frames per second while generating a few seconds with the default preset.
fn speed(
    runtime: &CudaRuntime,
    log: &mut dyn FnMut(&str),
) -> Result<f64, Box<dyn std::error::Error>> {
    let case = Case {
        name: "speed",
        layers: 12,
        hidden: 768,
        heads: 12,
        ffn: 3072,
        context: 4500,
        chunk: 300,
        memory: 256,
    };
    let model = model(&case)?;
    let mut engine = CudaEngine::new(runtime, &model)?;
    let options = GenerateOptions {
        seconds: 8,
        temperature: 1.0,
        top_k: 100,
        seed: 1,
    };
    let started = Instant::now();
    let mut frames = 0;
    generate(&mut engine, options, &AtomicBool::new(false), |chunk| {
        frames += chunk.len();
        log(&format!(
            "  {frames} frames after {:.1} s",
            started.elapsed().as_secs_f64()
        ));
        ControlFlow::Continue(())
    })?;
    Ok(f64::from(u32::try_from(frames)?) / started.elapsed().as_secs_f64())
}

/// Checks one card and returns whether every comparison passed.
fn check_card(ordinal: u32, log: &mut dyn FnMut(&str)) -> Result<bool, Box<dyn std::error::Error>> {
    let runtime = CudaRuntime::new(ordinal)?;
    let (major, minor) = runtime.capability();
    let info = runtime.info();
    let memory = info
        .total_memory_bytes
        .map_or_else(|| "unknown".to_owned(), |b| format!("{} MiB", b >> 20));
    log(&format!(
        "device {ordinal}: {} (sm_{major}{minor}, memory {memory})",
        info.name
    ));
    let mut passed = true;
    for case in &CASES {
        let worst = compare(&runtime, case)?;
        let ok = worst <= TOLERANCE;
        passed &= ok;
        log(&format!(
            "{}: {} (largest difference {worst:e})",
            case.name,
            if ok { "PASS" } else { "FAIL" }
        ));
    }
    log(&format!(
        "speed: 12 layers, width 768, context 4500 (real time needs {FRAME_RATE} frames/s)"
    ));
    let speed = speed(&runtime, log)?;
    log(&format!("speed: {speed:.0} frames/s"));
    Ok(passed)
}

/// Checks every installed NVIDIA card, handing each line of the report to
/// `log`, and returns whether there is a card and all of them passed. It
/// takes a while and the cards' memory, so run nothing else on them.
pub fn check_all(log: &mut dyn FnMut(&str)) -> bool {
    let passed = match device_count() {
        Ok(0) => {
            log("no NVIDIA card found");
            false
        }
        Ok(count) => (0..count).fold(true, |passed, ordinal| {
            let card = check_card(ordinal, log).unwrap_or_else(|error| {
                log(&format!("device {ordinal}: ERROR: {error}"));
                false
            });
            passed && card
        }),
        Err(error) => {
            log(&format!("ERROR: {error}"));
            false
        }
    };
    log(if passed {
        "RESULT: PASS"
    } else {
        "RESULT: FAIL"
    });
    passed
}
