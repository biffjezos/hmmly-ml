//! The device against the CPU reference, on any adapter there is. One test,
//! so that one device is at work at a time.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Instant;

use hmmly_ml_llm::config::{LayerSharing, ModelConfig};
use hmmly_ml_llm::generate::{Advance, CpuDecoder, Decoder};
use hmmly_ml_llm::model::ModelWeights;
use hmmly_ml_llm::train::{Teacher, TrainConfig, Trainer};
use hmmly_ml_ops::Activation;
use hmmly_ml_wgpu::test_device::gpu;
use pollster::block_on;

use crate::{WgpuDecoder, WgpuModel, WgpuTrainer};

/// A small model with grouped queries, a window and a repeated core.
fn config(activation: Activation) -> ModelConfig {
    ModelConfig {
        num_layers: 3,
        hidden_dim: 16,
        num_heads: 4,
        num_kv_heads: 2,
        context_len: 10,
        local_window: 4,
        activation,
        layer_sharing: LayerSharing::RecurrentCore {
            prelude_layers: 1,
            coda_layers: 0,
            core_loop_min: 1,
            core_loop_max: 2,
        },
        ..ModelConfig::default()
    }
}

fn close(what: &str, found: f32, expected: f32, tolerance: f32) {
    let limit = tolerance * expected.abs().max(1.0);
    assert!(
        (found - expected).abs() <= limit,
        "{what}: {found} {expected}"
    );
}

/// Ids that repeat within a window, so that the lookup's gradient adds up.
fn batch(config: &ModelConfig, seed: u32) -> (Vec<u32>, Vec<u32>) {
    let len = 2 * u32::try_from(config.context_len).unwrap();
    let ids: Vec<u32> = (0..=len).map(|i| (i * 7 + seed) % 11 + 97).collect();
    (ids[..len as usize].to_vec(), ids[1..].to_vec())
}

/// Some steps on both, the last few with a teacher.
fn training(config: &ModelConfig) {
    let weights = ModelWeights::init(config, 3).unwrap();
    let train = TrainConfig {
        lr: 1e-2,
        warmup_steps: 1,
        total_steps: 20,
        ..TrainConfig::default()
    };
    let mut cpu = Trainer::resume(*config, weights.clone(), None, 0, 5).unwrap();
    let mut device = block_on(WgpuTrainer::on(gpu(), *config, &weights, None, 0, 5)).unwrap();
    let small = ModelConfig {
        num_layers: 1,
        layer_sharing: LayerSharing::Off,
        ..*config
    };
    let teacher = || Teacher {
        weights: ModelWeights::init(&small, 4).unwrap(),
        config: small,
        alpha: 0.6,
        temperature: 2.0,
    };
    for step in 0..5 {
        if step == 3 {
            cpu.set_teacher(teacher()).unwrap();
            block_on(device.set_teacher(&teacher())).unwrap();
        }
        let (inputs, targets) = batch(config, step);
        let expected = cpu.train_step(&inputs, &targets, &train).unwrap();
        let found = block_on(device.train_step(&inputs, &targets, &train)).unwrap();
        close("loss", found.loss, expected.loss, 1e-4);
        close("norm", found.grad_norm, expected.grad_norm, 1e-3);
    }
    let found = block_on(device.weights()).unwrap();
    let pairs = found.tensors().zip(cpu.weights().tensors());
    for (index, (found, expected)) in pairs.enumerate() {
        for (&found, &expected) in found.iter().zip(expected) {
            close(&format!("weight of tensor {index}"), found, expected, 2e-3);
        }
    }
    let state = block_on(device.optimizer()).unwrap();
    assert_eq!(state.step, cpu.optimizer().step);
    for (&found, &expected) in state.first.iter().zip(&cpu.optimizer().first) {
        close("moment", found, expected, 2e-3);
    }
    let (inputs, targets) = batch(config, 9);
    let loss = block_on(device.loss(&inputs, &targets)).unwrap();
    assert!(loss.is_finite() && loss > 0.0);
}

/// The timed paths: a profiled step is a training step, and the others change
/// nothing.
fn profiling(config: &ModelConfig) {
    let config = ModelConfig {
        layer_sharing: LayerSharing::Off,
        ..*config
    };
    let weights = ModelWeights::init(&config, 3).unwrap();
    let train = TrainConfig {
        lr: 1e-2,
        warmup_steps: 1,
        total_steps: 20,
        ..TrainConfig::default()
    };
    let start = Instant::now();
    let mut clock = || start.elapsed().as_secs_f64() * 1000.0;
    let new = || block_on(WgpuTrainer::on(gpu(), config, &weights, None, 0, 5)).unwrap();
    let (inputs, targets) = batch(&config, 1);

    let mut plain = new();
    let expected = block_on(plain.train_step(&inputs, &targets, &train)).unwrap();
    let expected_weights = block_on(plain.weights()).unwrap();
    let held = plain.allocated_bytes();
    // The weights, their gradients and two moments, four bytes each, at least.
    assert!(held >= 16 * weights.param_count() as u64, "{held}");
    drop(plain);

    let mut timed = new();
    let ms = block_on(timed.bench_step(&inputs, &targets, &mut clock)).unwrap();
    assert!(ms > 0.0);
    let kernels = block_on(timed.profile_kernels(1, &mut clock)).unwrap();
    assert!(kernels.len() == 14 && kernels.iter().all(|k| k.ms_each >= 0.0));
    assert_eq!(timed.steps(), 0);
    assert_eq!(block_on(timed.optimizer()).unwrap().step, 0);
    assert!(
        block_on(timed.weights())
            .unwrap()
            .tensors()
            .eq(weights.tensors())
    );
    assert_eq!(timed.allocated_bytes(), held);

    let profile = block_on(timed.profile_step(&inputs, &targets, &train, &mut clock)).unwrap();
    close("profiled loss", profile.report.loss, expected.loss, 1e-6);
    assert_eq!(timed.steps(), 1);
    assert!(profile.dispatches > 0 && profile.submits > 0);
    let p = profile.phases;
    let parts = p.zero + p.forward + p.loss + p.backward + p.reduce + p.readback + p.adam;
    assert!((parts - p.total).abs() < 1e-6, "{p:?}");
    // What the runs before it left behind would show here.
    let found = block_on(timed.weights()).unwrap();
    for (found, expected) in found.tensors().zip(expected_weights.tensors()) {
        for (&found, &expected) in found.iter().zip(expected) {
            close("weight after the timed runs", found, expected, 1e-6);
        }
    }

    // A run that never ends, here by a clock that panics, leaves zeros for
    // moments: the trainer refuses to go on.
    let mut stops = || panic!("the clock stops");
    let cut = catch_unwind(AssertUnwindSafe(|| {
        block_on(timed.bench_step(&inputs, &targets, &mut stops))
    }));
    assert!(cut.is_err());
    let refused = block_on(timed.train_step(&inputs, &targets, &train));
    assert!(matches!(refused, Err(crate::WgpuError::Broken)));

    block_on(timed.set_teacher(&Teacher {
        weights: weights.clone(),
        config,
        alpha: 0.5,
        temperature: 2.0,
    }))
    .unwrap();
    assert!(timed.allocated_bytes() > held);
    timed.clear_teacher();
    assert_eq!(timed.allocated_bytes(), held);
}

/// Past the end of the context, so that the cache is rebuilt. Twice on one
/// uploaded model, the second time over what the first left in it.
fn decoding(config: &ModelConfig) {
    let weights = Arc::new(ModelWeights::init(config, 8).unwrap());
    let mut model = block_on(WgpuModel::on(gpu(), weights.clone(), *config)).unwrap();
    for prompt in [[97, 98, 99].as_slice(), &[104, 101]] {
        let mut cpu = CpuDecoder::new(&weights, config, prompt, None).unwrap();
        let mut device = block_on(WgpuDecoder::new(&mut model, prompt, None)).unwrap();
        for token in (100..115).map(Some).chain([None]) {
            assert_eq!(cpu.tokens(), device.tokens());
            for (&found, &expected) in device.logits().iter().zip(cpu.logits()) {
                close(
                    &format!("logit at {} {token:?}", cpu.tokens().len()),
                    found,
                    expected,
                    1e-3,
                );
            }
            let Some(token) = token else { break };
            cpu.advance(token).unwrap();
            block_on(device.advance(token)).unwrap();
        }
    }
}

#[test]
fn the_device_agrees_with_the_cpu() {
    for activation in [Activation::SwiGlu, Activation::SquaredRelu] {
        let config = config(activation);
        training(&config);
        decoding(&config);
        profiling(&config);
    }
    // Per-layer embeddings are written with, not trained.
    let with_ple = ModelConfig {
        use_ple: true,
        ..config(Activation::GeGlu)
    };
    decoding(&with_ple);
    let weights = ModelWeights::init(&with_ple, 3).unwrap();
    let refused = block_on(WgpuTrainer::on(gpu(), with_ple, &weights, None, 0, 5));
    assert!(matches!(refused, Err(crate::WgpuError::Unsupported(_))));
}
