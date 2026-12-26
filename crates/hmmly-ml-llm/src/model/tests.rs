use hmmly_ml_ops::{Activation, cross_entropy};

use super::*;
use crate::config::LayerSharing;

const TOKENS: [u32; 5] = [5, 12, 200, 3, 65];
const TARGETS: [u32; 5] = [12, 200, 3, 65, 9];

/// Tiny, with fewer key/value heads than query heads (grouped queries) and a
/// window shorter than the sequence.
fn base() -> ModelConfig {
    ModelConfig {
        num_layers: 2,
        hidden_dim: 8,
        num_heads: 2,
        num_kv_heads: 1,
        context_len: 6,
        local_window: 4,
        ..ModelConfig::default()
    }
}

/// Every weight layout: a per-layer embedding, each activation, shared
/// weights and a recurrent core.
fn configs() -> [ModelConfig; 5] {
    let [_, geglu, squared_relu] = Activation::ALL;
    [
        ModelConfig {
            use_ple: true,
            ..base()
        },
        ModelConfig {
            activation: geglu,
            ..base()
        },
        ModelConfig {
            activation: squared_relu,
            ..base()
        },
        ModelConfig {
            num_layers: 4,
            layer_sharing: LayerSharing::UniformGroups { unique_layers: 2 },
            ..base()
        },
        ModelConfig {
            num_layers: 5,
            layer_sharing: LayerSharing::RecurrentCore {
                prelude_layers: 1,
                coda_layers: 1,
                core_loop_min: 1,
                core_loop_max: 3,
            },
            ..base()
        },
    ]
}

fn loss_and_gradients(weights: &ModelWeights, config: &ModelConfig) -> (f32, Gradients) {
    let layout = config.layer_layout(None);
    let (logits, cache) = forward(weights, config, &TOKENS, &layout).unwrap();
    let (loss, d_logits) =
        cross_entropy(&logits, &TARGETS, TOKENS.len(), config.vocab_size).unwrap();
    let mut grads = Gradients::zeros(config).unwrap();
    backward_into(weights, config, &cache, &d_logits, &mut grads).unwrap();
    (loss, grads)
}

#[test]
fn every_tensor_passes_the_gradient_check() {
    for config in configs() {
        let weights = ModelWeights::init(&config, 7).unwrap();
        let (_, grads) = loss_and_gradients(&weights, &config);
        for (tensor, gradient) in grads.tensors().enumerate() {
            if gradient.is_empty() {
                continue;
            }
            // The largest gradient of the tensor: a wrong one shows there.
            let index = (0..gradient.len())
                .max_by(|&a, &b| gradient[a].abs().total_cmp(&gradient[b].abs()))
                .unwrap();
            let loss_at = |delta: f32| {
                let mut moved = weights.clone();
                moved.tensors_mut().nth(tensor).unwrap()[index] += delta;
                loss_and_gradients(&moved, &config).0
            };
            // A small step: the norm of a fresh, small embedding row bends
            // the loss sharply.
            let numeric = (loss_at(2e-4) - loss_at(-2e-4)) / 4e-4;
            let analytic = gradient[index];
            let scale = analytic.abs().max(numeric.abs()).max(0.1);
            assert!(
                (analytic - numeric).abs() / scale < 5e-2,
                "{config:?} tensor {tensor}[{index}]: analytic={analytic} numeric={numeric}"
            );
        }
    }
}

/// Loss, gradient norm and two logits of a decode step after the prompt, as
/// scriptonait's `llm-core` (ae13d55) gives them for the same seed.
#[test]
fn gives_scriptonaits_values() {
    let expected = [
        (8296, [5.571_006, 3.113_381_6, 0.035_525_437, 0.064_079_024]),
        (
            4072,
            [5.594_310_3, 4.480_038_6, 0.049_821_667, -0.019_155_543],
        ),
        (
            3560,
            [5.597_073_6, 4.026_727_7, 0.020_878_848, -0.026_396_688],
        ),
        (
            4072,
            [5.567_935, 2.401_320_7, -0.037_434_306, -0.040_704_433],
        ),
    ];
    for (config, (params, values)) in configs().into_iter().zip(expected) {
        let weights = ModelWeights::init(&config, 7).unwrap();
        assert_eq!(weights.param_count(), params);
        assert_eq!(config.param_count(), params as u64);
        let (loss, grads) = loss_and_gradients(&weights, &config);
        let norm = grads.tensors().flatten().map(|g| g * g).sum::<f32>().sqrt();
        let layout = config.layer_layout(None);
        let (_, mut cache) = prefill(&weights, &config, &TOKENS, &layout).unwrap();
        let logits = decode_step(&weights, &config, &mut cache, 9).unwrap();
        for (got, want) in [loss, norm, logits[0], logits[9]].into_iter().zip(values) {
            assert!(
                (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                "{config:?}: {got} != {want}"
            );
        }
    }
}

/// A decode step computes what the whole-sequence pass computes for the last
/// row, past the point where the window drops keys.
#[test]
fn decoding_agrees_with_the_whole_sequence() {
    let tokens = [5, 12, 200, 3, 65, 9];
    for config in configs() {
        let weights = ModelWeights::init(&config, 3).unwrap();
        for loops in [1, 3] {
            let layout = config.layer_layout(Some(loops));
            let (whole, _) = forward(&weights, &config, &tokens, &layout).unwrap();
            let (first, mut cache) = prefill(&weights, &config, &tokens[..2], &layout).unwrap();
            let mut rows = first;
            for &token in &tokens[2..] {
                rows = decode_step(&weights, &config, &mut cache, token).unwrap();
            }
            assert_eq!(cache.position(), tokens.len());
            assert_eq!(cache.tokens(), tokens);
            let (keys, values) = cache.keys_and_values(0).unwrap();
            assert_eq!(keys.len(), config.effective_window() * config.kv_dim());
            assert_eq!(values.len(), keys.len());
            for (got, want) in rows.iter().zip(&whole[whole.len() - config.vocab_size..]) {
                assert!((got - want).abs() < 1e-4, "{config:?}: {got} != {want}");
            }
            assert_eq!(
                decode_step(&weights, &config, &mut cache, 1),
                Err(ModelError::Length {
                    tokens: 7,
                    context_len: 6
                })
            );
        }
    }
}

#[test]
fn bad_input_is_an_error() {
    let config = base();
    let weights = ModelWeights::init(&config, 1).unwrap();
    let layout = config.layer_layout(None);
    let refused = |weights: &ModelWeights, tokens: &[u32]| {
        forward(weights, &config, tokens, &layout)
            .map(|(logits, _)| logits)
            .unwrap_err()
    };
    assert!(matches!(refused(&weights, &[]), ModelError::Length { .. }));
    assert!(matches!(
        refused(&weights, &[1; 7]),
        ModelError::Length { .. }
    ));
    assert!(matches!(
        refused(&weights, &[1, 264]),
        ModelError::Token { id: 264, .. }
    ));
    let mut short = weights.clone();
    short.layers[1].wq.pop();
    assert_eq!(refused(&short, &TOKENS), ModelError::Shape);
    short.layers.pop();
    assert_eq!(refused(&short, &TOKENS), ModelError::Shape);

    // A layout of a deeper model does not fit these weights.
    let deeper = ModelConfig {
        num_layers: 4,
        ..config
    };
    assert_eq!(
        forward(&weights, &config, &TOKENS, &deeper.layer_layout(None))
            .err()
            .unwrap(),
        ModelError::Shape
    );
}

#[test]
fn a_shape_too_large_to_allocate_is_an_error() {
    let config = ModelConfig {
        num_layers: 1,
        hidden_dim: 1 << 24,
        num_heads: 16,
        num_kv_heads: 16,
        ..ModelConfig::default()
    };
    assert!(config.validate().is_ok());
    assert!(matches!(
        ModelWeights::zeros(&config),
        Err(ModelError::Shape | ModelError::Op(OpError::Allocation))
    ));
}
