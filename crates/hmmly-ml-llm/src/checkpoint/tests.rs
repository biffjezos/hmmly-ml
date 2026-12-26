use hmmly_tokenizer::BASE_VOCAB_SIZE;

use super::*;
use crate::config::{Activation, LayerSharing};
use crate::model::ModelError;

fn config() -> ModelConfig {
    ModelConfig {
        num_layers: 2,
        hidden_dim: 8,
        num_heads: 2,
        num_kv_heads: 1,
        context_len: 8,
        local_window: 4,
        rope_theta: 50_000.0,
        ..ModelConfig::default()
    }
}

fn tokenizer() -> Tokenizer {
    Tokenizer::byte_level()
}

const STATE: TrainingState = TrainingState {
    step: 4242,
    tokens_seen: 9_000_000,
    planned_steps: 23_000,
    plateau_scale: 0.5,
};

fn pack(config: &ModelConfig, dtype: DType) -> ModelArtifact {
    let weights = ModelWeights::init(config, 5).unwrap();
    pack_model("m", 1, config, &weights, &tokenizer(), &STATE, dtype).unwrap()
}

#[test]
fn a_model_comes_back_from_its_file() {
    let shared = [
        LayerSharing::Off,
        LayerSharing::UniformGroups { unique_layers: 1 },
        LayerSharing::RecurrentCore {
            prelude_layers: 0,
            coda_layers: 0,
            core_loop_min: 1,
            core_loop_max: 2,
        },
    ];
    for (layer_sharing, activation) in shared.into_iter().zip(Activation::ALL) {
        let config = ModelConfig {
            layer_sharing,
            activation,
            use_ple: true,
            ..config()
        };
        let weights = ModelWeights::init(&config, 5).unwrap();
        let file = pack(&config, DType::F32).into_bytes().unwrap();
        let read = unpack_model(&ModelArtifact::decode(&file).unwrap()).unwrap();
        assert_eq!(read.config, config);
        assert_eq!(read.weights, weights);
        assert_eq!(read.state, STATE);
        assert_eq!(read.dtype, DType::F32);
        assert_eq!(read.tokenizer.to_bytes(), tokenizer().to_bytes());
    }
}

#[test]
fn half_formats_halve_the_weights() {
    let weights = ModelWeights::init(&config(), 5).unwrap();
    let full = pack(&config(), DType::F32);
    for dtype in [DType::Bf16, DType::F16] {
        let half = pack(&config(), dtype);
        let saved = full.payload().len() - half.payload().len();
        assert!(saved.abs_diff(2 * weights.param_count()) < 4, "{saved}");
        let read = unpack_model(&half).unwrap();
        let pairs = weights.tensors().flatten();
        for (a, b) in pairs.zip(read.weights.tensors().flatten()) {
            assert!((a - b).abs() <= a.abs() * 0.01 + 1e-7, "{a} {b}");
        }
    }
}

#[test]
fn what_does_not_fit_is_not_packed() {
    let weights = ModelWeights::init(&config(), 5).unwrap();
    let other = ModelConfig {
        vocab_size: BASE_VOCAB_SIZE + 1,
        ..config()
    };
    let wider = ModelWeights::init(&other, 5).unwrap();
    let tok = tokenizer();
    let narrow = config();
    let pack =
        |config, weights, state| pack_model("m", 1, config, weights, &tok, state, DType::F32).err();
    assert!(matches!(
        pack(&other, &wider, &STATE),
        Some(CheckpointError::Vocabulary { .. })
    ));
    assert!(matches!(
        pack(&narrow, &wider, &STATE),
        Some(CheckpointError::Model(ModelError::Shape))
    ));
    let state = TrainingState {
        plateau_scale: f32::NAN,
        ..STATE
    };
    assert!(matches!(
        pack(&narrow, &weights, &state),
        Some(CheckpointError::State)
    ));
}

/// The model's artifact with its payload changed; the envelope hashes anew.
fn changed(model: &ModelArtifact, change: impl FnOnce(&mut Vec<u8>)) -> CheckpointError {
    let mut payload = model.payload().to_vec();
    change(&mut payload);
    let header = model.header();
    unpack_model(&artifact(&header.id, header.version, &header.kind, payload))
        .err()
        .expect("refused")
}

fn replaced(payload: &mut Vec<u8>, from: &str, to: &str) {
    let length = u32::from_le_bytes(payload[..4].try_into().unwrap()) as usize;
    let header = String::from_utf8(payload[4..4 + length].to_vec()).unwrap();
    assert!(header.contains(from), "{header}");
    let header = header.replacen(from, to, 1);
    let mut out = u32::try_from(header.len()).unwrap().to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&payload[4 + length..]);
    *payload = out;
}

#[test]
fn a_bad_payload_is_refused() {
    let model = pack(&config(), DType::F32);
    for (from, to) in [
        ("\"step\":4242,", ""),
        ("\"step\":", "\"extra\":1,\"step\":"),
        ("\"swiglu\"", "\"xwiglu\""),
        ("\"f32\"", "\"f64\""),
        ("\"kind\":\"off\"", "\"kind\":\"off\",\"unique_layers\":1"),
    ] {
        let error = changed(&model, |p| replaced(p, from, to));
        assert!(matches!(error, CheckpointError::Header), "{to}: {error}");
    }
    assert!(matches!(
        changed(&model, |p| p.truncate(3)),
        CheckpointError::Truncated
    ));
    assert!(matches!(
        changed(&model, |p| p.truncate(p.len() - 1)),
        CheckpointError::Length
    ));
    // A huge shape is refused by its size, before anything is allocated.
    let huge = changed(&model, |p| {
        replaced(p, "\"num_layers\":2", "\"num_layers\":4000000000");
    });
    assert!(matches!(huge, CheckpointError::Length), "{huge}");
    let nan = changed(&model, |p| {
        let end = p.len();
        p[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    });
    assert!(matches!(nan, CheckpointError::NotFinite));
}

#[test]
fn the_optimizer_comes_back_only_for_its_model() {
    let model = pack(&config(), DType::F32);
    let mut state = AdamW::new(ModelWeights::count(&config()).unwrap()).unwrap();
    state.step = 7;
    state.first[3] = 0.5;
    state.second[4] = 0.25;
    let mut file = Vec::new();
    save_optimizer(&state, &model, &mut file).unwrap();
    assert_eq!(load_optimizer(&model, &file[..]).unwrap(), state);
    let other = pack(&config(), DType::Bf16);
    assert!(matches!(
        load_optimizer(&other, &file[..]),
        Err(CheckpointError::OtherModel)
    ));
    assert!(matches!(
        load_optimizer(&model, &file[..file.len() - 1]),
        Err(CheckpointError::Optimizer(_))
    ));
    state.second.pop();
    assert!(matches!(
        save_optimizer(&state, &model, &mut file),
        Err(CheckpointError::Length)
    ));
}
