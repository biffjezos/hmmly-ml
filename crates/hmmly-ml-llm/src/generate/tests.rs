use super::*;
use crate::config::ModelConfig;
use crate::model::{ModelError, ModelWeights, forward};

fn config() -> ModelConfig {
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

struct Model(ModelConfig, ModelWeights, Tokenizer);

impl Model {
    fn new() -> Self {
        let weights = ModelWeights::init(&config(), 7).unwrap();
        Self(config(), weights, Tokenizer::byte_level())
    }

    fn write(&self, sampling: Sampling, limits: Limits) -> Generation<'_, CpuDecoder<'_>> {
        let decoder = CpuDecoder::new(&self.1, &self.0, &[104, 105], None).unwrap();
        Generation::new(decoder, &self.2, sampling, limits).unwrap()
    }
}

fn tokens(count: usize) -> Limits {
    Limits {
        max_tokens: Some(count),
        target_words: None,
    }
}

/// The tokens and text of scriptonait's `llm-core` (ae13d55) for the same
/// weights and seed; 24 tokens rebuild the context of 6 several times.
#[test]
fn writes_what_scriptonait_writes() {
    let model = Model::new();
    let sampling = Sampling {
        seed: 3,
        ..Sampling::default()
    };
    let mut generation = model.write(sampling, tokens(24));
    let mut streamed = String::new();
    let reason = generation
        .run(|piece, _| {
            streamed.push_str(piece);
            true
        })
        .unwrap();
    assert_eq!(reason, StopReason::Budget);
    assert_eq!(
        generation.tokens(),
        [
            125, 125, 46, 116, 90, 231, 49, 13, 82, 38, 234, 166, 82, 218, 35, 149, 85, 24, 88,
            237, 38, 49, 196, 146
        ]
    );
    let expected = "}}.tZ\u{fffd}1\rR&\u{fffd}R\u{fffd}#\u{fffd}U\u{18}X\u{fffd}&1\u{112}";
    assert_eq!(generation.text(), expected);
    assert_eq!(streamed, expected);
}

#[test]
fn the_decoder_matches_the_full_forward_pass() {
    let config = ModelConfig {
        context_len: 32,
        ..config()
    };
    let weights = ModelWeights::init(&config, 9).unwrap();
    let mut all = vec![5, 12, 200];
    let mut decoder = CpuDecoder::new(&weights, &config, &all, None).unwrap();
    for token in [3, 65, 9, 7, 7, 30] {
        let layout = config.layer_layout(None);
        let (full, _) = forward(&weights, &config, &all, &layout).unwrap();
        let expected = &full[full.len() - config.vocab_size..];
        for (a, b) in decoder.logits().iter().zip(expected) {
            assert!((a - b).abs() < 1e-4, "{a} {b} at {}", all.len());
        }
        decoder.advance(token).unwrap();
        all.push(token);
    }
    assert!(matches!(
        decoder.advance(100_000),
        Err(ModelError::Token { .. })
    ));
}

#[test]
fn a_caller_stops() {
    let model = Model::new();
    let mut generation = model.write(
        Sampling {
            seed: 3,
            ..Sampling::default()
        },
        tokens(100),
    );
    let mut pieces = 0;
    let reason = generation
        .run(|_, _| {
            pieces += 1;
            pieces < 5
        })
        .unwrap();
    assert_eq!(reason, StopReason::Caller);
    assert_eq!(generation.tokens().len(), 5);
    let after = generation.step().unwrap();
    assert_eq!(after, (String::new(), Some(StopReason::Caller)));
}

#[test]
fn only_allowed_tokens_and_the_end_are_drawn() {
    let mut allowed = vec![false; 300];
    allowed[97] = true;
    let sampling = Sampling {
        allowed: Some(allowed.into()),
        ..Sampling::default()
    };
    let mut rng = PseudoRandom::seed_from_u64(1);
    let logits = [0.0; 300];
    for _ in 0..50 {
        let token = sampling.pick(&logits, &[], &mut rng).unwrap();
        assert!(token == 97 || token == EOS, "{token}");
    }
}

#[test]
fn bad_settings_and_tokenizers_are_refused() {
    let model = Model::new();
    let decoder = || CpuDecoder::new(&model.1, &model.0, &[], None).unwrap();
    let filter = SampleFilter {
        top_p: 2.0,
        ..SampleFilter::default()
    };
    let bad = Sampling {
        filter,
        ..Sampling::default()
    };
    assert!(Generation::new(decoder(), &model.2, bad, tokens(1)).is_err());
    let bad = Sampling {
        repetition_penalty: 0.0,
        ..Sampling::greedy()
    };
    assert_eq!(
        model.write(bad, tokens(1)).step(),
        Err(GenerateError::Penalty)
    );
}

#[test]
fn the_penalty_moves_a_recent_token_down() {
    let logits = [2.0, 1.9, 0.0];
    let greedy = Sampling {
        repetition_penalty: 1.5,
        ..Sampling::greedy()
    };
    let mut rng = PseudoRandom::seed_from_u64(1);
    assert_eq!(greedy.pick(&logits, &[], &mut rng).unwrap(), 0);
    assert_eq!(greedy.pick(&logits, &[0], &mut rng).unwrap(), 1);
}

#[test]
fn a_text_ends_on_a_sentence_from_the_target_on() {
    let mut guard = LengthGuard::new(Some(4));
    assert!(guard.observe("The ca"));
    assert!(guard.observe("t."));
    assert!(guard.observe(" It sa"));
    assert!(!guard.observe("t."));
    assert_eq!(guard.words(), 4);

    let mut endless = LengthGuard::new(Some(5));
    assert!(endless.observe("a b c d e f"));
    assert!(!endless.observe(" g"));
    assert_eq!(LengthGuard::new(None).token_budget(), 1536);
    assert_eq!(LengthGuard::new(Some(1)).token_budget(), 32);
}

#[test]
fn a_character_waits_for_its_last_byte() {
    let mut bytes = vec![b'a', 0xE2, 0x82];
    assert_eq!(take_complete_chars(&mut bytes), "a");
    bytes.push(0xAC);
    assert_eq!(take_complete_chars(&mut bytes), "\u{20ac}");
    bytes.extend([0xFF, b'b', 0x80]);
    assert_eq!(take_complete_chars(&mut bytes), "\u{fffd}b\u{fffd}");
    assert!(bytes.is_empty());
}
