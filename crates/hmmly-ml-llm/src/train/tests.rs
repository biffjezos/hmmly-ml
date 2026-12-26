use super::*;

const INPUTS: [u32; 12] = [5, 12, 200, 3, 65, 9, 7, 7, 30, 41, 2, 100];
const TARGETS: [u32; 12] = [12, 200, 3, 65, 9, 7, 7, 30, 41, 2, 100, 8];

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

fn steady() -> TrainConfig {
    TrainConfig {
        lr: 0.01,
        warmup_steps: 0,
        total_steps: 10,
        min_lr_ratio: 1.0,
        ..TrainConfig::default()
    }
}

/// Loss and gradient norm before clipping of four steps, as scriptonait's
/// `llm-core` (ae13d55) takes them.
#[test]
fn trains_as_scriptonait_does() {
    let mut trainer = Trainer::new(config(), 7).unwrap();
    let expected = [
        (5.580_645, 2.186_960_2),
        (5.550_568_6, 3.186_995_5),
        (5.470_101, 1.424_276_5),
        (5.381_166, 1.080_003_1),
    ];
    for (step, (loss, norm)) in (1_u64..).zip(expected) {
        let report = trainer.train_step(&INPUTS, &TARGETS, &steady()).unwrap();
        assert!((report.loss - loss).abs() < 1e-4, "{step}: {report:?}");
        assert!((report.grad_norm - norm).abs() < 1e-3, "{step}: {report:?}");
        assert_eq!((trainer.steps(), report.tokens), (step, 12));
    }
}

#[test]
fn a_resumed_run_takes_the_same_steps() {
    let train = steady();
    let mut straight = Trainer::new(config(), 7).unwrap();
    straight.train_step(&INPUTS, &TARGETS, &train).unwrap();
    let mut resumed = Trainer::resume(
        config(),
        straight.weights().clone(),
        Some(straight.optimizer().clone()),
        straight.steps(),
        7,
    )
    .unwrap();
    let expected = straight.train_step(&INPUTS, &TARGETS, &train).unwrap();
    assert_eq!(
        resumed.train_step(&INPUTS, &TARGETS, &train).unwrap(),
        expected
    );
    assert_eq!(resumed.weights(), straight.weights());

    let wrong = AdamW::new(3).unwrap();
    let weights = straight.weights().clone();
    assert_eq!(
        Trainer::resume(config(), weights, Some(wrong), 0, 7).err(),
        Some(ModelError::Shape)
    );
}

#[test]
fn a_teacher_changes_the_loss_and_must_fit() {
    let train = steady();
    let teacher = |config: ModelConfig, alpha| Teacher {
        weights: ModelWeights::init(&config, 11).unwrap(),
        config,
        alpha,
        temperature: 2.0,
    };
    let deeper = ModelConfig {
        num_layers: 3,
        context_len: 8,
        ..config()
    };
    let plain = |trainer: &mut Trainer| trainer.train_step(&INPUTS, &TARGETS, &train).unwrap().loss;
    let mut alone = Trainer::new(config(), 7).unwrap();
    let mut taught = Trainer::new(config(), 7).unwrap();
    taught.set_teacher(teacher(deeper, 0.5)).unwrap();
    assert!((plain(&mut alone) - plain(&mut taught)).abs() > 1e-4);
    taught.clear_teacher();

    let short = ModelConfig {
        context_len: 4,
        ..config()
    };
    assert_eq!(
        taught.set_teacher(teacher(short, 0.5)),
        Err(ModelError::Teacher)
    );
    assert!(matches!(
        taught.set_teacher(teacher(deeper, 1.5)),
        Err(ModelError::Config(_))
    ));
}

#[test]
fn a_bad_batch_or_divergence_changes_nothing() {
    let mut trainer = Trainer::new(config(), 7).unwrap();
    let before = trainer.weights().clone();
    for (inputs, targets) in [
        (&INPUTS[..0], &TARGETS[..0]),
        (&INPUTS[..5], &TARGETS[..5]),
        (&INPUTS[..], &TARGETS[..6]),
    ] {
        assert_eq!(
            trainer.train_step(inputs, targets, &steady()),
            Err(ModelError::Batch)
        );
    }
    assert_eq!(trainer.weights(), &before);

    for bad in [
        TrainConfig {
            lr: f32::NAN,
            ..steady()
        },
        TrainConfig {
            beta2: 1.0,
            ..steady()
        },
        TrainConfig {
            weight_decay: -0.1,
            ..steady()
        },
        TrainConfig {
            grad_clip: 0.0,
            ..steady()
        },
    ] {
        assert_eq!(
            trainer.train_step(&INPUTS, &TARGETS, &bad),
            Err(ModelError::Settings)
        );
    }
    assert_eq!(trainer.weights(), &before);

    let mut broken = before.clone();
    broken.final_norm_gain[0] = f32::NAN;
    let mut trainer = Trainer::resume(config(), broken, None, 0, 7).unwrap();
    assert_eq!(
        trainer.train_step(&INPUTS, &TARGETS, &steady()),
        Err(ModelError::Diverged)
    );
    assert_eq!((trainer.steps(), trainer.optimizer().step), (0, 0));
}

#[test]
fn a_recurrent_core_trains_at_sampled_depths() {
    let config = ModelConfig {
        num_layers: 4,
        layer_sharing: crate::config::LayerSharing::RecurrentCore {
            prelude_layers: 1,
            coda_layers: 1,
            core_loop_min: 1,
            core_loop_max: 2,
        },
        ..config()
    };
    let mut trainer = Trainer::new(config, 5).unwrap();
    let first = trainer.train_step(&INPUTS, &TARGETS, &steady()).unwrap();
    let mut last = first;
    for _ in 0..8 {
        last = trainer.train_step(&INPUTS, &TARGETS, &steady()).unwrap();
    }
    assert!(last.loss < first.loss, "{first:?} {last:?}");
}
