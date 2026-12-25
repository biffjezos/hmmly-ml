use super::*;
use crate::config::Precision;
use crate::test_support::tiny;
use pollster::block_on;

use super::backward::{Sequence, run};

const HISTORY: [Frame; 1] = [[3, 4, 5, 6]];

fn example(item: &str, chunk_index: u32) -> Example {
    Example {
        item_id: item.to_owned(),
        chunk_index,
        input: vec![[BOS; 4], [1, 2, 3, 4], [5, 6, 7, 8]],
        labels: vec![[1, 2, 3, 4], [5, 6, 7, 8], [9, 9, 9, 9]],
        mask: vec![true, true, chunk_index > 0],
    }
}

/// Central differences on the weights with the largest gradients of every
/// part of the layout.
fn check_gradient(state: Option<&[f32]>) {
    let model = tiny();
    let mut config = model.config().clone();
    config.context_frames = 4;
    let frames: Vec<Frame> = HISTORY.into_iter().chain(example("a", 1).input).collect();
    let labels = example("a", 1).labels;
    let mask = example("a", 1).mask;
    let sequence = Sequence {
        frames: &frames,
        history: 1,
        labels: &labels,
        mask: &mask,
        state,
        weight: 1.0,
    };
    let count = model.weights().len();
    let mut gradient = vec![0.0; count];
    run(&model, &sequence, Some(&mut gradient)).unwrap();

    let loss_at = |index: usize, delta: f32| {
        let mut weights = model.weights().to_vec();
        weights[index] += delta;
        let other = MusicTransformer::from_weights("t", config.clone(), weights).unwrap();
        run(&other, &sequence, None).unwrap().loss
    };
    let (d, f, tables) = (4, 4, 4 * 1024 * 4);
    let block = 4 * d * d + 3 * d * f + 2 * d;
    let sizes = [d * d, d * d, d * d, d * d, f * d, f * d, d * f, d, d];
    let mut parts = vec![(0, tables), (tables, tables)];
    let bank = 2 * tables + block;
    let mut start = 2 * tables;
    for size in sizes {
        parts.push((start, size));
        start += size;
    }
    if state.is_none() {
        parts.push((bank, 2 * d));
    } else {
        let mut start = bank + 2 * d;
        for size in sizes {
            parts.push((start, size));
            start += size;
        }
    }
    for (start, size) in parts {
        let mut largest: Vec<usize> = (start..start + size).collect();
        largest.sort_by(|&a, &b| gradient[b].abs().total_cmp(&gradient[a].abs()));
        assert!(gradient[largest[0]] != 0.0, "no gradient at {start}");
        for &index in largest.iter().take(3) {
            let numeric = (loss_at(index, 1e-2) - loss_at(index, -1e-2)) / 2e-2;
            let analytic = gradient[index];
            assert!(
                (numeric - analytic).abs() <= 0.05 * analytic.abs() + 2e-4,
                "weight {index}: {analytic} against {numeric}"
            );
        }
    }
}

#[test]
fn the_gradient_matches_finite_differences_with_the_memory_bank() {
    check_gradient(None);
}

#[test]
fn the_gradient_matches_finite_differences_through_the_memory_block() {
    check_gradient(Some(&[0.5, -1.0, 1.5, 0.3, -0.2, 0.9, -1.1, 0.4]));
}

fn data() -> Vec<Example> {
    vec![example("b", 0), example("a", 1), example("a", 0)]
}

fn run_once(trainer: &mut CpuTrainer, epochs: u32, cancel: &AtomicBool) -> (RunEnd, Vec<f32>, u32) {
    let data = data();
    let mut losses = Vec::new();
    let mut checkpoints = 0;
    let settings = Settings {
        epochs,
        learning_rate: 1e-2,
        checkpoint_every: 2,
    };
    let end = block_on(train(
        trainer,
        Data {
            train: &data,
            validation: &data[..1],
        },
        &mut || settings,
        cancel,
        &mut |event| {
            match event {
                Event::Validated { loss, .. } => losses.push(loss),
                Event::Checkpoint { .. } => checkpoints += 1,
                Event::Step { .. } => {}
            }
            Ok(())
        },
    ))
    .unwrap();
    (end, losses, checkpoints)
}

#[test]
fn a_run_learns_checkpoints_and_resumes_where_it_was() {
    let mut whole = CpuTrainer::new(tiny(), None).unwrap();
    let cancel = AtomicBool::new(false);
    let (end, losses, checkpoints) = run_once(&mut whole, 4, &cancel);
    assert_eq!(losses.len(), 4);
    assert!(losses[3] < losses[0], "{losses:?}");
    assert_eq!(
        end,
        RunEnd::Completed {
            validation_loss: losses[3]
        }
    );
    assert_eq!(whole.steps(), 12);
    // Every second step, and after each epoch.
    assert_eq!(checkpoints, 6 + 4);

    let mut first = CpuTrainer::new(tiny(), None).unwrap();
    run_once(&mut first, 2, &cancel);
    let (mut model, mut optimizer) = (Vec::new(), Vec::new());
    let (saved, state) = block_on(first.snapshot()).unwrap();
    saved.save(&mut model).unwrap();
    save_optimizer(state, saved, &mut optimizer).unwrap();
    let saved = crate::artifact::load(&model[..]).unwrap();
    let state = load_optimizer(&saved, &optimizer[..]).unwrap();
    let mut resumed = CpuTrainer::new(saved, Some(state)).unwrap();
    run_once(&mut resumed, 2, &cancel);
    assert_eq!(resumed.steps(), 12);
    let (a, b) = (whole.into_model(), resumed.into_model());
    assert!(
        a.weights()
            .iter()
            .zip(b.weights())
            .all(|(a, b)| (a - b).abs() < 1e-4)
    );
}

#[test]
fn training_in_half_precision_learns_and_resumes_exactly() {
    let loss = |precision| {
        let base = tiny();
        let mut config = base.config().clone();
        config.precision = precision;
        let model = MusicTransformer::from_weights("h", config, base.weights().to_vec()).unwrap();
        let mut trainer = CpuTrainer::new(model, None).unwrap();
        let (_, losses, _) = run_once(&mut trainer, 4, &AtomicBool::new(false));
        let (mut model, mut optimizer) = (Vec::new(), Vec::new());
        let (saved, state) = block_on(trainer.snapshot()).unwrap();
        saved.save(&mut model).unwrap();
        save_optimizer(state, saved, &mut optimizer).unwrap();
        let loaded = crate::artifact::load(&model[..]).unwrap();
        assert_eq!(loaded.weights(), saved.weights());
        assert_eq!(&load_optimizer(&loaded, &optimizer[..]).unwrap(), state);
        assert!(losses[3] < losses[0], "{precision:?} {losses:?}");
        losses[3]
    };
    let full = loss(Precision::Float32);
    for half in [Precision::Float16, Precision::Bfloat16] {
        let got = loss(half);
        assert!(
            (got - full).abs() < 0.05 * full,
            "{half:?}: {got} against {full}"
        );
    }
}

#[test]
fn a_cancelled_run_takes_no_step() {
    let mut trainer = CpuTrainer::new(tiny(), None).unwrap();
    let (end, _, checkpoints) = run_once(&mut trainer, 1, &AtomicBool::new(true));
    assert_eq!(
        (end, trainer.steps(), checkpoints),
        (RunEnd::Cancelled, 0, 0)
    );
}

#[test]
fn data_that_does_not_fit_is_refused() {
    let config = tiny().config().clone();
    let refused = |change: &dyn Fn(&mut Example)| {
        let mut bad = example("a", 0);
        change(&mut bad);
        matches!(ordered(&[bad], &config), Err(TrainError::Data(_)))
    };
    assert!(refused(&|e| e.input.truncate(1)));
    assert!(refused(&|e| e.input.push([0; 4])));
    assert!(refused(&|e| e.input[0] = [0; 4]));
    assert!(refused(&|e| e.mask.truncate(2)));
    assert!(refused(&|e| e.labels[0] = [1024; 4]));
    assert!(!refused(&|_| {}));
    assert!(ordered(&[], &config).is_err());
    let data = data();
    let order: Vec<(&str, u32)> = ordered(&data, &config)
        .unwrap()
        .iter()
        .map(|e| (e.item_id.as_str(), e.chunk_index))
        .collect();
    assert_eq!(order, [("a", 0), ("a", 1), ("b", 0)]);
}

#[test]
fn settings_out_of_range_are_ignored_and_the_scale_is_the_median() {
    let kept = Settings::default().updated(Settings {
        epochs: 0,
        learning_rate: f32::NAN,
        checkpoint_every: 0,
    });
    assert_eq!(kept, Settings::default());
    assert!((decode_scale(&[0.3, 0.1, 0.2]) - 0.2).abs() < 1e-6);
    assert!((decode_scale(&[]) - 0.1).abs() < 1e-6);
}

#[test]
fn a_batch_keeps_each_recording_in_order_and_one_wide_is_one_after_another() {
    let example = |item: &str, chunk_index| Example {
        item_id: item.to_owned(),
        chunk_index,
        input: Vec::new(),
        labels: Vec::new(),
        mask: Vec::new(),
    };
    let examples = [
        example("a", 0),
        example("a", 1),
        example("a", 2),
        example("b", 0),
        example("c", 0),
        example("c", 1),
    ];
    let ordered: Vec<&Example> = examples.iter().collect();
    let order = |width| -> Vec<Vec<(String, u32)>> {
        super::Batches::new(&ordered, width)
            .map(|batch| {
                batch
                    .iter()
                    .map(|e| (e.item_id.clone(), e.chunk_index))
                    .collect()
            })
            .collect()
    };
    let at = |item: &str, chunk| (item.to_owned(), chunk);
    assert_eq!(
        order(1),
        examples
            .iter()
            .map(|e| vec![at(&e.item_id, e.chunk_index)])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        order(2),
        vec![
            vec![at("a", 0), at("b", 0)],
            vec![at("a", 1), at("c", 0)],
            vec![at("a", 2), at("c", 1)],
        ]
    );
}

#[test]
fn a_batch_of_the_same_chunk_twice_steps_as_one() {
    let data = data();
    let chunk = || Chunk {
        frames: data[0].input.clone(),
        history: 0,
        example: &data[0],
        state: None,
    };
    let mut one = CpuTrainer::new(tiny(), None).unwrap();
    let mut two = CpuTrainer::new(tiny(), None).unwrap();
    for _ in 0..3 {
        let single = block_on(one.step_batch(&[chunk()], 1e-3)).unwrap();
        let double = block_on(two.step_batch(&[chunk(), chunk()], 1e-3)).unwrap();
        assert_eq!(double.len(), 2);
        assert!((single[0].0 - double[1].0).abs() < 1e-4);
    }
    let (a, b) = (one.into_model(), two.into_model());
    assert!(
        a.weights()
            .iter()
            .zip(b.weights())
            .all(|(a, b)| (a - b).abs() < 1e-4)
    );
}
