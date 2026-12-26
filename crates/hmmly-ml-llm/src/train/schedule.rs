//! The learning-rate schedule and the other settings of a training step that
//! are not the model's shape.

#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "step counts as fractions of a run; a float cast saturates"
)]

use hmmly_ml_ops::AdamWSettings;

use crate::model::ModelError;

/// The shape a learning-rate schedule takes across a run, once warmup is
/// done. Orthogonal to `TrainConfig::plateau_scale`: a caller decides
/// separately whether to *also* apply reactive plateau cuts on top of
/// whichever shape this picks —
/// this only says what the plan itself looks like.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScheduleKind {
    /// Linear warmup, then cosine decay across the whole run (GPT-3,
    /// Chinchilla, ...). Simple and well understood, but every step of
    /// decay is a bet on `total_steps` being right — a run that ends up
    /// shorter or longer than planned spends part of it at the wrong
    /// point on the curve.
    #[default]
    Cosine,
    /// Linear warmup, a long stable phase at the peak rate, then a short
    /// cosine decay over the final `WSD_DECAY_FRACTION` of the run (Hu
    /// et al. 2024 / `MiniCPM`'s "Warmup-Stable-Decay"; Hägele et al.
    /// 2024). The stable phase doesn't commit to when the run ends —
    /// extending `total_steps` mid-run just extends the stable phase
    /// rather than continuing to decay a curve that was shaped for a
    /// shorter run. The answer for a run whose length is not fixed far in
    /// advance.
    Wsd,
}

/// The fraction of a WSD run's `total_steps` spent decaying, at the end.
/// 10-20% is the range recent WSD literature converges on; 20% is the
/// more conservative (slower, gentler) end of it.
pub const WSD_DECAY_FRACTION: f32 = 0.2;

/// Everything about a training step that isn't the model's shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainConfig {
    /// Peak learning rate, reached at the end of warmup.
    pub lr: f32,
    /// Steps *into the run* spent ramping the learning rate from ~0 to
    /// `lr`.
    ///
    /// A transformer's first few hundred steps are the dangerous ones:
    /// the attention softmax is near-uniform, gradients are large and
    /// badly conditioned, and a full-size step there can put the model
    /// somewhere it spends thousands of steps climbing back out of.
    pub warmup_steps: u64,
    /// How many steps the run is planned to last, used to shape the
    /// cosine decay. Training past it just holds the floor rate.
    pub total_steps: u64,
    /// The model's step count when this run began.
    ///
    /// Without this the schedule silently breaks on every run after the
    /// first. `lr_at` is handed the model's lifetime step — 4,977, say —
    /// while `total_steps` is the length of the run somebody asked for —
    /// 500. The cosine's progress is then 10x past its end, clamps to
    /// 1.0, and the whole run trains at the floor rate: a tenth of the
    /// peak it was supposed to reach, for every step, with nothing
    /// anywhere saying so.
    ///
    /// So the schedule works in steps-into-this-run, and this is what
    /// the lifetime step is measured from.
    pub start_step: u64,
    /// Floor of the cosine decay, as a fraction of `lr`.
    pub min_lr_ratio: f32,
    /// Decoupled weight decay (`AdamW`).
    pub weight_decay: f32,
    /// The decay of `AdamW`'s second moment.
    pub beta2: f32,
    /// The norm the whole gradient is clipped to.
    pub grad_clip: f32,
    /// Multiplier applied on top of the schedule, cut when held-out loss
    /// stops improving. 1.0 is untouched.
    ///
    /// The cosine schedule decays on a plan — it assumes the run is
    /// making progress at the rate the plan expected. A model that has
    /// stopped improving is often taking steps too large to settle into
    /// the minimum it is circling, and the standard answer is to cut the
    /// rate and let it. This is that cut, kept separate from the
    /// schedule so both are legible: the cosine says where the plan
    /// expected to be, this says what the run actually needed.
    pub plateau_scale: f32,
    /// The shape the decay takes; see `ScheduleKind`.
    pub schedule: ScheduleKind,
    /// Where a `Wsd` run's decay window begins, when a plateau detector has
    /// pinned it (see `wsd_decay_start`). `None` uses the fixed
    /// `WSD_DECAY_FRACTION` point. Meaningless for `Cosine`, whose decay
    /// always starts right after warm-up.
    pub decay_start_override: Option<u64>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            warmup_steps: 200,
            total_steps: 10_000,
            min_lr_ratio: 0.1,
            weight_decay: 0.1,
            beta2: 0.95,
            grad_clip: 1.0,
            start_step: 0,
            plateau_scale: 1.0,
            schedule: ScheduleKind::default(),
            decay_start_override: None,
        }
    }
}

impl TrainConfig {
    /// The optimizer's settings, if every setting of a step at the rate `lr`
    /// is in range.
    ///
    /// # Errors
    /// [`ModelError::Settings`].
    pub fn optimizer_settings(&self, lr: f32) -> Result<AdamWSettings, ModelError> {
        let at_least_zero = |value: f32| value.is_finite() && value >= 0.0;
        if !at_least_zero(lr)
            || !at_least_zero(self.weight_decay)
            || !(0.0..1.0).contains(&self.beta2)
            || self.grad_clip.is_nan()
            || self.grad_clip <= 0.0
        {
            return Err(ModelError::Settings);
        }
        Ok(AdamWSettings {
            beta2: self.beta2,
            weight_decay: self.weight_decay,
        })
    }

    /// Warmup length for a plan of `total_steps`: 2% of the plan, clamped
    /// between 10 and 200 steps and never more than half the plan itself.
    /// Shared by every place that sets or restores `total_steps`, so a
    /// freshly-planned run and one restored from a checkpoint's
    /// `planned_steps` land on the identical warmup length.
    #[must_use]
    pub fn warmup_for(total_steps: u64) -> u64 {
        (total_steps / 50)
            .clamp(10, 200)
            .min(total_steps.max(1) / 2)
    }

    /// Warmup length from `RAdam`'s derivation (Liu et al. 2019): the point at
    /// which the second-moment estimate has taken in enough samples for its
    /// variance to settle, `2 / (1 - beta2)`, whatever the run's length.
    /// Clamped as [`TrainConfig::warmup_for`] is.
    #[must_use]
    pub fn warmup_for_variance(total_steps: u64, beta2: f32) -> u64 {
        let raw = (2.0 / (1.0 - beta2)).round() as u64;
        raw.clamp(10, 200).min(total_steps.max(1) / 2)
    }

    /// Learning rate for `step` (0-based): linear warmup, then cosine
    /// decay to `min_lr_ratio * lr`.
    /// `step` is the model's lifetime step; the schedule is shaped
    /// around this run, which began at `start_step`.
    #[must_use]
    pub fn lr_at(&self, step: u64) -> f32 {
        let into_run = step.saturating_sub(self.start_step);
        // Warmup is deliberately not scaled by `plateau_scale`: a cut
        // made mid-warmup would shrink the ramp the run has not finished
        // climbing, and warmup exists precisely to get past the part of
        // training where the rate cannot be judged yet. Shared by both
        // schedule shapes below — they differ only in what happens once
        // warmup is behind the run.
        if self.warmup_steps > 0 && into_run < self.warmup_steps {
            // +1 so the first step isn't a literal zero-size step.
            return self.lr * (into_run + 1) as f32 / self.warmup_steps as f32;
        }
        match self.schedule {
            ScheduleKind::Cosine => {
                let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
                let progress =
                    ((into_run - self.warmup_steps) as f32 / decay_steps as f32).clamp(0.0, 1.0);
                self.lr * self.decayed_ratio(progress) * self.plateau_scale
            }
            ScheduleKind::Wsd => {
                let decay_start = self.wsd_decay_start();
                if into_run < decay_start {
                    self.lr * self.plateau_scale
                } else {
                    let decay_steps = self.total_steps.saturating_sub(decay_start).max(1);
                    let progress =
                        ((into_run - decay_start) as f32 / decay_steps as f32).clamp(0.0, 1.0);
                    self.lr * self.decayed_ratio(progress) * self.plateau_scale
                }
            }
        }
    }

    /// Begin a new stage of `steps` steps at lifetime step `step`: warm-up,
    /// the held rate and the cool-down all start over from here, and any
    /// plateau cut or pinned decay start from the earlier stage is dropped.
    /// The weights and the optimizer's moments are not touched; this is
    /// the schedule only, for continuing a trained model on new text.
    pub fn begin_stage(&mut self, step: u64, steps: u64, warmup_steps: u64) {
        self.start_step = step;
        self.total_steps = steps;
        self.warmup_steps = warmup_steps;
        self.decay_start_override = None;
        self.plateau_scale = 1.0;
    }

    /// Where a `Wsd` run's decay window begins: `decay_start_override`
    /// if the adaptive cool-down has pinned one, else the fixed
    /// `WSD_DECAY_FRACTION` point — never before `warmup_steps` ends,
    /// even on a plan short enough that the fixed fraction of it would
    /// land inside warmup, or an override taken before warmup finished.
    /// Exposed (not just used inside `lr_at`) so the adaptive cool-down
    /// detector can tell how much room is left before the fixed point
    /// arrives on its own.
    #[must_use]
    pub fn wsd_decay_start(&self) -> u64 {
        let fixed_point =
            ((self.total_steps as f32 * (1.0 - WSD_DECAY_FRACTION)) as u64).max(self.warmup_steps);
        self.decay_start_override
            .unwrap_or(fixed_point)
            .max(self.warmup_steps)
    }

    /// The cosine-shaped fraction of `lr` in force at `progress` (0 at
    /// the start of a decay window, 1 at its end): `min_lr_ratio` at the
    /// far end, 1.0 at the near end, cosine-smoothed between. Shared by
    /// both `ScheduleKind`s' decay windows — they differ in where that
    /// window starts, not in its shape.
    fn decayed_ratio(&self, progress: f32) -> f32 {
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
    }

    /// Where in this run a lifetime step falls, as a fraction. Past 1.0
    /// the run is over and the rate is parked on its floor.
    #[must_use]
    pub fn progress_at(&self, step: u64) -> f32 {
        let into_run = step.saturating_sub(self.start_step) as f32;
        if self.total_steps == 0 {
            0.0
        } else {
            into_run / self.total_steps as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the default `beta2`.
    fn variance(total_steps: u64) -> u64 {
        TrainConfig::warmup_for_variance(total_steps, TrainConfig::default().beta2)
    }

    #[test]
    fn learning_rate_warms_up_then_decays() {
        let t = TrainConfig {
            lr: 1.0,
            warmup_steps: 100,
            total_steps: 1000,
            min_lr_ratio: 0.1,
            ..Default::default()
        };
        assert!(
            t.lr_at(0) > 0.0 && t.lr_at(0) < 0.02,
            "warmup should start near zero"
        );
        assert!(
            (t.lr_at(99) - 1.0).abs() < 1e-6,
            "warmup should end at the peak"
        );
        assert!(
            t.lr_at(500) < 1.0 && t.lr_at(500) > 0.1,
            "mid-run should be decaying"
        );
        assert!(
            (t.lr_at(1000) - 0.1).abs() < 1e-6,
            "decay should land on the floor"
        );
        assert!(
            (t.lr_at(5000) - 0.1).abs() < 1e-6,
            "past the plan it holds the floor"
        );
    }

    fn schedule() -> TrainConfig {
        TrainConfig {
            lr: 1e-3,
            warmup_steps: 100,
            total_steps: 1000,
            ..Default::default()
        }
    }

    #[test]
    fn a_plateau_cut_scales_the_schedule_after_warmup() {
        let plain = schedule();
        let cut = TrainConfig {
            plateau_scale: 0.5,
            ..schedule()
        };
        for step in [100, 300, 700, 999, 5000] {
            let expected = plain.lr_at(step) * 0.5;
            assert!(
                (cut.lr_at(step) - expected).abs() < 1e-9,
                "step {step}: {} vs {expected}",
                cut.lr_at(step)
            );
        }
    }

    #[test]
    fn a_plateau_cut_leaves_warmup_alone() {
        let plain = schedule();
        let cut = TrainConfig {
            plateau_scale: 0.25,
            ..schedule()
        };
        for step in [0, 1, 50, 99] {
            assert_eq!(
                cut.lr_at(step).to_bits(),
                plain.lr_at(step).to_bits(),
                "step {step}"
            );
        }
    }

    /// The bug this exists to prevent: a run asked for 500 steps on a
    /// model already at step 4,977 used to spend every one of them at
    /// the floor rate, because the cosine was handed a lifetime step
    /// against a run-length total.
    #[test]
    fn a_resumed_run_gets_its_whole_schedule_not_the_floor() {
        let cfg = TrainConfig {
            lr: 5e-4,
            min_lr_ratio: 0.1,
            warmup_steps: 10,
            total_steps: 500,
            start_step: 4977,
            ..Default::default()
        };
        let floor = cfg.lr * cfg.min_lr_ratio;
        // Ramping, not floored, at the start of the run.
        assert!(
            cfg.lr_at(4977) < cfg.lr,
            "warmup should start below the peak"
        );
        assert!(cfg.lr_at(4977) > 0.0);
        // At the peak once warmup is done.
        assert!(
            (cfg.lr_at(4987) - cfg.lr).abs() < 1e-9,
            "{}",
            cfg.lr_at(4987)
        );
        // Halfway through, halfway down.
        let middle = cfg.lr_at(4977 + 255);
        assert!(middle < cfg.lr && middle > floor, "{middle}");
        // On the floor at the end, and staying there past it.
        assert!((cfg.lr_at(4977 + 500) - floor).abs() < 1e-9);
        assert!((cfg.lr_at(4977 + 9000) - floor).abs() < 1e-9);
    }

    #[test]
    fn a_run_from_zero_is_unchanged_by_the_run_offset() {
        let from_zero = TrainConfig {
            warmup_steps: 10,
            total_steps: 500,
            ..schedule()
        };
        let resumed = TrainConfig {
            start_step: 3000,
            ..from_zero
        };
        for into_run in [0, 1, 9, 10, 100, 499, 500, 900] {
            assert!(
                (from_zero.lr_at(into_run) - resumed.lr_at(3000 + into_run)).abs() < 1e-9,
                "step {into_run} into the run"
            );
        }
    }

    #[test]
    fn the_schedule_is_untouched_by_default() {
        assert_eq!(
            TrainConfig::default().plateau_scale.to_bits(),
            1.0_f32.to_bits()
        );
        assert_eq!(TrainConfig::default().start_step, 0);
        assert_eq!(TrainConfig::default().schedule, ScheduleKind::Cosine);
    }

    fn wsd_schedule() -> TrainConfig {
        TrainConfig {
            lr: 1e-3,
            warmup_steps: 100,
            total_steps: 1000,
            schedule: ScheduleKind::Wsd,
            ..Default::default()
        }
    }

    #[test]
    fn wsd_holds_the_peak_rate_through_the_stable_phase() {
        let cfg = wsd_schedule();
        // Decay starts at (1 - 0.2) * 1000 = 800; anywhere before that,
        // once warmup is behind it, the rate should sit exactly at peak.
        for step in [100, 300, 500, 799] {
            assert!(
                (cfg.lr_at(step) - cfg.lr).abs() < 1e-9,
                "step {step}: expected the peak rate, got {}",
                cfg.lr_at(step)
            );
        }
    }

    #[test]
    fn wsd_decays_only_in_the_final_fraction() {
        let cfg = wsd_schedule();
        let floor = cfg.lr * cfg.min_lr_ratio;
        // Just past the decay window opens, still close to peak.
        assert!(cfg.lr_at(801) < cfg.lr && cfg.lr_at(801) > cfg.lr * 0.9);
        // Halfway through the decay window (800..1000), roughly halfway
        // down between peak and floor.
        let middle = cfg.lr_at(900);
        assert!(middle < cfg.lr && middle > floor, "{middle}");
        // On the floor at the end, and staying there past it.
        assert!((cfg.lr_at(1000) - floor).abs() < 1e-9);
        assert!((cfg.lr_at(9000) - floor).abs() < 1e-9);
    }

    #[test]
    fn wsd_extending_total_steps_extends_the_stable_phase_not_the_decay() {
        // The point of WSD over cosine: growing the plan of a run does not
        // mean "the run that was decaying now decays over more steps" but
        // "the stable phase got longer" A step already past the old decay start, at the old
        // rate, must land back in the stable phase at the peak rate once
        // the plan grows.
        let short = wsd_schedule();
        let grown = TrainConfig {
            total_steps: 2000,
            ..short
        };
        assert!(
            short.lr_at(850) < short.lr,
            "already decaying under the short plan"
        );
        assert!(
            (grown.lr_at(850) - grown.lr).abs() < 1e-9,
            "should be back in the stable phase once the plan grows, got {}",
            grown.lr_at(850)
        );
    }

    #[test]
    fn wsd_plateau_cut_and_warmup_behave_like_cosine() {
        let plain = wsd_schedule();
        let cut = TrainConfig {
            plateau_scale: 0.5,
            ..wsd_schedule()
        };
        // Warmup is untouched by the cut, same as the cosine schedule.
        for step in [0, 1, 50, 99] {
            assert_eq!(
                cut.lr_at(step).to_bits(),
                plain.lr_at(step).to_bits(),
                "step {step}"
            );
        }
        // Once past warmup, the cut scales whatever the shape says.
        for step in [100, 500, 900, 1000] {
            let expected = plain.lr_at(step) * 0.5;
            assert!(
                (cut.lr_at(step) - expected).abs() < 1e-9,
                "step {step}: {} vs {expected}",
                cut.lr_at(step)
            );
        }
    }

    #[test]
    fn decay_start_override_moves_where_wsd_starts_decaying() {
        let cfg = TrainConfig {
            decay_start_override: Some(400),
            ..wsd_schedule()
        };
        // Still at peak just before the pinned point, decaying from it —
        // not from the fixed (1 - 0.2) * 1000 = 800 point wsd_schedule()
        // would otherwise use.
        assert!(
            (cfg.lr_at(399) - cfg.lr).abs() < 1e-9,
            "peak just before the override"
        );
        assert!(cfg.lr_at(500) < cfg.lr, "decaying past the override");
        assert_eq!(cfg.wsd_decay_start(), 400);
    }

    #[test]
    fn decay_start_override_never_moves_decay_before_warmup_ends() {
        // An override taken (or a plan shrunk) so that the pinned point
        // would land inside warmup is clamped forward to warmup_steps —
        // the same safety `lr_at`'s Wsd arm has always had for the fixed
        // fraction, extended to the adaptive case.
        let cfg = TrainConfig {
            decay_start_override: Some(10),
            ..wsd_schedule()
        };
        assert_eq!(cfg.wsd_decay_start(), cfg.warmup_steps);
    }

    #[test]
    fn wsd_decay_start_is_the_fixed_fraction_with_no_override() {
        let cfg = wsd_schedule();
        assert_eq!(
            cfg.wsd_decay_start(),
            800,
            "(1 - WSD_DECAY_FRACTION) * 1000"
        );
    }

    #[test]
    fn extending_total_steps_with_an_override_set_stretches_the_decay_not_the_start() {
        // The behavior extend_plan relies on: once a plateau has pinned
        // decay_start_override, growing total_steps must give that same
        // decay window more room to reach the floor in, not redefine
        // when it began the way a plain (un-pinned) plan growing does —
        // see wsd_extending_total_steps_extends_the_stable_phase_not_the_decay
        // for that contrasting, override-free case.
        let pinned = TrainConfig {
            decay_start_override: Some(400),
            ..wsd_schedule()
        };
        let grown = TrainConfig {
            total_steps: 2000,
            ..pinned
        };
        assert_eq!(
            grown.wsd_decay_start(),
            400,
            "the pinned point does not move"
        );
        assert!(
            grown.lr_at(500) < grown.lr,
            "still decaying, not reset to the stable phase"
        );
        // The floor is reached later now — more steps of decay, not the
        // same decay compressed or a jump back to peak.
        assert!(
            grown.lr_at(500) > pinned.lr_at(500),
            "the same step should be earlier in a now-longer decay tail"
        );
    }

    #[test]
    fn warmup_for_is_two_percent_clamped_between_ten_and_two_hundred() {
        assert_eq!(
            TrainConfig::warmup_for(0),
            0,
            "a zero-length plan has no room for warmup"
        );
        assert_eq!(
            TrainConfig::warmup_for(100),
            10,
            "2% of 100 is 2, clamped up to the floor"
        );
        assert_eq!(TrainConfig::warmup_for(5_000), 100, "2% of 5,000");
        assert_eq!(
            TrainConfig::warmup_for(23_000),
            200,
            "2% of 23,000 is 460, clamped to the ceiling"
        );
        assert_eq!(
            TrainConfig::warmup_for(15),
            7,
            "never more than half a very short plan"
        );
    }

    #[test]
    fn warmup_for_variance_is_a_fixed_length_from_beta2_clamped_the_same_way() {
        // 2 / (1 - 0.95) = 40, independent of total_steps, for any plan
        // long enough that half of it isn't the binding constraint.
        assert_eq!(variance(0), 0, "a zero-length plan has no room for warmup");
        assert_eq!(variance(100), 40);
        assert_eq!(variance(5_000), 40);
        assert_eq!(variance(23_000), 40, "fixed by beta2, not the plan length");
        assert_eq!(variance(15), 7, "never more than half a very short plan");
    }
}
