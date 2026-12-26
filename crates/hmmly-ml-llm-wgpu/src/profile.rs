//! Where a step's time goes, measured on request: the step's phases
//! ([`WgpuTrainer::profile_step`]), each kernel on its own
//! ([`WgpuTrainer::profile_kernels`]) and a whole step that leaves nothing
//! behind ([`WgpuTrainer::bench_step`]).
//!
//! The caller passes the clock, as for [`hmmly_ml_llm::bench`], so that this
//! runs in the browser too.
//!
//! Taken over from scriptonait's `llm-gpu`.

use hmmly_ml_llm::bench::Clock;
use hmmly_ml_llm::model::place::{self, ATTN_GAIN, GATE, WK, WQ};
use hmmly_ml_llm::train::{StepReport, TrainConfig};
use hmmly_ml_ops::number::DType;
use hmmly_ml_wgpu::Stored;

use crate::WgpuError;
use crate::train::WgpuTrainer;

/// The milliseconds of a step's phases. The device is waited for after each,
/// which a training step does not do: the split matters, not the total.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PhaseTimings {
    /// Clearing the gradients.
    pub zero: f64,
    /// The forward passes.
    pub forward: f64,
    /// The losses, with the teacher's passes.
    pub loss: f64,
    /// The backward passes.
    pub backward: f64,
    /// The gradient's squares.
    pub reduce: f64,
    /// Reading the losses and the norm back.
    pub readback: f64,
    /// The optimizer's update.
    pub adam: f64,
    /// The whole step.
    pub total: f64,
}

/// A timed training step.
#[derive(Debug, Clone, Copy)]
pub struct StepProfile {
    /// What the step did.
    pub report: StepReport,
    /// Where its time went.
    pub phases: PhaseTimings,
    /// Dispatches it encoded.
    pub dispatches: u64,
    /// Command buffers it submitted, those that waited for the device
    /// included.
    pub submits: u64,
}

/// One kernel on its own, at the shapes of a step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelTiming {
    /// The kernel and its sizes in words.
    pub kernel: &'static str,
    /// Milliseconds of one run.
    pub ms_each: f64,
    /// How many a step runs for each window.
    pub per_step: usize,
}

/// A stopwatch over the caller's clock.
pub(crate) struct Timer<'a> {
    clock: Clock<'a>,
    mark: f64,
    phases: PhaseTimings,
}

impl Timer<'_> {
    pub(crate) fn lap(&mut self, phase: fn(&mut PhaseTimings) -> &mut f64) {
        let now = (self.clock)();
        *phase(&mut self.phases) += now - self.mark;
        self.mark = now;
    }
}

impl WgpuTrainer {
    /// One training step, which learns like [`WgpuTrainer::train_step`] but
    /// at the model's full depth, with its phases timed.
    ///
    /// # Errors
    /// As [`WgpuTrainer::train_step`].
    pub async fn profile_step(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
        train: &TrainConfig,
        clock: Clock<'_>,
    ) -> Result<StepProfile, WgpuError> {
        self.ready(inputs, targets)?;
        self.sync().await?;
        let [dispatches, submits] = self.net.gpu.counts();
        let layout = self.config.layer_layout(None);
        let start = clock();
        let mut timer = Timer {
            clock,
            mark: start,
            phases: PhaseTimings::default(),
        };
        let report = self
            .step_at(inputs, targets, train, &layout, Some(&mut timer))
            .await?;
        let mut phases = timer.phases;
        phases.total = timer.mark - start;
        let after = self.net.gpu.counts();
        Ok(StepProfile {
            report,
            phases,
            dispatches: after[0] - dispatches,
            submits: after[1] - submits,
        })
    }

    /// The milliseconds of one step on this batch at the model's full depth,
    /// with nothing learned from it: the weights, the moments, the step count
    /// and the draws of core depths stay as they are. For choosing a batch size
    /// and [`WgpuTrainer::set_dispatches_per_submit`] on a machine.
    ///
    /// The moments are set aside for the run, so the device holds a second
    /// pair of them while it lasts.
    ///
    /// # Errors
    /// As [`WgpuTrainer::train_step`].
    pub async fn bench_step(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
        clock: Clock<'_>,
    ) -> Result<f64, WgpuError> {
        self.ready(inputs, targets)?;
        let gpu = self.net.gpu.clone();
        gpu.guarded(WgpuError::Device, async {
            let aside = self.set_aside()?;
            let timed = self.timed_untraced(inputs, targets, clock).await;
            self.put_back(aside);
            timed
        })
        .await
    }

    /// Times each kernel on its own at the shapes of a step, `reps` runs back
    /// to back each. Nothing is learned.
    ///
    /// # Errors
    /// What the device refuses.
    pub async fn profile_kernels(
        &mut self,
        reps: u32,
        clock: Clock<'_>,
    ) -> Result<Vec<KernelTiming>, WgpuError> {
        if self.broken {
            return Err(WgpuError::Broken);
        }
        let gpu = self.net.gpu.clone();
        gpu.guarded(WgpuError::Device, async {
            let aside = self.set_aside()?;
            let timed = self.time_kernels(reps.max(1), clock).await;
            self.put_back(aside);
            timed
        })
        .await
    }

    /// Swaps zeros in for the moments and returns the real ones. Until
    /// [`Self::put_back`] has them again the trainer counts as broken, so
    /// that a run that is dropped on the way cannot go on learning from
    /// zeros.
    fn set_aside(&mut self) -> Result<Vec<[Stored; 2]>, WgpuError> {
        let zeros = |len| self.net.gpu.stored_zeros(len, DType::F32);
        let mut aside = self
            .params
            .iter()
            .map(|param| Ok([zeros(param.m.len)?, zeros(param.v.len)?]))
            .collect::<Result<Vec<_>, WgpuError>>()?;
        self.broken = true;
        self.swap_moments(&mut aside);
        Ok(aside)
    }

    fn put_back(&mut self, mut aside: Vec<[Stored; 2]>) {
        self.swap_moments(&mut aside);
        self.broken = false;
    }

    fn swap_moments(&mut self, aside: &mut [[Stored; 2]]) {
        for (param, [m, v]) in self.params.iter_mut().zip(aside) {
            std::mem::swap(&mut param.m, m);
            std::mem::swap(&mut param.v, v);
        }
    }

    /// An update at rate zero, which leaves the weights as they are and
    /// writes the moments that were swapped in.
    fn idle_update(&mut self, factor: f32) -> Result<(), WgpuError> {
        let updates = self.updates;
        let beta2 = TrainConfig::default().beta2;
        let done = self.update(0.0, factor, beta2, 0.0);
        self.updates = updates;
        done
    }

    async fn timed_untraced(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
        clock: Clock<'_>,
    ) -> Result<f64, WgpuError> {
        let layout = self.config.layer_layout(None);
        self.sync().await?;
        let start = clock();
        let (loss, norm) = self.gradients(inputs, targets, &layout, None).await?;
        // A rate of zero times what is not finite would still spoil a weight.
        if !loss.is_finite() || !norm.is_finite() {
            return Err(hmmly_ml_llm::model::ModelError::Diverged.into());
        }
        #[expect(clippy::cast_precision_loss, reason = "windows in a batch")]
        let mean = 1.0 / (inputs.len() / self.config.context_len) as f32;
        self.idle_update(mean)?;
        self.sync().await?;
        Ok(clock() - start)
    }

    async fn time_kernels(
        &mut self,
        reps: u32,
        clock: Clock<'_>,
    ) -> Result<Vec<KernelTiming>, WgpuError> {
        let layers = self.config.layer_layout(None).depth();
        let gated = usize::from(self.net.sizes.gated);
        // (the kernel, how many a step runs for one window)
        let cases: [(&'static str, usize); 14] = [
            ("linear q/o (h x h)", 2 * layers),
            ("linear k/v (h x kv)", 2 * layers),
            ("linear gate/up (h x ffn)", (1 + gated) * layers),
            ("linear down (ffn x h)", layers),
            ("linear head (h x vocab)", 1),
            ("linear_bwd_dw (h x ffn)", (2 + gated) * layers),
            ("linear_bwd_dx (h x ffn)", (2 + gated) * layers),
            ("attention_fwd", layers),
            ("attention_bwd (dq + dkv)", layers),
            ("rmsnorm", 2 * layers),
            ("rmsnorm_bwd (dx + dgain)", 2 * layers),
            ("rope", 4 * layers),
            ("activation", layers),
            ("adam (all tensors)", 1),
        ];
        let mut timings = Vec::with_capacity(cases.len());
        for (case, (kernel, per_step)) in cases.into_iter().enumerate() {
            // One run uncounted: a driver may compile a pipeline on first use.
            self.run_case(case)?;
            self.sync().await?;
            let start = clock();
            for _ in 0..reps {
                self.run_case(case)?;
            }
            self.sync().await?;
            timings.push(KernelTiming {
                kernel,
                ms_each: (clock() - start) / f64::from(reps),
                per_step,
            });
        }
        Ok(timings)
    }

    /// One kernel of [`Self::time_kernels`], on the first layer's buffers.
    /// What it writes is overwritten by the next step.
    fn run_case(&mut self, case: usize) -> Result<(), WgpuError> {
        if case == 13 {
            return self.idle_update(0.0);
        }
        let (net, loss, pass) = (&self.net, &self.loss, self.pass());
        let (acts, table) = &self.acts[0];
        let s = net.sizes;
        let rows = self.config.context_len;
        let at = |which| place::at(&s.config, 0, which);
        let down = place::down(&s.config, 0);
        let (h, kv, ffn) = (s.hidden, s.kv, s.ffn);
        match case {
            0 => net.matmul(&acts.normed1, at(WQ), &acts.q, [rows, h, h]),
            1 => net.matmul(&acts.normed1, at(WK), &acts.k, [rows, h, kv]),
            2 => net.matmul(&acts.normed2, at(GATE), &acts.gate, [rows, h, ffn]),
            3 => net.matmul(&acts.act, down, &acts.after, [rows, ffn, h]),
            4 => net.matmul(&loss.normed, 0, &loss.logits, [rows, h, s.vocab]),
            5 => pass.matrix(&acts.gate, &acts.normed2, at(GATE), [ffn, h]),
            6 => pass.input(&acts.gate, at(GATE), &acts.attended, [ffn, h]),
            7 => {
                let buffers = [&acts.q, &acts.k, &acts.v, &acts.attended];
                net.attend(buffers, Some(table), [rows, 0])
            }
            8 => pass.attention_gradients(acts, table),
            9 => net.norm(&loss.hidden, at(ATTN_GAIN), &acts.normed1, rows),
            10 => pass.norm(&acts.normed1, &acts.input, at(ATTN_GAIN), &acts.attended),
            11 => net.rotate(&acts.q, [rows, s.heads.heads], 0, false),
            _ => net.activate(acts, rows * ffn),
        }
    }
}
