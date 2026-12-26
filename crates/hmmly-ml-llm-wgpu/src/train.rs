//! Training on the device, a step as [`hmmly_ml_llm::train::Trainer`]'s.

use std::ops::Range;
use std::sync::atomic::Ordering;

use hmmly_compute::ComputeError;
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_llm::config::{LayerLayout, ModelConfig};
use hmmly_ml_llm::gpu::check_training;
use hmmly_ml_llm::model::{ModelError, ModelWeights, check_vocabulary};
use hmmly_ml_llm::train::{StepReport, Teacher, TrainConfig, check_batch, depth_rng};
use hmmly_ml_ops::number::DType;
use hmmly_ml_ops::{
    ADAM_BETA1, ADAM_EPS, AdamW, PseudoRandom, bias_corrections_for, clip_factor, wgsl,
};
use hmmly_ml_wgpu::{
    ELEMENTS_PER_DISPATCH, Gpu, STRETCH, Stored, Update, Values, padded, pieces, pipeline, shape,
    words,
};

use crate::WgpuError;
use crate::backward::{Back, Pass};
use crate::net::{Acts, Attend, Net};
use crate::profile::{PhaseTimings, Timer};

pub(crate) struct Kernels {
    cross_entropy: wgpu::ComputePipeline,
    distill: wgpu::ComputePipeline,
    squares: wgpu::ComputePipeline,
    adamw: wgpu::ComputePipeline,
}

/// What the loss of a window is computed with.
pub(crate) struct Loss {
    ids: Values,
    pub(crate) hidden: Values,
    pub(crate) normed: Values,
    pub(crate) logits: Values,
    pub(crate) d_logits: Values,
    targets: Values,
    weights: Values,
    losses: Values,
}

impl Loss {
    fn new(net: &Net, rows: usize) -> Result<Self, WgpuError> {
        let (gpu, sizes) = (&net.gpu, net.sizes);
        let wide = || gpu.zeros(rows * sizes.hidden);
        #[expect(clippy::cast_precision_loss, reason = "the rows of a window")]
        let share = vec![1.0 / rows as f32; rows];
        Ok(Self {
            ids: gpu.zeros(rows)?,
            hidden: wide()?,
            normed: wide()?,
            logits: gpu.zeros(rows * sizes.vocab)?,
            d_logits: gpu.zeros(rows * sizes.vocab)?,
            targets: gpu.zeros(rows)?,
            weights: gpu.upload(&share)?,
            losses: gpu.zeros(rows)?,
        })
    }
}

/// The frozen model and what its pass needs.
struct Student {
    net: Net,
    acts: Acts,
    normed: Values,
    logits: Values,
    ids: Values,
    layout: LayerLayout,
    alpha: f32,
    temperature: f32,
    /// The bytes of the buffers made for it.
    bytes: u64,
}

/// One tensor of the model in training.
pub(crate) struct Param {
    /// Its place in the file's order.
    range: Range<usize>,
    decays: bool,
    pub(crate) m: Stored,
    pub(crate) v: Stored,
}

/// A model in training on a wgpu device: the weights, the gradients and the
/// moments stay there, and a step reads back its loss and gradient norm only.
pub struct WgpuTrainer {
    pub(crate) config: ModelConfig,
    pub(crate) net: Net,
    pub(crate) kernels: Kernels,
    pub(crate) grads: Vec<Values>,
    pub(crate) params: Vec<Param>,
    /// Each layer's activations and table of attention weights.
    pub(crate) acts: Vec<(Acts, Values)>,
    pub(crate) back: Back,
    pub(crate) loss: Loss,
    /// Partial sums of the squared gradient.
    pub(crate) sums: Values,
    /// The one row of the file a tensor's buffer is.
    pub(crate) whole: Values,
    teacher: Option<Student>,
    /// Steps of the optimizer.
    pub(crate) updates: u64,
    rng: PseudoRandom,
    step: u64,
    /// Set while the weights are updated, and left set if that failed.
    pub(crate) broken: bool,
    /// The bytes of the buffers made for the model in training.
    bytes: u64,
}

impl WgpuTrainer {
    /// Puts the model on `device`, to go on as
    /// [`hmmly_ml_llm::train::Trainer::resume`] does.
    ///
    /// # Errors
    /// Weights or moments of another shape, a model the kernels do not
    /// compute, or one the device cannot hold. Nothing falls back to the CPU.
    pub async fn new(
        device: &WgpuDevice,
        config: ModelConfig,
        weights: &ModelWeights,
        optimizer: Option<&AdamW>,
        step: u64,
        seed: u64,
    ) -> Result<Self, WgpuError> {
        Self::on(Gpu::new(device), config, weights, optimizer, step, seed).await
    }

    pub(crate) async fn on(
        gpu: Gpu,
        config: ModelConfig,
        weights: &ModelWeights,
        optimizer: Option<&AdamW>,
        step: u64,
        seed: u64,
    ) -> Result<Self, WgpuError> {
        let guard = gpu.clone();
        guard
            .guarded(WgpuError::Device, async move {
                Self::build(gpu, config, weights, optimizer, step, seed)
            })
            .await
    }

    fn build(
        gpu: Gpu,
        config: ModelConfig,
        weights: &ModelWeights,
        optimizer: Option<&AdamW>,
        step: u64,
        seed: u64,
    ) -> Result<Self, WgpuError> {
        check_training(&config).map_err(WgpuError::Unsupported)?;
        let made = gpu.made();
        let before = made.load(Ordering::Relaxed);
        let rows = config.context_len;
        let net = Net::new(gpu, &config, weights, rows)?;
        let count = weights.param_count();
        if optimizer.is_some_and(|o| o.first.len() != count || o.second.len() != count) {
            return Err(ModelError::Shape.into());
        }
        let gpu = &net.gpu;
        let mut params = Vec::new();
        let mut grads = Vec::new();
        let mut at = 0;
        let decays = weights.tensors().zip(weights.decays());
        for (tensor, decays) in decays.filter(|(tensor, _)| !tensor.is_empty()) {
            let range = at..at + tensor.len();
            at = range.end;
            let moment = |values: Option<&Vec<f32>>| match values {
                Some(values) => gpu.upload_stored(&values[range.clone()], DType::F32),
                None => gpu.stored_zeros(range.len(), DType::F32),
            };
            params.push(Param {
                m: moment(optimizer.map(|o| &o.first))?,
                v: moment(optimizer.map(|o| &o.second))?,
                range: range.clone(),
                decays,
            });
            grads.push(gpu.zeros(range.len())?);
        }
        let band = shape::band(net.sizes.heads.window, rows);
        let depth = config.layer_layout(None).depth();
        let acts = (0..depth)
            .map(|_| {
                let table = gpu.zeros(rows * net.sizes.heads.heads * band)?;
                Ok((Acts::new(gpu, net.sizes, rows)?, table))
            })
            .collect::<Result<_, WgpuError>>()?;
        let build = |source: &str| pipeline(gpu.device(), source, "main");
        let kernels = Kernels {
            cross_entropy: build(wgsl::CROSS_ENTROPY),
            distill: build(wgsl::DISTILL),
            squares: build(wgsl::SQUARES),
            adamw: build(&wgsl::with_format(wgsl::ADAMW, DType::F32)),
        };
        let partials = grads.iter().map(|g| g.len.div_ceil(STRETCH)).sum();
        let mut trainer = Self {
            back: Back::new(&net, rows, band)?,
            loss: Loss::new(&net, rows)?,
            sums: gpu.zeros(partials)?,
            whole: gpu.upload_words(&[0])?,
            kernels,
            grads,
            params,
            acts,
            teacher: None,
            updates: optimizer.map_or(0, |o| o.step),
            rng: depth_rng(seed),
            step,
            broken: false,
            bytes: 0,
            config,
            net,
        };
        trainer.bytes = made.load(Ordering::Relaxed) - before;
        Ok(trainer)
    }

    /// The bytes of the storage buffers the trainer holds on the device, a
    /// teacher's included.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        self.bytes + self.teacher.as_ref().map_or(0, |teacher| teacher.bytes)
    }

    /// Learns from `teacher` as well as from the targets, from the next step
    /// on.
    ///
    /// # Errors
    /// As [`Teacher::check`], or a teacher the device cannot hold.
    pub async fn set_teacher(&mut self, teacher: &Teacher) -> Result<(), WgpuError> {
        teacher.check(&self.config)?;
        check_training(&teacher.config).map_err(WgpuError::Unsupported)?;
        let gpu = self.net.gpu.clone();
        let rows = self.config.context_len;
        let student = gpu
            .guarded(WgpuError::Device, async {
                let made = gpu.made();
                let before = made.load(Ordering::Relaxed);
                let net = Net::new(gpu.clone(), &teacher.config, &teacher.weights, rows)?;
                let mut student = Student {
                    acts: Acts::new(&gpu, net.sizes, rows)?,
                    normed: gpu.zeros(rows * net.sizes.hidden)?,
                    logits: gpu.zeros(rows * net.sizes.vocab)?,
                    ids: gpu.zeros(rows)?,
                    layout: teacher.config.layer_layout(None),
                    alpha: teacher.alpha,
                    temperature: teacher.temperature,
                    bytes: 0,
                    net,
                };
                student.bytes = made.load(Ordering::Relaxed) - before;
                Ok::<_, WgpuError>(student)
            })
            .await?;
        self.teacher = Some(student);
        Ok(())
    }

    /// Learns from the targets alone again.
    pub fn clear_teacher(&mut self) {
        self.teacher = None;
    }

    /// The model's shape.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Steps the model has taken in its lifetime.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.step
    }

    /// Sends up to this many dispatches together, 32 unless set. Fewer keeps
    /// a slow device clear of the system's time limit on one submission.
    pub fn set_dispatches_per_submit(&mut self, dispatches: usize) {
        self.net.gpu.set_batch(dispatches);
    }

    /// One step on a batch, as [`hmmly_ml_llm::train::Trainer::train_step`].
    ///
    /// # Errors
    /// As there, and what the device refuses. The weights are unchanged after
    /// an error, except one of the device during the update, after which the
    /// trainer refuses to go on.
    pub async fn train_step(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
        train: &TrainConfig,
    ) -> Result<StepReport, WgpuError> {
        self.ready(inputs, targets)?;
        let depth = self.config.sample_core_loops(&mut self.rng);
        let layout = self.config.layer_layout(depth);
        self.step_at(inputs, targets, train, &layout, None).await
    }

    /// Refuses a broken trainer and a batch it cannot take.
    pub(crate) fn ready(&self, inputs: &[u32], targets: &[u32]) -> Result<(), WgpuError> {
        if self.broken {
            return Err(WgpuError::Broken);
        }
        self.check(inputs, targets)
    }

    /// One step through the layers of `layout`, timed where there is a
    /// `timer`.
    pub(crate) async fn step_at(
        &mut self,
        inputs: &[u32],
        targets: &[u32],
        train: &TrainConfig,
        layout: &LayerLayout,
        mut timer: Option<&mut Timer<'_>>,
    ) -> Result<StepReport, WgpuError> {
        let lr = train.lr_at(self.step);
        let settings = train.optimizer_settings(lr)?;
        let gpu = self.net.gpu.clone();
        let (loss, norm) = gpu
            .guarded(
                WgpuError::Device,
                self.gradients(inputs, targets, layout, timer.as_deref_mut()),
            )
            .await?;
        if !loss.is_finite() || !norm.is_finite() {
            return Err(ModelError::Diverged.into());
        }
        #[expect(clippy::cast_precision_loss, reason = "windows in a batch")]
        let mean = 1.0 / (inputs.len() / self.config.context_len) as f32;
        let factor = clip_factor(norm, train.grad_clip) * mean;
        self.broken = true;
        gpu.guarded(WgpuError::Device, async {
            self.update(lr, factor, settings.beta2, settings.weight_decay)?;
            self.lap(&mut timer, |p| &mut p.adam).await
        })
        .await?;
        self.broken = false;
        self.step = self.step.saturating_add(1);
        Ok(StepReport {
            loss,
            lr,
            grad_norm: norm,
            tokens: inputs.len(),
        })
    }

    /// The mean loss on a batch at the model's full depth, without learning:
    /// the targets alone, whatever the teacher.
    ///
    /// # Errors
    /// As [`WgpuTrainer::train_step`].
    pub async fn loss(&mut self, inputs: &[u32], targets: &[u32]) -> Result<f32, WgpuError> {
        if self.broken {
            return Err(WgpuError::Broken);
        }
        self.check(inputs, targets)?;
        let layout = self.config.layer_layout(None);
        let window = self.config.context_len;
        let gpu = self.net.gpu.clone();
        gpu.guarded(WgpuError::Device, async {
            let mut total = 0.0;
            let windows = inputs.chunks(window).zip(targets.chunks(window));
            for (input, target) in windows {
                self.forward(input, target, &layout)?;
                self.cross_entropy()?;
                let losses = self.net.gpu.download(&self.loss.losses).await?;
                total += losses.iter().sum::<f32>();
            }
            #[expect(clippy::cast_precision_loss, reason = "windows in a batch")]
            let windows = (inputs.len() / window) as f32;
            Ok::<_, WgpuError>(total / windows)
        })
        .await
    }

    fn check(&self, inputs: &[u32], targets: &[u32]) -> Result<(), WgpuError> {
        check_batch(inputs, targets, &self.config)?;
        check_vocabulary(inputs, &self.config)?;
        check_vocabulary(targets, &self.config)?;
        Ok(())
    }

    /// Runs a window to its logits.
    fn forward(
        &self,
        input: &[u32],
        target: &[u32],
        layout: &LayerLayout,
    ) -> Result<(), WgpuError> {
        let (net, loss, rows) = (&self.net, &self.loss, input.len());
        let ids: Vec<usize> = input.iter().map(|&id| id as usize).collect();
        net.gpu.write_words(&loss.ids, &ids)?;
        #[expect(clippy::cast_precision_loss, reason = "ids below a vocabulary's size")]
        let targets: Vec<f32> = target.iter().map(|&id| id as f32).collect();
        net.gpu.write(&loss.targets, &targets)?;
        let first = &self.acts[0].0.input;
        net.embed(&loss.ids, first, rows)?;
        for depth in 0..layout.depth() {
            let (acts, table) = &self.acts[depth];
            let out = match self.acts.get(depth + 1) {
                Some((following, _)) if depth + 1 < layout.depth() => &following.input,
                _ => &loss.hidden,
            };
            net.layer(layout.group(depth), acts, out, rows, Attend::Keeping(table))?;
        }
        net.head(&loss.hidden, &loss.normed, &loss.logits, rows)
    }

    fn cross_entropy(&self) -> Result<(), WgpuError> {
        let l = &self.loss;
        let buffers = [&l.logits, &l.targets, &l.weights, &l.d_logits, &l.losses];
        let sizes = [l.targets.len, self.net.sizes.vocab];
        self.net
            .gpu
            .cross_entropy(&self.kernels.cross_entropy, buffers, sizes)?;
        Ok(())
    }

    /// The loss against the targets and the teacher's distribution, whose
    /// pass over the window this runs first.
    fn distill(&self, input: &[u32], teacher: &Student) -> Result<(), WgpuError> {
        let (net, rows) = (&teacher.net, input.len());
        let ids: Vec<usize> = input.iter().map(|&id| id as usize).collect();
        net.gpu.write_words(&teacher.ids, &ids)?;
        net.embed(&teacher.ids, &teacher.acts.input, rows)?;
        for depth in 0..teacher.layout.depth() {
            let group = teacher.layout.group(depth);
            let acts = &teacher.acts;
            net.layer(group, acts, &acts.input, rows, Attend::Own)?;
        }
        net.head(&teacher.acts.input, &teacher.normed, &teacher.logits, rows)?;

        let l = &self.loss;
        let vocab = self.net.sizes.vocab;
        for [first, count] in pieces(rows, 3 * vocab, ELEMENTS_PER_DISPATCH) {
            let needs: [(usize, &[usize]); 4] = [
                (l.logits.len, &[rows, vocab]),
                (teacher.logits.len, &[rows, vocab]),
                (l.d_logits.len, &[rows, vocab]),
                (l.losses.len, &[rows]),
            ];
            shape::grid(&needs, [count, 1])?;
            let mut p = words(&[first, count, vocab])?;
            p.extend(teacher.alpha.to_le_bytes());
            p.extend(teacher.temperature.to_le_bytes());
            let storage = [
                (1, &l.logits),
                (2, &teacher.logits),
                (3, &l.targets),
                (4, &l.weights),
                (5, &l.d_logits),
                (6, &l.losses),
            ];
            let groups = [shape::int(count)?, 1];
            self.net
                .gpu
                .dispatch(&self.kernels.distill, &padded(p), &storage, groups);
        }
        Ok(())
    }

    /// Fills the gradients with the sum over the batch's windows. Returns the
    /// mean loss and the norm of the mean gradient.
    pub(crate) async fn gradients(
        &self,
        inputs: &[u32],
        targets: &[u32],
        layout: &LayerLayout,
        mut timer: Option<&mut Timer<'_>>,
    ) -> Result<(f32, f32), WgpuError> {
        let gpu = &self.net.gpu;
        let window = self.config.context_len;
        let windows = inputs.len() / window;
        for gradient in &self.grads {
            gpu.clear(gradient);
        }
        let losses = gpu.zeros(inputs.len())?;
        let pass = self.pass();
        self.lap(&mut timer, |p| &mut p.zero).await?;
        for (index, (input, target)) in inputs
            .chunks(window)
            .zip(targets.chunks(window))
            .enumerate()
        {
            self.forward(input, target, layout)?;
            self.lap(&mut timer, |p| &mut p.forward).await?;
            match &self.teacher {
                None => self.cross_entropy()?,
                Some(teacher) => self.distill(input, teacher)?,
            }
            gpu.copy(&self.loss.losses, &losses, index * window, window)?;
            self.lap(&mut timer, |p| &mut p.loss).await?;
            let last = &self.loss.hidden;
            pass.head(&self.loss.d_logits, &self.loss.normed, last)?;
            pass.layers(layout, &self.acts, input)?;
            self.lap(&mut timer, |p| &mut p.backward).await?;
        }
        let mut offset = 0;
        for gradient in &self.grads {
            let buffers = [gradient, &self.sums];
            offset += gpu.squares(&self.kernels.squares, buffers, offset)?;
        }
        self.lap(&mut timer, |p| &mut p.reduce).await?;
        let losses = gpu.download(&losses).await?;
        let sums = gpu.download(&self.sums).await?;
        self.lap(&mut timer, |p| &mut p.readback).await?;
        let squares: f64 = sums.iter().map(|&v| f64::from(v)).sum();
        #[expect(clippy::cast_precision_loss, reason = "windows in a batch")]
        let mean = 1.0 / windows as f32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a norm in the gradient's type"
        )]
        let norm = squares.sqrt() as f32;
        Ok((losses.iter().sum::<f32>() * mean, norm * mean))
    }

    pub(crate) fn pass(&self) -> Pass<'_> {
        Pass {
            net: &self.net,
            back: &self.back,
            grads: &self.grads,
            rows: self.config.context_len,
        }
    }

    /// Returns once the device has done all it was given: it reads a value
    /// back.
    pub(crate) async fn sync(&self) -> Result<(), WgpuError> {
        self.net.gpu.download_first(&self.whole, 1).await?;
        Ok(())
    }

    /// Waits for the device and counts the time since the last lap to
    /// `phase`, where there is a `timer`.
    async fn lap(
        &self,
        timer: &mut Option<&mut Timer<'_>>,
        phase: fn(&mut PhaseTimings) -> &mut f64,
    ) -> Result<(), WgpuError> {
        if let Some(timer) = timer {
            self.sync().await?;
            timer.lap(phase);
        }
        Ok(())
    }

    /// Updates the weights with the gradients times `factor`.
    pub(crate) fn update(
        &mut self,
        lr: f32,
        factor: f32,
        beta2: f32,
        weight_decay: f32,
    ) -> Result<(), WgpuError> {
        let step = self.updates.saturating_add(1);
        let [correct1, correct2] = bias_corrections_for(step, beta2);
        let tensors = self.params.iter().zip(&self.net.weights).zip(&self.grads);
        for ((param, weights), gradient) in tensors {
            let decay = if param.decays { weight_decay } else { 0.0 };
            let floats = [
                lr, factor, correct1, correct2, ADAM_BETA1, beta2, ADAM_EPS, decay,
            ];
            let update = Update {
                weights,
                gradient,
                first: &param.m,
                second: &param.v,
                rows: &self.whole,
                width: gradient.len,
                start: param.range.start,
            };
            self.net
                .gpu
                .adamw(&self.kernels.adamw, &update, floats, step)?;
        }
        self.updates = step;
        Ok(())
    }

    /// The weights as of the last step.
    ///
    /// # Errors
    /// What the device refuses.
    pub async fn weights(&self) -> Result<ModelWeights, WgpuError> {
        let mut weights = ModelWeights::zeros(&self.config)?;
        let tensors = weights.tensors_mut().filter(|tensor| !tensor.is_empty());
        for (tensor, held) in tensors.zip(&self.net.weights) {
            *tensor = self.net.gpu.download_stored(held).await?;
        }
        Ok(weights)
    }

    /// The optimizer's state, in the order of [`ModelWeights::tensors`].
    ///
    /// # Errors
    /// What the device refuses.
    pub async fn optimizer(&self) -> Result<AdamW, WgpuError> {
        let count = ModelWeights::count(&self.config)?;
        let mut state =
            AdamW::new(count).map_err(|error| ComputeError::Allocation(error.to_string()))?;
        state.step = self.updates;
        for param in &self.params {
            let range = param.range.clone();
            let first = self.net.gpu.download_stored(&param.m).await?;
            state.first[range.clone()].copy_from_slice(&first);
            let second = self.net.gpu.download_stored(&param.v).await?;
            state.second[range].copy_from_slice(&second);
        }
        Ok(state)
    }
}
