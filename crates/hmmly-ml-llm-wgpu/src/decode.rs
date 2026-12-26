//! Writing text on the device, one token at a time with cached keys and
//! values, as [`hmmly_ml_llm::generate::CpuDecoder`] does on the CPU.

use std::sync::Arc;

use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_llm::config::{LayerLayout, ModelConfig};
use hmmly_ml_llm::generate::{Decoder, prompt_window, restart_window};
use hmmly_ml_llm::model::{ModelWeights, check_vocabulary, prefill};
use hmmly_ml_wgpu::{Gpu, Values};

use crate::WgpuError;
use crate::net::{Acts, Attend, Net};

/// A model on the device, to write with: uploaded once, then read by one
/// [`WgpuDecoder`] after another.
pub struct WgpuModel {
    /// The CPU's copy, which reads the prompts.
    weights: Arc<ModelWeights>,
    config: ModelConfig,
    net: Net,
    acts: Acts,
    /// The keys and values of each layer.
    caches: Vec<(Values, Values)>,
    id: Values,
    normed: Values,
    scores: Values,
}

impl WgpuModel {
    /// Puts the model on `device`.
    ///
    /// # Errors
    /// Weights of another shape, a model the kernels do not compute, or one
    /// the device cannot hold. Nothing falls back to the CPU.
    pub async fn upload(
        device: &WgpuDevice,
        weights: Arc<ModelWeights>,
        config: ModelConfig,
    ) -> Result<Self, WgpuError> {
        Self::on(Gpu::new(device), weights, config).await
    }

    pub(crate) async fn on(
        gpu: Gpu,
        weights: Arc<ModelWeights>,
        config: ModelConfig,
    ) -> Result<Self, WgpuError> {
        let guard = gpu.clone();
        guard
            .guarded(WgpuError::Device, async {
                let net = Net::new(gpu.clone(), &config, &weights, 1)?;
                let kv = config.context_len * net.sizes.kv;
                let caches = (0..config.layer_layout(None).depth())
                    .map(|_| Ok((gpu.zeros(kv)?, gpu.zeros(kv)?)))
                    .collect::<Result<_, WgpuError>>()?;
                Ok::<_, WgpuError>(Self {
                    acts: Acts::new(&gpu, net.sizes, 1)?,
                    caches,
                    id: gpu.zeros(1)?,
                    normed: gpu.zeros(net.sizes.hidden)?,
                    scores: gpu.zeros(net.sizes.vocab)?,
                    net,
                    weights,
                    config,
                })
            })
            .await
    }

    /// The model's shape.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
}

/// A model on the device that has read some tokens.
///
/// The prompt is read on the CPU, whose keys and values the device then
/// takes; each token after it is computed there. It advances asynchronously,
/// so it drives a generation by
/// [`pick`](hmmly_ml_llm::generate::Generation::pick) and
/// [`accept`](hmmly_ml_llm::generate::Generation::accept).
pub struct WgpuDecoder<'a> {
    model: &'a mut WgpuModel,
    layout: LayerLayout,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

impl<'a> WgpuDecoder<'a> {
    /// Reads `prompt` with `model`, as
    /// [`CpuDecoder::new`](hmmly_ml_llm::generate::CpuDecoder::new) does.
    ///
    /// # Errors
    /// As there, and what the device refuses.
    pub async fn new(
        model: &'a mut WgpuModel,
        prompt: &[u32],
        core_loops: Option<usize>,
    ) -> Result<Self, WgpuError> {
        let gpu = model.net.gpu.clone();
        gpu.guarded(WgpuError::Device, async {
            let window = model.config.context_len;
            let mut decoder = Self {
                layout: model.config.layer_layout(core_loops),
                tokens: Vec::new(),
                logits: Vec::new(),
                model,
            };
            decoder.read(prompt_window(prompt, window))?;
            Ok::<_, WgpuError>(decoder)
        })
        .await
    }

    /// Reads `tokens` from the start of the context.
    fn read(&mut self, tokens: &[u32]) -> Result<(), WgpuError> {
        let model = &*self.model;
        let (logits, cache) = prefill(&model.weights, &model.config, tokens, &self.layout)?;
        for (depth, (keys, values)) in model.caches.iter().enumerate() {
            if let Some((k, v)) = cache.keys_and_values(depth) {
                // The newest keys, a window of them at most: each goes to its
                // own position.
                let at = tokens.len() * model.net.sizes.kv - k.len();
                model.net.gpu.write_at(keys, at, k)?;
                model.net.gpu.write_at(values, at, v)?;
            }
        }
        self.tokens = tokens.to_vec();
        self.logits = logits;
        Ok(())
    }

    /// Reads one more token.
    ///
    /// # Errors
    /// A token the model refuses, or what the device refuses; the decoder is
    /// then no longer usable.
    pub async fn advance(&mut self, token: u32) -> Result<(), WgpuError> {
        check_vocabulary(&[token], &self.model.config)?;
        let gpu = self.model.net.gpu.clone();
        gpu.guarded(WgpuError::Device, async {
            if let Some(newest) = restart_window(&self.tokens, self.model.config.context_len) {
                let newest = newest.to_vec();
                self.read(&newest)?;
            }
            self.step(token)?;
            self.logits = self.model.net.gpu.download(&self.model.scores).await?;
            self.tokens.push(token);
            Ok(())
        })
        .await
    }

    /// Leaves in `scores` the logits after `token` joins the context.
    fn step(&self, token: u32) -> Result<(), WgpuError> {
        let model = &*self.model;
        let (net, acts) = (&model.net, &model.acts);
        let position = self.tokens.len();
        net.gpu.write_words(&model.id, &[token as usize])?;
        net.embed(&model.id, &acts.input, 1)?;
        for depth in 0..self.layout.depth() {
            let (keys, values) = &model.caches[depth];
            let attend = Attend::After(keys, values, position);
            let group = self.layout.group(depth);
            net.add_ple(group, &model.id, &acts.input)?;
            net.layer(group, acts, &acts.input, 1, attend)?;
        }
        net.head(&acts.input, &model.normed, &model.scores, 1)
    }
}

impl Decoder for WgpuDecoder<'_> {
    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}
