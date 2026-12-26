//! Writing text on the device, one token at a time with cached keys and
//! values, as [`hmmly_ml_llm::generate::CpuDecoder`] does on the CPU.

use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_llm::config::{LayerLayout, ModelConfig};
use hmmly_ml_llm::generate::Decoder;
use hmmly_ml_llm::model::{ModelError, ModelWeights, prefill};
use hmmly_ml_wgpu::{Gpu, Values};
use hmmly_tokenizer::BOS;

use crate::WgpuError;
use crate::net::{Acts, Attend, Net};

/// A model on the device that has read some tokens.
///
/// The prompt is read on the CPU, whose keys and values the device then
/// takes; each token after it is computed there. It advances asynchronously,
/// so it drives a generation by
/// [`pick`](hmmly_ml_llm::generate::Generation::pick) and
/// [`accept`](hmmly_ml_llm::generate::Generation::accept).
pub struct WgpuDecoder<'a> {
    weights: &'a ModelWeights,
    config: &'a ModelConfig,
    net: Net,
    acts: Acts,
    /// The keys and values of each layer.
    caches: Vec<(Values, Values)>,
    id: Values,
    normed: Values,
    scores: Values,
    layout: LayerLayout,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

impl<'a> WgpuDecoder<'a> {
    /// Puts the model on `device` and reads `prompt`, as
    /// [`CpuDecoder::new`](hmmly_ml_llm::generate::CpuDecoder::new) does.
    ///
    /// # Errors
    /// As there, a model the kernels do not compute, or one the device cannot
    /// hold. Nothing falls back to the CPU.
    pub async fn new(
        device: &WgpuDevice,
        weights: &'a ModelWeights,
        config: &'a ModelConfig,
        prompt: &[u32],
        core_loops: Option<usize>,
    ) -> Result<Self, WgpuError> {
        Self::on(Gpu::new(device), weights, config, prompt, core_loops).await
    }

    pub(crate) async fn on(
        gpu: Gpu,
        weights: &'a ModelWeights,
        config: &'a ModelConfig,
        prompt: &[u32],
        core_loops: Option<usize>,
    ) -> Result<Self, WgpuError> {
        let guard = gpu.clone();
        guard
            .guarded(WgpuError::Device, async {
                let net = Net::new(gpu.clone(), config, weights, 1)?;
                let window = config.context_len;
                let kv = window * net.sizes.kv;
                let caches = (0..config.layer_layout(None).depth())
                    .map(|_| Ok((gpu.zeros(kv)?, gpu.zeros(kv)?)))
                    .collect::<Result<_, WgpuError>>()?;
                let mut decoder = Self {
                    acts: Acts::new(&gpu, net.sizes, 1)?,
                    caches,
                    id: gpu.zeros(1)?,
                    normed: gpu.zeros(net.sizes.hidden)?,
                    scores: gpu.zeros(net.sizes.vocab)?,
                    layout: config.layer_layout(core_loops),
                    tokens: Vec::new(),
                    logits: Vec::new(),
                    net,
                    weights,
                    config,
                };
                let start = prompt.len().saturating_sub(window);
                let tokens = if prompt.is_empty() {
                    &[BOS][..]
                } else {
                    &prompt[start..]
                };
                decoder.read(tokens)?;
                Ok::<_, WgpuError>(decoder)
            })
            .await
    }

    /// Reads `tokens` from the start of the context.
    fn read(&mut self, tokens: &[u32]) -> Result<(), WgpuError> {
        let (logits, cache) = prefill(self.weights, self.config, tokens, &self.layout)?;
        for (depth, (keys, values)) in self.caches.iter().enumerate() {
            if let Some((k, v)) = cache.keys_and_values(depth) {
                // The newest keys, a window of them at most: each goes to its
                // own position.
                let at = tokens.len() * self.net.sizes.kv - k.len();
                self.net.gpu.write_at(keys, at, k)?;
                self.net.gpu.write_at(values, at, v)?;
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
        let vocab = self.config.vocab_size;
        if usize::try_from(token).is_ok_and(|id| id >= vocab) {
            return Err(ModelError::Token {
                id: token,
                vocab_size: vocab,
            }
            .into());
        }
        let gpu = self.net.gpu.clone();
        gpu.guarded(WgpuError::Device, async {
            let window = self.config.context_len;
            // A cached key carries the rotation of its position, so a full
            // context cannot slide: it starts again from the newest half.
            if self.tokens.len() >= window {
                let keep = (window / 2).max(1);
                let newest = self.tokens[self.tokens.len() - keep..].to_vec();
                self.read(&newest)?;
            }
            self.step(token)?;
            self.logits = self.net.gpu.download(&self.scores).await?;
            self.tokens.push(token);
            Ok(())
        })
        .await
    }

    /// Leaves in `scores` the logits after `token` joins the context.
    fn step(&self, token: u32) -> Result<(), WgpuError> {
        let (net, acts) = (&self.net, &self.acts);
        let position = self.tokens.len();
        net.gpu.write_words(&self.id, &[token as usize])?;
        net.embed(&self.id, &acts.input, 1)?;
        for depth in 0..self.layout.depth() {
            let (keys, values) = &self.caches[depth];
            let attend = Attend::After(keys, values, position);
            net.layer(self.layout.group(depth), acts, &acts.input, 1, attend)?;
        }
        net.head(&acts.input, &self.normed, &self.scores, 1)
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
