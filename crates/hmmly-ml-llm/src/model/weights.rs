//! The weights of a model, their shapes and their fresh values.

use hmmly_compute_cpu::{reserve_f32, zeroed_f32};
use hmmly_ml_ops::PseudoRandom;

use super::ModelError;
use crate::config::ModelConfig;

/// Tensors of one layer, in the order of [`LayerWeights::tensors`].
const LAYER_TENSORS: usize = 10;

/// One layer's weights. A matrix is `[out, in]`, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerWeights {
    /// Per-layer embedding, `[vocab, hidden]`; empty without it.
    pub ple: Vec<f32>,
    /// Gain of the norm before attention, `[hidden]`.
    pub attn_norm_gain: Vec<f32>,
    /// Query projection, `[hidden, hidden]`.
    pub wq: Vec<f32>,
    /// Key projection, `[kv, hidden]`.
    pub wk: Vec<f32>,
    /// Value projection, `[kv, hidden]`.
    pub wv: Vec<f32>,
    /// Attention output projection, `[hidden, hidden]`.
    pub wo: Vec<f32>,
    /// Gain of the norm before the feed-forward block, `[hidden]`.
    pub mlp_norm_gain: Vec<f32>,
    /// Gate projection (the only one when ungated), `[ffn, hidden]`.
    pub w_gate: Vec<f32>,
    /// Up projection, `[ffn, hidden]`; empty when ungated.
    pub w_up: Vec<f32>,
    /// Down projection, `[hidden, ffn]`.
    pub w_down: Vec<f32>,
}

impl LayerWeights {
    /// The tensors, in the fixed order checkpoints and optimizers use.
    #[must_use]
    pub fn tensors(&self) -> [&Vec<f32>; LAYER_TENSORS] {
        [
            &self.ple,
            &self.attn_norm_gain,
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo,
            &self.mlp_norm_gain,
            &self.w_gate,
            &self.w_up,
            &self.w_down,
        ]
    }

    /// [`LayerWeights::tensors`], mutably.
    pub fn tensors_mut(&mut self) -> [&mut Vec<f32>; LAYER_TENSORS] {
        [
            &mut self.ple,
            &mut self.attn_norm_gain,
            &mut self.wq,
            &mut self.wk,
            &mut self.wv,
            &mut self.wo,
            &mut self.mlp_norm_gain,
            &mut self.w_gate,
            &mut self.w_up,
            &mut self.w_down,
        ]
    }

    fn from_tensors(tensors: [Vec<f32>; LAYER_TENSORS]) -> Self {
        let [
            ple,
            attn_norm_gain,
            wq,
            wk,
            wv,
            wo,
            mlp_norm_gain,
            w_gate,
            w_up,
            w_down,
        ] = tensors;
        Self {
            ple,
            attn_norm_gain,
            wq,
            wk,
            wv,
            wo,
            mlp_norm_gain,
            w_gate,
            w_up,
            w_down,
        }
    }
}

/// How a fresh tensor is filled.
#[derive(Clone, Copy)]
enum Fill {
    /// Every value the same: the norm gains.
    Constant(f32),
    /// Normal values with this standard deviation.
    Normal(f32),
}

impl Fill {
    fn tensor(self, len: usize, rng: &mut PseudoRandom) -> Result<Vec<f32>, ModelError> {
        let mut tensor = reserve_f32(len)?;
        match self {
            Self::Constant(value) => tensor.resize(len, value),
            Self::Normal(std) => tensor.extend((0..len).map(|_| rng.next_gaussian() * std)),
        }
        Ok(tensor)
    }
}

/// Element counts of the model's tensors.
struct Lengths {
    embed: usize,
    layer: [usize; LAYER_TENSORS],
    hidden: usize,
}

fn lengths(config: &ModelConfig) -> Result<Lengths, ModelError> {
    config.validate()?;
    let (hidden, ffn, kv) = (config.hidden_dim, config.ffn_dim(), config.kv_dim());
    let product = |a: usize, b: usize| a.checked_mul(b).ok_or(ModelError::Shape);
    let embed = product(config.vocab_size, hidden)?;
    let square = product(hidden, hidden)?;
    let keys = product(kv, hidden)?;
    let wide = product(ffn, hidden)?;
    let layer = [
        if config.use_ple { embed } else { 0 },
        hidden,
        square,
        keys,
        keys,
        square,
        hidden,
        wide,
        if config.activation.is_gated() {
            wide
        } else {
            0
        },
        wide,
    ];
    Ok(Lengths {
        embed,
        layer,
        hidden,
    })
}

impl Lengths {
    /// Values in a model with `layers` distinct sets of layer weights.
    fn total(&self, layers: usize) -> Option<usize> {
        let layer = self
            .layer
            .iter()
            .try_fold(0_usize, |a, &b| a.checked_add(b))?;
        layer
            .checked_mul(layers)?
            .checked_add(self.embed)?
            .checked_add(self.hidden)
    }
}

/// A model's weights; also the shape of its gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelWeights {
    /// Token embedding and, tied to it, the output head, `[vocab, hidden]`.
    pub embed: Vec<f32>,
    /// One entry per distinct set of layer weights.
    pub layers: Vec<LayerWeights>,
    /// Gain of the final norm, `[hidden]`.
    pub final_norm_gain: Vec<f32>,
}

/// Gradients mirror [`ModelWeights`], tensor for tensor.
pub type Gradients = ModelWeights;

impl ModelWeights {
    /// Scalar values a model of this shape holds; allocates nothing.
    ///
    /// # Errors
    /// An invalid configuration, or a count that does not fit.
    pub fn count(config: &ModelConfig) -> Result<usize, ModelError> {
        lengths(config)?
            .total(config.unique_layer_count())
            .ok_or(ModelError::Shape)
    }

    /// All zeros, the start of a gradient sum.
    ///
    /// # Errors
    /// An invalid configuration, or a shape that cannot be allocated.
    pub fn zeros(config: &ModelConfig) -> Result<Self, ModelError> {
        let lengths = lengths(config)?;
        let mut layers = reserve_layers(config.unique_layer_count())?;
        for _ in 0..config.unique_layer_count() {
            let mut tensors: [Vec<f32>; LAYER_TENSORS] = Default::default();
            for (tensor, len) in tensors.iter_mut().zip(lengths.layer) {
                *tensor = zeroed_f32(len)?;
            }
            layers.push(LayerWeights::from_tensors(tensors));
        }
        Ok(Self {
            embed: zeroed_f32(lengths.embed)?,
            layers,
            final_norm_gain: zeroed_f32(lengths.hidden)?,
        })
    }

    /// Fresh weights for training, the same for the same seed.
    ///
    /// # Errors
    /// As [`ModelWeights::zeros`].
    #[expect(
        clippy::cast_precision_loss,
        reason = "a width or depth, far below f32's 2^24"
    )]
    pub fn init(config: &ModelConfig, seed: u64) -> Result<Self, ModelError> {
        let lengths = lengths(config)?;
        let mut rng = PseudoRandom::seed_from_u64(seed);
        let inverse_root = |width: usize| 1.0 / (width as f32).sqrt();
        let from_hidden = Fill::Normal(inverse_root(config.hidden_dim));
        // The two projections that write into the residual stream are
        // divided by sqrt(2 * depth): every depth position adds into the
        // same stream, whether or not it shares its weights (GPT-2's rule).
        let residual = 1.0 / (2.0 * config.num_layers as f32).sqrt();
        let fills = [
            Fill::Normal(0.02),
            Fill::Constant(1.0),
            from_hidden,
            from_hidden,
            from_hidden,
            Fill::Normal(residual * inverse_root(config.hidden_dim)),
            Fill::Constant(1.0),
            from_hidden,
            from_hidden,
            Fill::Normal(residual * inverse_root(config.ffn_dim())),
        ];
        let embed = Fill::Normal(0.02).tensor(lengths.embed, &mut rng)?;
        let mut layers = reserve_layers(config.unique_layer_count())?;
        for _ in 0..config.unique_layer_count() {
            let mut tensors: [Vec<f32>; LAYER_TENSORS] = Default::default();
            for ((tensor, len), fill) in tensors.iter_mut().zip(lengths.layer).zip(fills) {
                *tensor = fill.tensor(len, &mut rng)?;
            }
            layers.push(LayerWeights::from_tensors(tensors));
        }
        Ok(Self {
            embed,
            layers,
            final_norm_gain: Fill::Constant(1.0).tensor(lengths.hidden, &mut rng)?,
        })
    }

    /// Refuses weights that do not have exactly the shape of `config`.
    ///
    /// # Errors
    /// An invalid configuration, or [`ModelError::Shape`].
    pub fn check(&self, config: &ModelConfig) -> Result<(), ModelError> {
        let lengths = lengths(config)?;
        let layers_fit = self.layers.len() == config.unique_layer_count()
            && self
                .layers
                .iter()
                .all(|layer| layer.tensors().map(Vec::len) == lengths.layer);
        if self.embed.len() != lengths.embed
            || self.final_norm_gain.len() != lengths.hidden
            || !layers_fit
        {
            return Err(ModelError::Shape);
        }
        Ok(())
    }

    /// Every tensor, in the fixed order checkpoints and optimizers use: the
    /// embedding, each layer's [`LayerWeights::tensors`], the final gain.
    pub fn tensors(&self) -> impl Iterator<Item = &Vec<f32>> {
        std::iter::once(&self.embed)
            .chain(self.layers.iter().flat_map(LayerWeights::tensors))
            .chain(std::iter::once(&self.final_norm_gain))
    }

    /// [`ModelWeights::tensors`], mutably.
    pub fn tensors_mut(&mut self) -> impl Iterator<Item = &mut Vec<f32>> {
        std::iter::once(&mut self.embed)
            .chain(self.layers.iter_mut().flat_map(LayerWeights::tensors_mut))
            .chain(std::iter::once(&mut self.final_norm_gain))
    }

    /// Whether weight decay applies to each of [`ModelWeights::tensors`], in
    /// their order: to matrices and embedding tables, not to the norm gains,
    /// which start at 1 and would only be shrunk.
    pub fn decays(&self) -> impl Iterator<Item = bool> {
        let layer = [true, false, true, true, true, true, false, true, true, true];
        std::iter::once(true)
            .chain(self.layers.iter().flat_map(move |_| layer))
            .chain(std::iter::once(false))
    }

    /// Scalar values held.
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.tensors().map(Vec::len).sum()
    }
}

fn reserve_layers(count: usize) -> Result<Vec<LayerWeights>, ModelError> {
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(count)
        .map_err(|_| hmmly_ml_ops::OpError::Allocation)?;
    Ok(layers)
}
