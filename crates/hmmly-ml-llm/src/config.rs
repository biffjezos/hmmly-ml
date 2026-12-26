//! Model topology configuration: the handful of "layers / nodes" knobs, the
//! derived sizes, and a memory estimate so a caller can refuse a shape that
//! will not fit.
//!
//! Architecture:
//! - one shared input embedding table, weight-tied with the output head;
//! - per layer: RMS norm, `RoPE` causal (optionally sliding-window) self
//!   attention and residual, then RMS norm, the feed-forward block and
//!   residual, optionally plus a per-layer embedding gathered by token id
//!   (a plain vector lookup, no matmul);
//! - a final RMS norm before the tied output projection.

use hmmly_ml_ops::PseudoRandom;
use hmmly_tokenizer::BASE_VOCAB_SIZE;

pub use hmmly_ml_ops::Activation;

/// The shape of a model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelConfig {
    /// Number of transformer blocks.
    pub num_layers: usize,
    /// Model/residual width ("nodes").
    pub hidden_dim: usize,
    /// Number of attention heads. Must divide `hidden_dim`.
    pub num_heads: usize,
    /// Number of key/value heads (grouped-query attention). Must divide
    /// `num_heads`; equal to it means ordinary multi-head attention.
    ///
    /// Query heads are cheap — they read from the residual stream and
    /// throw the result away each step. Key/value heads are expensive
    /// twice over: they add parameters to `Wk`/`Wv`, and every token
    /// generated has to keep its keys and values around for the rest of
    /// the generation. Sharing one KV head across a group of query heads
    /// is the standard way to buy attention capacity without paying for
    /// either, and it's what makes a long generation's KV cache fit.
    pub num_kv_heads: usize,
    /// Max sequence length the model is trained/run with.
    pub context_len: usize,
    /// Size of the tokenizer's vocabulary, which fixes the embedding
    /// table and the tied output head. It is not a free knob: it must
    /// match the tokenizer the weights were trained with, or every token
    /// id means something different. `BASE_VOCAB_SIZE` is plain byte
    /// level (no merges learned).
    pub vocab_size: usize,
    /// `RoPE` frequency base. 10000 is the original paper's value and is
    /// right for short contexts; larger bases slow the low-frequency
    /// rotations down so positions stay distinguishable further out.
    pub rope_theta: f32,
    /// Whether each layer carries its own embedding table (Gemma 3n's
    /// per-layer embeddings), gathered by token id and added straight
    /// into that layer's residual stream.
    ///
    /// Off by default now, and that's a real reversal: with the old
    /// 259-token byte vocabulary a PLE table was a few tens of KB and
    /// essentially free. At an 8k BPE vocabulary each one is
    /// `vocab * hidden` — the same size as the entire input embedding —
    /// so a 6-layer model spends *more* parameters on PLE tables than on
    /// attention and MLP combined. That is not where this size of model
    /// should be spending them.
    pub use_ple: bool,
    /// Sliding-window attention span (Mistral-style): each position only
    /// attends to the `local_window` tokens before it instead of the full
    /// causal history. Attention cost scales as `context_len * local_window`
    /// instead of `context_len^2`, which matters once `context_len` is
    /// pushed up for book/script-length material. Set equal to (or above)
    /// `context_len` to disable and use plain full causal attention.
    pub local_window: usize,
    /// Whether — and how — depth positions share weights instead of each
    /// having their own. See `LayerSharing` and `layer_layout`.
    pub layer_sharing: LayerSharing,
    /// The feed-forward activation. It fixes the FFN width and how many
    /// weight matrices the block has, so it is stored with the model.
    pub activation: Activation,
}

/// How `num_layers` depth positions map to weight sets. Two independent
/// techniques in the same family, not variants of one setting a user
/// picks a number for:
///
/// - `UniformGroups` (ALBERT-style static grouping — Lan, Chen, Goodman,
///   Gimpel, Sharma & Soricut, *ALBERT: A Lite BERT for Self-Supervised
///   Learning of Language Representations*, 2019, arXiv:1909.11942; the
///   general "recurrent depth" family traces to Dehghani, Gouws, Vinyals,
///   Uszkoreit & Kaiser, *Universal Transformers*, 2018,
///   arXiv:1807.03819) fixes the grouping at model-creation time — a pure
///   function of `ModelConfig` alone.
/// - `RecurrentCore` (Geiping, `McLeish`, Jain, Kirchenbauer, Singh,
///   Bartoldson, Kailkhura, Bhatele & Goldstein, *Scaling up Test-Time
///   Compute with Latent Reasoning: A Recurrent Depth Approach*, 2025,
///   arXiv:2502.05171) does not: how many times the core loops is a
///   per-call choice — sampled per training step, chosen freely at
///   inference — so it needs `layer_layout`'s `core_loops` argument,
///   which `UniformGroups`/`Off` simply ignore.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerSharing {
    /// Every depth position has its own weights — today's default.
    Off,
    /// `num_layers` divided into `unique_layers` equal-length contiguous
    /// spans; must evenly divide `num_layers`.
    UniformGroups {
        /// Number of distinct weight sets.
        unique_layers: usize,
    },
    /// `prelude_layers` non-shared layers, then one shared "core" weight
    /// set looped some number of times in `core_loop_min..=core_loop_max`,
    /// then `coda_layers` non-shared layers. `num_layers` must equal
    /// `prelude_layers + core_loop_max + coda_layers` — the *maximum*
    /// total depth, which is what every buffer is sized to;
    /// a call that loops fewer than `core_loop_max` times just leaves the
    /// tail of that buffer unused.
    RecurrentCore {
        /// Non-shared layers before the core.
        prelude_layers: usize,
        /// Non-shared layers after the core.
        coda_layers: usize,
        /// Fewest times the core runs.
        core_loop_min: usize,
        /// Most times the core runs.
        core_loop_max: usize,
    },
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            num_layers: 4,
            hidden_dim: 128,
            num_heads: 4,
            num_kv_heads: 4,
            context_len: 256,
            local_window: 256,
            vocab_size: BASE_VOCAB_SIZE,
            rope_theta: DEFAULT_ROPE_THETA,
            use_ple: false,
            layer_sharing: LayerSharing::Off,
            activation: Activation::default(),
        }
    }
}

/// Why a configuration is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// `num_heads` does not divide `hidden_dim`.
    HeadsMustDivideHidden {
        /// The configured width.
        hidden_dim: usize,
        /// The configured head count.
        num_heads: usize,
    },
    /// `num_kv_heads` does not divide `num_heads`.
    KvHeadsMustDivideHeads {
        /// The configured head count.
        num_heads: usize,
        /// The configured key/value head count.
        num_kv_heads: usize,
    },
    /// The head width is odd, so `RoPE` cannot pair its dimensions.
    HeadDimMustBeEven {
        /// `hidden_dim / num_heads`.
        head_dim: usize,
    },
    /// A field is below its minimum.
    TooSmall {
        /// The field's name.
        field: &'static str,
        /// The smallest accepted value.
        min: usize,
    },
    /// `rope_theta` is not a finite number above 1.
    RopeTheta,
    /// The training memory is over the limit given to
    /// [`ModelConfig::check_memory`].
    TooLarge {
        /// Estimated bytes to train.
        training_bytes: u64,
        /// The caller's limit.
        limit: u64,
    },
    /// `unique_layers` does not evenly divide `num_layers`.
    UniqueLayersMustDivideNumLayers {
        /// The configured depth.
        num_layers: usize,
        /// The configured number of weight sets.
        unique_layers: usize,
    },
    /// `core_loop_min` is greater than `core_loop_max`.
    CoreLoopRangeInverted {
        /// The configured minimum.
        core_loop_min: usize,
        /// The configured maximum.
        core_loop_max: usize,
    },
    /// `prelude_layers + core_loop_max + coda_layers` is not `num_layers`.
    RecurrentCoreDepthMismatch {
        /// The sum.
        expected: usize,
        /// The configured depth.
        num_layers: usize,
    },
    /// The weight on a distillation teacher is not from 0 to 1.
    TeacherWeight,
    /// The distillation temperature is not a finite number above 0.
    Temperature,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::HeadsMustDivideHidden {
                hidden_dim,
                num_heads,
            } => {
                write!(
                    f,
                    "num_heads ({num_heads}) must evenly divide hidden_dim ({hidden_dim})"
                )
            }
            ConfigError::KvHeadsMustDivideHeads {
                num_heads,
                num_kv_heads,
            } => {
                write!(
                    f,
                    "num_kv_heads ({num_kv_heads}) must evenly divide num_heads ({num_heads})"
                )
            }
            ConfigError::HeadDimMustBeEven { head_dim } => {
                write!(
                    f,
                    "hidden_dim / num_heads ({head_dim}) must be even (needed for RoPE pairing)"
                )
            }
            ConfigError::TooSmall { field, min } => {
                write!(f, "{field} must be at least {min}")
            }
            ConfigError::TeacherWeight => write!(f, "teacher weight must be from 0 to 1"),
            ConfigError::Temperature => write!(f, "temperature must be a finite number above 0"),
            ConfigError::RopeTheta => write!(f, "rope_theta must be a finite number above 1"),
            ConfigError::TooLarge {
                training_bytes,
                limit,
            } => write!(
                f,
                "this shape needs about {} MB to train, over the {} MB \
                 available — reduce context length, attention window, layers, or nodes \
                 (the attention cache alone costs layers x heads x context x window floats)",
                training_bytes / (1024 * 1024),
                limit / (1024 * 1024),
            ),
            ConfigError::UniqueLayersMustDivideNumLayers {
                num_layers,
                unique_layers,
            } => {
                write!(
                    f,
                    "unique_layers ({unique_layers}) must evenly divide num_layers ({num_layers})"
                )
            }
            ConfigError::CoreLoopRangeInverted {
                core_loop_min,
                core_loop_max,
            } => {
                write!(
                    f,
                    "core loop minimum ({core_loop_min}) must not exceed the maximum ({core_loop_max})"
                )
            }
            ConfigError::RecurrentCoreDepthMismatch {
                expected,
                num_layers,
            } => {
                write!(
                    f,
                    "layers ({num_layers}) must equal prelude + max core loops + coda ({expected})"
                )
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// Smallest vocabulary [`ModelConfig::auto_vocab_size`] suggests.
pub const MIN_AUTO_VOCAB_SIZE: usize = 512;
/// Largest vocabulary [`ModelConfig::auto_vocab_size`] suggests: what the
/// logits buffer and the embedding table can reasonably cost.
pub const MAX_AUTO_VOCAB_SIZE: usize = 32768;

/// `RoPE` frequency base used unless a config says otherwise.
pub const DEFAULT_ROPE_THETA: f32 = 10000.0;

/// The distillation settings a trainer checks before it accepts a teacher:
/// the weight on the teacher is a share, and the softening temperature is
/// positive.
///
/// # Errors
/// [`ConfigError::TeacherWeight`] or [`ConfigError::Temperature`].
pub fn validate_distillation(alpha: f32, temperature: f32) -> Result<(), ConfigError> {
    if !(0.0..=1.0).contains(&alpha) {
        return Err(ConfigError::TeacherWeight);
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(ConfigError::Temperature);
    }
    Ok(())
}

/// The depth-position-to-weight-group mapping for one forward, decode or
/// backward call, from [`ModelConfig::layer_layout`].
///
/// A pure function of `ModelConfig` when sharing is `Off` or
/// `UniformGroups`, so building one costs nothing conceptually new there.
/// `RecurrentCore` is why this exists as its own type rather than a
/// `layer_group(depth)` method: which group answers for a depth position
/// depends on `core_loops`, a per-call value, so the mapping is built
/// once per call instead of being a fixed fact about the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerLayout {
    groups: Vec<usize>,
}

impl LayerLayout {
    /// This call's total depth — `num_layers` unless sharing is
    /// `RecurrentCore` with `core_loops < core_loop_max`.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.groups.len()
    }

    /// Which weight-set group answers for `depth` (`0..self.depth()`).
    ///
    /// # Panics
    /// If `depth` is not below [`LayerLayout::depth`].
    #[must_use]
    pub fn group(&self, depth: usize) -> usize {
        self.groups[depth]
    }
}

impl ModelConfig {
    /// This step's core loop count, sampled uniformly from
    /// `core_loop_min..=core_loop_max` — `None` (every depth position, as
    /// usual) unless `layer_sharing` is `RecurrentCore`.
    ///
    /// # Panics
    /// Never: the range sampled from holds at least one value.
    pub fn sample_core_loops(&self, rng: &mut PseudoRandom) -> Option<usize> {
        match self.layer_sharing {
            LayerSharing::RecurrentCore {
                core_loop_min,
                core_loop_max,
                ..
            } => {
                let span = core_loop_max.saturating_sub(core_loop_min) + 1;
                Some(core_loop_min + rng.gen_range(span).expect("span is at least 1"))
            }
            LayerSharing::Off | LayerSharing::UniformGroups { .. } => None,
        }
    }

    /// The shape's own rules; memory is [`ModelConfig::check_memory`].
    ///
    /// # Errors
    /// The first rule the shape breaks.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.num_layers == 0 {
            return Err(ConfigError::TooSmall {
                field: "num_layers",
                min: 1,
            });
        }
        if self.hidden_dim < 8 {
            return Err(ConfigError::TooSmall {
                field: "hidden_dim",
                min: 8,
            });
        }
        if self.num_heads == 0 {
            return Err(ConfigError::TooSmall {
                field: "num_heads",
                min: 1,
            });
        }
        if self.context_len < 2 {
            return Err(ConfigError::TooSmall {
                field: "context_len",
                min: 2,
            });
        }
        if self.local_window == 0 {
            return Err(ConfigError::TooSmall {
                field: "local_window",
                min: 1,
            });
        }
        if self.vocab_size < BASE_VOCAB_SIZE {
            // Below this the tokenizer's own byte alphabet doesn't fit,
            // so some byte would have no embedding row at all.
            return Err(ConfigError::TooSmall {
                field: "vocab_size",
                min: BASE_VOCAB_SIZE,
            });
        }
        if !self.hidden_dim.is_multiple_of(self.num_heads) {
            return Err(ConfigError::HeadsMustDivideHidden {
                hidden_dim: self.hidden_dim,
                num_heads: self.num_heads,
            });
        }
        let head_dim = self.hidden_dim / self.num_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(ConfigError::HeadDimMustBeEven { head_dim });
        }
        if self.num_kv_heads == 0 {
            return Err(ConfigError::TooSmall {
                field: "num_kv_heads",
                min: 1,
            });
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(ConfigError::KvHeadsMustDivideHeads {
                num_heads: self.num_heads,
                num_kv_heads: self.num_kv_heads,
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 1.0 {
            return Err(ConfigError::RopeTheta);
        }
        self.validate_sharing()
    }

    fn validate_sharing(&self) -> Result<(), ConfigError> {
        match self.layer_sharing {
            LayerSharing::Off => {}
            LayerSharing::UniformGroups { unique_layers } => {
                if unique_layers == 0 {
                    return Err(ConfigError::TooSmall {
                        field: "unique_layers",
                        min: 1,
                    });
                }
                if !self.num_layers.is_multiple_of(unique_layers) {
                    return Err(ConfigError::UniqueLayersMustDivideNumLayers {
                        num_layers: self.num_layers,
                        unique_layers,
                    });
                }
            }
            LayerSharing::RecurrentCore {
                prelude_layers,
                coda_layers,
                core_loop_min,
                core_loop_max,
            } => {
                if core_loop_min == 0 {
                    return Err(ConfigError::TooSmall {
                        field: "core_loop_min",
                        min: 1,
                    });
                }
                if core_loop_min > core_loop_max {
                    return Err(ConfigError::CoreLoopRangeInverted {
                        core_loop_min,
                        core_loop_max,
                    });
                }
                let expected = prelude_layers
                    .saturating_add(core_loop_max)
                    .saturating_add(coda_layers);
                if expected != self.num_layers {
                    return Err(ConfigError::RecurrentCoreDepthMismatch {
                        expected,
                        num_layers: self.num_layers,
                    });
                }
            }
        }
        Ok(())
    }

    /// Whether this shape's training memory is within `limit_bytes`. The
    /// caller says what it can hold.
    ///
    /// # Errors
    /// [`ConfigError::TooLarge`] when it does not fit.
    pub fn check_memory(&self, limit_bytes: u64) -> Result<(), ConfigError> {
        let training_bytes = self.memory_bytes(true);
        if training_bytes > limit_bytes {
            return Err(ConfigError::TooLarge {
                training_bytes,
                limit: limit_bytes,
            });
        }
        Ok(())
    }

    /// Width of one attention head.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_heads
    }

    /// Width of the key and value projections: `num_kv_heads * head_dim`,
    /// which equals `hidden_dim` only when attention isn't grouped.
    #[must_use]
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim()
    }

    /// The window actually used at inference/training time, clamped to
    /// `context_len` (a `local_window` larger than `context_len` is just
    /// full attention).
    #[must_use]
    pub fn effective_window(&self) -> usize {
        self.local_window.min(self.context_len)
    }

    /// The feed-forward width, from the activation's own rule. Zero only
    /// for a `hidden_dim` of zero, which `validate` rejects.
    #[must_use]
    pub fn ffn_dim(&self) -> usize {
        self.activation.ffn_dim(self.hidden_dim).unwrap_or(0)
    }

    /// How many *distinct* sets of layer weights actually exist —
    /// the number the weights hold, not `num_layers`. Equal to
    /// `num_layers` when sharing is off.
    #[must_use]
    pub fn unique_layer_count(&self) -> usize {
        match self.layer_sharing {
            LayerSharing::Off => self.num_layers,
            LayerSharing::UniformGroups { unique_layers } => unique_layers,
            LayerSharing::RecurrentCore {
                prelude_layers,
                coda_layers,
                ..
            } => prelude_layers + 1 + coda_layers,
        }
    }

    /// Build this call's depth-to-weight-group layout.
    ///
    /// `core_loops` only matters for `RecurrentCore` — every other mode
    /// ignores it. `None` means "as many as this model loops at most"
    /// (`core_loop_max`): what a fresh forward pass defaults to before
    /// training starts sampling a loop count per step, and what
    /// generation defaults to before a user picks a different depth
    /// (Geiping et al. 2025's "test-time compute scaling" — the same
    /// checkpoint answers at any depth in `core_loop_min..=core_loop_max`
    /// with no retraining). Out-of-range values are clamped rather than
    /// rejected, so a layout can never be built for a depth this model
    /// wasn't sized for.
    #[must_use]
    pub fn layer_layout(&self, core_loops: Option<usize>) -> LayerLayout {
        let groups = match self.layer_sharing {
            LayerSharing::Off => (0..self.num_layers).collect(),
            LayerSharing::UniformGroups { unique_layers } => {
                let group_size = self.num_layers / unique_layers.max(1);
                (0..self.num_layers)
                    .map(|d| d / group_size.max(1))
                    .collect()
            }
            LayerSharing::RecurrentCore {
                prelude_layers,
                coda_layers,
                core_loop_min,
                core_loop_max,
            } => {
                let min = core_loop_min.max(1);
                let max = core_loop_max.max(min);
                let loops = core_loops.unwrap_or(max).clamp(min, max);
                let mut groups = Vec::with_capacity(prelude_layers + loops + coda_layers);
                groups.extend(0..prelude_layers);
                groups.extend(std::iter::repeat_n(prelude_layers, loops));
                groups.extend((0..coda_layers).map(|i| prelude_layers + 1 + i));
                groups
            }
        };
        LayerLayout { groups }
    }

    /// A vocabulary size for this shape: the smaller of `corpus_limit` (what
    /// the text can support; `usize::MAX` for no limit) and what keeps the
    /// embedding table within a quarter of all parameters, so a small model
    /// gets fewer rows than a large one. Always within
    /// [`MIN_AUTO_VOCAB_SIZE`]`..=`[`MAX_AUTO_VOCAB_SIZE`].
    #[must_use]
    pub fn auto_vocab_size(&self, corpus_limit: usize) -> usize {
        let body = Self {
            vocab_size: 0,
            ..*self
        };
        // Table / (table + rest) <= 1/4 is table <= rest / 3.
        let rows = body.param_count() / 3 / (self.hidden_dim.max(1) as u64);
        let by_share = usize::try_from(rows).unwrap_or(usize::MAX);
        corpus_limit
            .min(by_share)
            .clamp(MIN_AUTO_VOCAB_SIZE, MAX_AUTO_VOCAB_SIZE)
    }

    /// Total trainable scalar parameters, saturating at `u64::MAX`.
    ///
    /// Counts [`ModelConfig::unique_layer_count`] sets of layer weights, not
    /// `num_layers` depth positions: layer sharing stores fewer weight sets
    /// while still running every depth position.
    #[must_use]
    pub fn param_count(&self) -> u64 {
        let (mul, add) = (u64::saturating_mul, u64::saturating_add);
        let v = self.vocab_size as u64;
        let h = self.hidden_dim as u64;
        let f = self.ffn_dim() as u64;
        let kv = self.kv_dim() as u64;

        // Weight-tied with the output head, so counted once.
        let embedding = mul(v, h);
        // One table per layer, shaped like the input embedding.
        let per_layer_ple = if self.use_ple { mul(v, h) } else { 0 };
        // RMS norm gain, Wq and Wo [h,h], Wk and Wv [kv,h].
        let per_layer_attn = add(h, add(mul(2, mul(h, h)), mul(2, mul(kv, h))));
        // RMS norm gain and the feed-forward matrices.
        let per_layer_mlp = add(h, mul(self.activation.ffn_matrices() as u64, mul(h, f)));
        let per_layer = add(per_layer_ple, add(per_layer_attn, per_layer_mlp));
        let final_norm = h;

        add(
            add(embedding, mul(self.unique_layer_count() as u64, per_layer)),
            final_norm,
        )
    }

    /// Bytes of activation memory one training step holds live, `f32`
    /// throughout: the forward cache of every layer (backward needs all of
    /// it; the attention probabilities are `layers x heads x context x
    /// window`) plus the shared buffers. Batch size does not appear: a
    /// trainer runs one sequence at a time and accumulates gradients.
    #[must_use]
    pub fn activation_bytes(&self) -> u64 {
        let t = self.context_len as u64;
        let h = self.hidden_dim as u64;
        let f = self.ffn_dim() as u64;
        let band = self.effective_window() as u64;
        let kv = self.kv_dim() as u64;
        let (mul, add) = (u64::saturating_mul, u64::saturating_add);

        // Per layer: six [T,h] and two [T,kv] buffers, the feed-forward
        // intermediates, the banded attention probabilities and the two
        // per-row inverse RMS vectors.
        let per_layer = [
            mul(6, mul(t, h)),
            mul(2, mul(t, kv)),
            mul(self.activation.ffn_matrices() as u64 - 1, mul(t, f)),
            mul(self.num_heads as u64, mul(t, band)),
            mul(2, t),
        ]
        .into_iter()
        .fold(0, add);
        // The residual stream and final-norm cache, logits and their
        // gradient, and (generously) backward's temporaries for one layer.
        let shared = [
            mul(9, mul(t, h)),
            mul(2, mul(t, self.vocab_size as u64)),
            mul(3, mul(t, f)),
        ]
        .into_iter()
        .fold(0, add);

        mul(add(mul(self.num_layers as u64, per_layer), shared), 4)
    }

    /// Rough memory in bytes, `f32` throughout: the weights, or with
    /// `training` also gradients, Adam's two moment buffers (four times the
    /// weights in all) and [`ModelConfig::activation_bytes`].
    #[must_use]
    pub fn memory_bytes(&self, training: bool) -> u64 {
        let weight_bytes = self.param_count().saturating_mul(4);
        if training {
            weight_bytes
                .saturating_mul(4)
                .saturating_add(self.activation_bytes())
        } else {
            weight_bytes
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_vocab_follows_the_limit_and_the_models_size() {
        let small = ModelConfig {
            hidden_dim: 384,
            num_layers: 6,
            num_heads: 6,
            num_kv_heads: 2,
            ..ModelConfig::default()
        };
        let large = ModelConfig {
            hidden_dim: 768,
            num_layers: 10,
            num_heads: 12,
            num_kv_heads: 4,
            ..ModelConfig::default()
        };
        let (s, l) = (
            small.auto_vocab_size(usize::MAX),
            large.auto_vocab_size(usize::MAX),
        );
        assert!(s < l, "a small model gets fewer rows: {s} vs {l}");
        assert!(l <= MAX_AUTO_VOCAB_SIZE && s >= MIN_AUTO_VOCAB_SIZE);
        // The embedding table stays inside a quarter of the parameters.
        let c = ModelConfig {
            vocab_size: s,
            ..small
        };
        assert!((s * c.hidden_dim) as u64 * 4 <= c.param_count() + 4);
        assert_eq!(large.auto_vocab_size(10), MIN_AUTO_VOCAB_SIZE);
        assert_eq!(large.auto_vocab_size(600), 600);
    }

    #[test]
    fn memory_is_checked_against_the_callers_limit() {
        let cfg = ModelConfig::default();
        let needed = cfg.memory_bytes(true);
        assert_eq!(cfg.check_memory(needed), Ok(()));
        assert_eq!(
            cfg.check_memory(needed - 1),
            Err(ConfigError::TooLarge {
                training_bytes: needed,
                limit: needed - 1
            })
        );
    }

    #[test]
    fn a_shape_past_64_bits_saturates_instead_of_wrapping() {
        let huge = 1 << (usize::BITS - 4);
        let cfg = ModelConfig {
            num_layers: huge,
            hidden_dim: huge,
            num_heads: 16,
            num_kv_heads: 16,
            context_len: huge,
            local_window: huge,
            ..Default::default()
        };
        assert!(cfg.memory_bytes(true) >= cfg.memory_bytes(false));
        assert!(matches!(
            cfg.check_memory(1 << 40),
            Err(ConfigError::TooLarge { .. })
        ));
    }

    #[test]
    fn rope_theta_must_be_a_finite_number_above_one() {
        for rope_theta in [1.0, 0.0, -5.0, f32::NAN, f32::INFINITY] {
            let cfg = ModelConfig {
                rope_theta,
                ..Default::default()
            };
            assert_eq!(cfg.validate(), Err(ConfigError::RopeTheta), "{rope_theta}");
        }
    }

    #[test]
    fn sampled_core_loops_stay_in_range() {
        let layer_sharing = LayerSharing::RecurrentCore {
            prelude_layers: 1,
            coda_layers: 1,
            core_loop_min: 2,
            core_loop_max: 4,
        };
        let cfg = ModelConfig {
            num_layers: 6,
            layer_sharing,
            ..Default::default()
        };
        let mut rng = PseudoRandom::seed_from_u64(7);
        for _ in 0..100 {
            assert!(matches!(cfg.sample_core_loops(&mut rng), Some(2..=4)));
        }
        assert_eq!(ModelConfig::default().sample_core_loops(&mut rng), None);
    }
    #[test]
    fn distillation_settings_are_a_share_and_a_positive_temperature() {
        assert_eq!(validate_distillation(0.0, 1.0), Ok(()));
        assert_eq!(validate_distillation(1.0, 0.5), Ok(()));
        for alpha in [-0.1, 1.1, f32::NAN] {
            assert_eq!(
                validate_distillation(alpha, 1.0),
                Err(ConfigError::TeacherWeight)
            );
        }
        for temperature in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            assert_eq!(
                validate_distillation(0.5, temperature),
                Err(ConfigError::Temperature)
            );
        }
    }

    #[test]
    fn default_config_is_valid() {
        assert!(ModelConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_heads_not_dividing_hidden() {
        let cfg = ModelConfig {
            hidden_dim: 100,
            num_heads: 3,
            num_kv_heads: 3,
            ..Default::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::HeadsMustDivideHidden { .. })
        ));
    }

    #[test]
    fn rejects_kv_heads_that_do_not_divide_heads() {
        let cfg = ModelConfig {
            num_heads: 6,
            num_kv_heads: 4,
            hidden_dim: 96,
            ..Default::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::KvHeadsMustDivideHeads { .. })
        ));
        let ok = ModelConfig {
            num_heads: 6,
            num_kv_heads: 3,
            hidden_dim: 96,
            ..Default::default()
        };
        assert!(ok.validate().is_ok());
    }

    #[test]
    fn grouped_query_attention_shrinks_the_parameter_count() {
        let mha = ModelConfig {
            num_heads: 8,
            num_kv_heads: 8,
            hidden_dim: 256,
            ..Default::default()
        };
        let gqa = ModelConfig {
            num_kv_heads: 2,
            ..mha
        };
        assert!(gqa.param_count() < mha.param_count());
        assert_eq!(gqa.kv_dim(), 2 * gqa.head_dim());
    }

    #[test]
    fn per_layer_embeddings_dominate_at_a_bpe_vocabulary() {
        // The reason use_ple defaults to false now: one PLE table per
        // layer is the size of the whole input embedding.
        let off = ModelConfig {
            hidden_dim: 256,
            num_heads: 8,
            num_kv_heads: 8,
            vocab_size: 8192,
            ..Default::default()
        };
        let on = ModelConfig {
            use_ple: true,
            ..off
        };
        assert!(on.param_count() > 2 * off.param_count());
    }

    #[test]
    fn rejects_odd_head_dim() {
        // hidden_dim / num_heads = 5, odd -> RoPE can't pair dims.
        let cfg = ModelConfig {
            hidden_dim: 10,
            num_heads: 2,
            num_kv_heads: 2,
            ..Default::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::HeadDimMustBeEven { .. })
        ));
    }

    #[test]
    fn ffn_dim_is_multiple_of_32() {
        let cfg = ModelConfig::default();
        assert_eq!(cfg.ffn_dim() % 32, 0);
        assert_eq!(cfg.ffn_dim(), 352); // 128*8/3 = 341.33 -> ceil to 352
        let relu = ModelConfig {
            activation: Activation::SquaredRelu,
            ..cfg
        };
        assert_eq!(relu.ffn_dim(), 512);
    }

    #[test]
    fn param_count_grows_with_layers() {
        let small = ModelConfig {
            num_layers: 2,
            ..Default::default()
        };
        let big = ModelConfig {
            num_layers: 8,
            ..Default::default()
        };
        assert!(big.param_count() > small.param_count());
    }

    #[test]
    fn sharing_layers_shrinks_the_parameter_count_without_changing_depth() {
        let dense = ModelConfig {
            num_layers: 8,
            ..Default::default()
        };
        let shared = ModelConfig {
            layer_sharing: LayerSharing::UniformGroups { unique_layers: 2 },
            ..dense
        };
        assert!(shared.param_count() < dense.param_count());
        // Sharing trades parameters for repetition, not depth: both still
        // run every one of the 8 depth positions' own activations.
        assert_eq!(shared.num_layers, dense.num_layers);
        assert_eq!(shared.unique_layer_count(), 2);
        let layout = shared.layer_layout(None);
        assert_eq!(layout.depth(), 8);
        assert_eq!(layout.group(0), 0);
        assert_eq!(layout.group(3), 0);
        assert_eq!(layout.group(4), 1);
        assert_eq!(layout.group(7), 1);
    }

    #[test]
    fn rejects_unique_layers_that_does_not_divide_num_layers() {
        let cfg = ModelConfig {
            num_layers: 8,
            layer_sharing: LayerSharing::UniformGroups { unique_layers: 3 },
            ..Default::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::UniqueLayersMustDivideNumLayers { .. })
        ));
    }

    #[test]
    fn recurrent_core_layout_repeats_the_shared_group_and_shrinks_with_fewer_loops() {
        let cfg = ModelConfig {
            num_layers: 6, // 1 prelude + 4 max loops + 1 coda
            layer_sharing: LayerSharing::RecurrentCore {
                prelude_layers: 1,
                coda_layers: 1,
                core_loop_min: 2,
                core_loop_max: 4,
            },
            ..Default::default()
        };
        assert!(cfg.validate().is_ok(), "{:?}", cfg.validate());
        assert_eq!(cfg.unique_layer_count(), 3); // prelude + core + coda

        let max = cfg.layer_layout(None);
        assert_eq!(max.depth(), 6);
        assert_eq!(max.group(0), 0); // prelude
        assert_eq!(max.group(1), 1); // core, every loop shares group 1
        assert_eq!(max.group(2), 1);
        assert_eq!(max.group(3), 1);
        assert_eq!(max.group(4), 1);
        assert_eq!(max.group(5), 2); // coda

        let short = cfg.layer_layout(Some(2));
        assert_eq!(short.depth(), 4); // 1 prelude + 2 core loops + 1 coda
        assert_eq!(short.group(0), 0);
        assert_eq!(short.group(1), 1);
        assert_eq!(short.group(2), 1);
        assert_eq!(short.group(3), 2);

        // Out-of-range requests clamp rather than building an
        // unbuildable layout.
        assert_eq!(cfg.layer_layout(Some(0)).depth(), 1 + 2 + 1);
        assert_eq!(cfg.layer_layout(Some(99)).depth(), 1 + 4 + 1);
    }

    #[test]
    fn recurrent_core_rejects_a_depth_that_does_not_match_prelude_plus_max_loops_plus_coda() {
        let cfg = ModelConfig {
            num_layers: 6,
            layer_sharing: LayerSharing::RecurrentCore {
                prelude_layers: 1,
                coda_layers: 1,
                core_loop_min: 2,
                core_loop_max: 3, // 1 + 3 + 1 = 5, not 6
            },
            ..Default::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::RecurrentCoreDepthMismatch { .. })
        ));
    }

    #[test]
    fn recurrent_core_rejects_an_inverted_loop_range() {
        let cfg = ModelConfig {
            num_layers: 5,
            layer_sharing: LayerSharing::RecurrentCore {
                prelude_layers: 1,
                coda_layers: 1,
                core_loop_min: 4,
                core_loop_max: 3,
            },
            ..Default::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::CoreLoopRangeInverted { .. })
        ));
    }

    #[test]
    fn effective_window_clamps_to_context_len() {
        let cfg = ModelConfig {
            context_len: 100,
            local_window: 1000,
            ..Default::default()
        };
        assert_eq!(cfg.effective_window(), 100);
        let cfg2 = ModelConfig {
            context_len: 1000,
            local_window: 128,
            ..Default::default()
        };
        assert_eq!(cfg2.effective_window(), 128);
    }

    #[test]
    fn rejects_zero_local_window() {
        let cfg = ModelConfig {
            local_window: 0,
            ..Default::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::TooSmall {
                field: "local_window",
                ..
            })
        ));
    }

    #[test]
    fn training_memory_includes_optimizer_state_and_activations() {
        let cfg = ModelConfig::default();
        assert_eq!(
            cfg.memory_bytes(true),
            cfg.memory_bytes(false) * 4 + cfg.activation_bytes()
        );
    }

    #[test]
    fn activation_memory_follows_the_window_not_context_squared() {
        // The whole point of sliding-window attention: doubling the
        // context at a fixed window must not quadruple anything.
        let narrow = ModelConfig {
            context_len: 2048,
            local_window: 128,
            ..Default::default()
        };
        let wide = ModelConfig {
            context_len: 4096,
            local_window: 128,
            ..Default::default()
        };
        assert!(
            wide.activation_bytes() < narrow.activation_bytes() * 3,
            "narrow={} wide={}",
            narrow.activation_bytes(),
            wide.activation_bytes()
        );
        // ...whereas full attention at that context genuinely is enormous
        // next to the weights, and the estimate has to say so.
        let full = ModelConfig {
            context_len: 4096,
            local_window: 4096,
            ..Default::default()
        };
        assert!(full.activation_bytes() > 10 * full.memory_bytes(false));
    }

    #[test]
    fn small_config_stays_under_a_few_tens_of_mb() {
        let cfg = ModelConfig {
            num_layers: 4,
            hidden_dim: 128,
            num_heads: 4,
            num_kv_heads: 4,
            context_len: 256,
            local_window: 256,
            ..Default::default()
        };
        // Byte-level vocab keeps embedding/PLE tables tiny (tens of KB
        // each); the attention/MLP matrices dominate the weights, and the
        // per-step activation cache is the same order again at this
        // context length. Both together still fit comfortably in a browser
        // tab - unlike the long-context configs the UI also allows, which
        // is exactly why the estimate counts activations at all.
        assert!(cfg.memory_bytes(true) < 48 * 1024 * 1024);
        assert!(cfg.memory_bytes(true) > cfg.memory_bytes(false) * 4);
    }
}
