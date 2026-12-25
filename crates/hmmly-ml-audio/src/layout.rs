//! Where each matrix lies in the one buffer of all weights, which is the
//! order of the file. A gradient or an optimizer moment is laid out the same.

use std::ops::Range;

use crate::config::{CODEBOOK_SIZE, CODEBOOKS, GeneratorConfig};

/// The matrices of one transformer block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockRanges {
    /// The `q` matrix.
    pub q: Range<usize>,
    /// The `k` matrix.
    pub k: Range<usize>,
    /// The `v` matrix.
    pub v: Range<usize>,
    /// The `o` matrix.
    pub o: Range<usize>,
    /// The `gate` matrix.
    pub gate: Range<usize>,
    /// The `up` matrix.
    pub up: Range<usize>,
    /// The `down` matrix.
    pub down: Range<usize>,
    /// The `norm1` matrix.
    pub norm1: Range<usize>,
    /// The `norm2` matrix.
    pub norm2: Range<usize>,
}

/// The parts of the weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranges {
    /// The tables of the frames' codes.
    pub embeddings: Range<usize>,
    /// One per codebook, `1024 x hidden`.
    pub heads: [Range<usize>; CODEBOOKS],
    /// The blocks in order.
    pub blocks: Vec<BlockRanges>,
    /// The first chunk's memory tokens.
    pub memory_bank: Range<usize>,
    /// The block that turns a state into memory tokens.
    pub memory_block: BlockRanges,
}

impl Ranges {
    /// The layout of a model the loader has accepted, whose bounds keep these
    /// sizes far from overflowing.
    #[must_use]
    pub fn new(config: &GeneratorConfig) -> Self {
        let (hidden, ffn) = (config.hidden_size, config.feed_forward_size);
        let mut end = 0;
        let mut take = |len: usize| {
            let start = end;
            end += len;
            start..end
        };
        let embeddings = take(CODEBOOKS * CODEBOOK_SIZE * hidden);
        let heads = std::array::from_fn(|_| take(CODEBOOK_SIZE * hidden));
        let block = |take: &mut dyn FnMut(usize) -> Range<usize>| BlockRanges {
            q: take(hidden * hidden),
            k: take(hidden * hidden),
            v: take(hidden * hidden),
            o: take(hidden * hidden),
            gate: take(ffn * hidden),
            up: take(ffn * hidden),
            down: take(hidden * ffn),
            norm1: take(hidden),
            norm2: take(hidden),
        };
        let blocks = (0..config.layers).map(|_| block(&mut take)).collect();
        let memory_bank = take(config.memory_tokens * hidden);
        let memory_block = block(&mut take);
        Self {
            embeddings,
            heads,
            blocks,
            memory_bank,
            memory_block,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::config::{
        ARCHITECTURE_ID, CODEC_FORMAT_VERSION, CODEC_ID, FRAME_RATE, Precision, SAMPLE_RATE,
    };

    use super::*;

    #[test]
    fn the_ranges_are_the_parts_of_the_models_layout() {
        let config = GeneratorConfig {
            architecture_id: ARCHITECTURE_ID.to_owned(),
            codec_id: CODEC_ID.to_owned(),
            codec_format_version: CODEC_FORMAT_VERSION,
            sample_rate: SAMPLE_RATE,
            codebook_count: CODEBOOKS,
            codebook_size: CODEBOOK_SIZE,
            code_frame_rate: FRAME_RATE,
            layers: 2,
            hidden_size: 4,
            attention_heads: 1,
            feed_forward_size: 6,
            context_frames: 4,
            chunk_frames: 2,
            memory_tokens: 3,
            precision: Precision::Float32,
        };
        let count = usize::try_from(config.parameter_count().unwrap()).unwrap();
        #[expect(clippy::cast_precision_loss, reason = "small positions")]
        let weights = (0..count).map(|i| i as f32).collect();
        let model = crate::artifact::MusicTransformer::from_weights("t", config, weights).unwrap();
        let (layout, ranges) = (model.layout(), Ranges::new(model.config()));
        let all = model.weights();
        assert_eq!(&all[ranges.embeddings.clone()], layout.embeddings);
        assert_eq!(
            &all[ranges.heads[0].start..ranges.heads[3].end],
            layout.heads
        );
        assert_eq!(&all[ranges.memory_bank.clone()], layout.memory_bank);
        let blocks = ranges.blocks.iter().zip(&layout.blocks);
        for (r, w) in blocks.chain([(&ranges.memory_block, &layout.memory_block)]) {
            let pairs = [
                (&r.q, w.q),
                (&r.k, w.k),
                (&r.v, w.v),
                (&r.o, w.o),
                (&r.gate, w.gate),
                (&r.up, w.up),
                (&r.down, w.down),
                (&r.norm1, w.norm1),
                (&r.norm2, w.norm2),
            ];
            for (range, part) in pairs {
                assert_eq!(&all[range.clone()], part);
            }
        }
        assert_eq!(ranges.memory_block.norm2.end, count);
    }
}
