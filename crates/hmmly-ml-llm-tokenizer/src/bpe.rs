//! Byte pair encoding: learned merges, encoding with optional dropout.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::{
    Encoding, FIRST_LEARNED_ID, TokenizerError, TrainPhase, TrainProgress, base_pieces,
    id_from_index,
};

/// Learned merges in learned order: `merges[n]` produces id `FIRST_LEARNED_ID + n`.
#[derive(Clone, Debug)]
pub(crate) struct Merges {
    merges: Vec<(u32, u32)>,
    /// `(left, right) -> merge index`, i.e. the priority of a merge.
    ranks: HashMap<(u32, u32), u32>,
}

impl Merges {
    /// Check that every merge refers only to ids that exist when it is
    /// learned (anything else makes the pieces table ill-defined).
    pub(crate) fn new(merges: Vec<(u32, u32)>) -> Result<Self, TokenizerError> {
        let mut ranks = HashMap::with_capacity(merges.len());
        for (index, &(left, right)) in merges.iter().enumerate() {
            let rank = id_from_index(index)?;
            let limit = FIRST_LEARNED_ID + rank;
            if left >= limit || right >= limit {
                return Err(TokenizerError::Corrupt(
                    "a merge refers to a token that does not exist yet",
                ));
            }
            if ranks.insert((left, right), rank).is_some() {
                return Err(TokenizerError::Corrupt("the same merge is listed twice"));
            }
        }
        Ok(Self { merges, ranks })
    }

    pub(crate) fn empty() -> Self {
        Self {
            merges: Vec::new(),
            ranks: HashMap::new(),
        }
    }

    pub(crate) fn pairs(&self) -> &[(u32, u32)] {
        &self.merges
    }

    /// The byte string of every id: bytes, empty specials, then each merge.
    pub(crate) fn pieces(&self) -> Vec<Vec<u8>> {
        let mut pieces = base_pieces();
        for &(left, right) in &self.merges {
            let mut piece = pieces[left as usize].clone();
            piece.extend_from_slice(&pieces[right as usize]);
            pieces.push(piece);
        }
        pieces
    }

    /// BPE over one chunk: repeatedly merge the adjacent pair with the lowest
    /// rank (the merge learned earliest, so the most frequent), leftmost first,
    /// until no adjacent pair is a known merge. With dropout, each candidate
    /// pair is skipped for that step with the given probability.
    pub(crate) fn encode_chunk(&self, chunk: &str, mode: &mut Encoding<'_>) -> Vec<u32> {
        let mut symbols: Vec<u32> = chunk.bytes().map(u32::from).collect();
        while symbols.len() >= 2 {
            let mut best: Option<(u32, usize)> = None;
            for (at, pair) in symbols.windows(2).enumerate() {
                let Some(&rank) = self.ranks.get(&(pair[0], pair[1])) else {
                    continue;
                };
                if mode.skips() {
                    continue;
                }
                if best.is_none_or(|(lowest, _)| rank < lowest) {
                    best = Some((rank, at));
                }
            }
            let Some((rank, at)) = best else { break };
            symbols[at] = FIRST_LEARNED_ID + rank;
            symbols.remove(at + 1);
        }
        symbols
    }
}

/// Replace every non-overlapping occurrence of `pair`, left to right.
fn apply_merge(old: &[u32], pair: (u32, u32), new_id: u32) -> Vec<u32> {
    let mut merged = Vec::with_capacity(old.len());
    let mut i = 0;
    while i < old.len() {
        if i + 1 < old.len() && (old[i], old[i + 1]) == pair {
            merged.push(new_id);
            i += 2;
        } else {
            merged.push(old[i]);
            i += 1;
        }
    }
    merged
}

fn weight(count: u64) -> i64 {
    i64::try_from(count).unwrap_or(i64::MAX)
}

/// Learn up to `target_learned` merges from counted chunks.
///
/// Pair counts are kept incrementally and an index from pair to the words
/// containing it means each merge only touches the words it affects. Ties are
/// broken by the pair itself, so the result does not depend on hash order.
pub(crate) fn train(
    chunks: &BTreeMap<&str, u64>,
    target_learned: usize,
    report: &mut dyn FnMut(TrainProgress),
) -> Result<Merges, TokenizerError> {
    let mut words: Vec<Vec<u32>> = Vec::new();
    let mut counts: Vec<i64> = Vec::new();
    for (&chunk, &count) in chunks {
        if chunk.len() >= 2 {
            words.push(chunk.bytes().map(u32::from).collect());
            counts.push(weight(count));
        }
    }

    let mut pair_counts: HashMap<(u32, u32), i64> = HashMap::new();
    let mut containing: HashMap<(u32, u32), HashSet<usize>> = HashMap::new();
    for (w, symbols) in words.iter().enumerate() {
        for pair in symbols.windows(2) {
            let key = (pair[0], pair[1]);
            let entry = pair_counts.entry(key).or_insert(0);
            *entry = entry.saturating_add(counts[w]);
            containing.entry(key).or_default().insert(w);
        }
    }

    let mut merges: Vec<(u32, u32)> = Vec::new();
    while merges.len() < target_learned {
        let best = pair_counts
            .iter()
            .filter(|&(_, &count)| count > 1)
            .max_by_key(|&(&pair, &count)| (count, std::cmp::Reverse(pair)))
            .map(|(&pair, _)| pair);
        let Some(pair) = best else { break };
        let new_id = FIRST_LEARNED_ID + id_from_index(merges.len())?;
        merges.push(pair);
        report(TrainProgress {
            phase: TrainPhase::Learning,
            done: merges.len(),
            total: target_learned,
        });

        let affected: Vec<usize> = containing
            .get(&pair)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();
        for w in affected {
            let count = counts[w];
            let new_symbols = apply_merge(&words[w], pair, new_id);
            if new_symbols.len() == words[w].len() {
                continue;
            }
            for p in words[w].windows(2) {
                let key = (p[0], p[1]);
                if let Some(c) = pair_counts.get_mut(&key) {
                    *c = c.saturating_sub(count);
                }
                if let Some(set) = containing.get_mut(&key) {
                    set.remove(&w);
                }
            }
            for p in new_symbols.windows(2) {
                let key = (p[0], p[1]);
                let entry = pair_counts.entry(key).or_insert(0);
                *entry = entry.saturating_add(count);
                containing.entry(key).or_default().insert(w);
            }
            words[w] = new_symbols;
        }
        pair_counts.remove(&pair);
        containing.remove(&pair);
        pair_counts.retain(|_, c| *c > 0);
    }
    Merges::new(merges)
}

#[cfg(test)]
mod tests {
    use hmmly_ml_llm_ops::Rng;

    use super::*;
    use crate::pretokenize;

    fn text() -> String {
        "the shadows on the cave wall are the only world the prisoners know. the fire behind them throws the shadows. "
            .repeat(crate::test_support::reps(30))
    }

    fn trained(target_learned: usize) -> Merges {
        let text = text();
        let mut chunks = BTreeMap::new();
        for chunk in pretokenize(&text) {
            *chunks.entry(chunk).or_insert(0u64) += 1;
        }
        train(&chunks, target_learned, &mut |_| {}).unwrap()
    }

    /// The straightforward algorithm: merge every occurrence of the best pair in one sweep.
    fn sweep_reference(merges: &Merges, chunk: &str) -> Vec<u32> {
        let mut symbols: Vec<u32> = chunk.bytes().map(u32::from).collect();
        loop {
            let best = symbols
                .windows(2)
                .filter_map(|p| merges.ranks.get(&(p[0], p[1])))
                .min()
                .copied();
            let Some(rank) = best else { return symbols };
            symbols = apply_merge(
                &symbols,
                merges.merges[rank as usize],
                FIRST_LEARNED_ID + rank,
            );
        }
    }

    #[test]
    fn one_merge_per_step_equals_the_sweep() {
        let merges = trained(120);
        assert!(merges.pairs().len() > 40);
        for chunk in pretokenize(&text()).into_iter().chain([
            "aaaaaaa",
            "shadowshadow",
            "\u{1f980}\u{1f980}",
        ]) {
            assert_eq!(
                merges.encode_chunk(chunk, &mut Encoding::Plain),
                sweep_reference(&merges, chunk),
                "{chunk:?}"
            );
        }
    }

    #[test]
    fn dropout_zero_matches_plain() {
        let merges = trained(120);
        let mut rng = Rng::seed_from_u64(1);
        let mut untouched = Rng::seed_from_u64(1);
        for chunk in pretokenize(&text()).into_iter().take(40) {
            let mut mode = Encoding::Dropout {
                probability: 0.0,
                rng: &mut rng,
            };
            assert_eq!(
                merges.encode_chunk(chunk, &mut mode),
                merges.encode_chunk(chunk, &mut Encoding::Plain)
            );
        }
        // p = 0 never skips, but one draw is still made per candidate pair.
        assert_ne!(rng.next_u64(), untouched.next_u64());
    }

    #[test]
    fn dropout_one_leaves_bytes() {
        let merges = trained(120);
        let mut rng = Rng::seed_from_u64(2);
        let mut mode = Encoding::Dropout {
            probability: 1.0,
            rng: &mut rng,
        };
        let ids = merges.encode_chunk(" the", &mut mode);
        assert_eq!(ids, vec![32, 116, 104, 101]);
    }

    #[test]
    fn rejects_forward_and_duplicate_merges() {
        assert!(Merges::new(vec![(FIRST_LEARNED_ID, 97)]).is_err());
        assert!(Merges::new(vec![(97, 98), (97, 98)]).is_err());
        assert!(Merges::new(vec![(97, 98), (FIRST_LEARNED_ID, 99)]).is_ok());
    }
}
