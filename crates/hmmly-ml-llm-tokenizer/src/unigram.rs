//! Unigram language model: a piece list with integer costs, encoded by Viterbi.
//!
//! Every byte is a piece, so any input encodes. Learned pieces are 2 to
//! [`MAX_PIECE_LEN`] bytes. Encoding picks the segmentation of a chunk with the
//! lowest summed cost (cost = `-ln(probability)` in 1/65536 units, so encoding
//! is exact integer arithmetic); ties go to the longer first piece. Training seeds a
//! large candidate list from frequent substrings, then alternates two EM steps
//! (forward-backward expected counts) with pruning the least-used 20% until the
//! target size is reached. Pruning by expected count is a simplification of
//! re-encoding the corpus per piece: it is cheaper and deterministic.

use std::collections::{BTreeMap, HashMap};

use crate::{
    FIRST_LEARNED_ID, TokenizerError, TrainPhase, TrainProgress, base_pieces, id_from_index,
};

/// Longest learned piece, in bytes.
pub(crate) const MAX_PIECE_LEN: usize = 16;

/// Smallest probability a byte piece may have, so every chunk stays encodable
/// and the forward pass cannot underflow (`1e-6 ^ 32` is far above `f64::MIN_POSITIVE`).
const BYTE_FLOOR: f64 = 1e-6;
/// Probability floor used before taking a logarithm.
const SCORE_FLOOR: f64 = 1e-12;
/// Cost units per nat.
const COST_SCALE: f64 = 65536.0;
/// EM steps between two pruning steps.
const EM_STEPS: usize = 2;
/// Candidates kept per learned piece wanted.
const SEED_FACTOR: usize = 4;

/// Costed pieces and a lookup from bytes to id.
#[derive(Clone, Debug)]
pub(crate) struct Pieces {
    /// Cost (`-ln(probability)` in 1/65536 units) of every id; specials hold `0` and are never used.
    costs: Vec<u32>,
    ids: HashMap<Vec<u8>, u32>,
    max_len: usize,
}

impl Pieces {
    /// `pieces` and `costs` cover every id, specials included.
    pub(crate) fn new(pieces: &[Vec<u8>], costs: Vec<u32>) -> Result<Self, TokenizerError> {
        if pieces.len() != costs.len() {
            return Err(TokenizerError::Corrupt("there must be one cost per piece"));
        }
        let mut ids = HashMap::with_capacity(pieces.len());
        let mut max_len = 1;
        for (index, piece) in pieces.iter().enumerate() {
            let id = id_from_index(index)?;
            if (256..FIRST_LEARNED_ID).contains(&id) {
                continue;
            }
            if piece.is_empty() || piece.len() > MAX_PIECE_LEN {
                return Err(TokenizerError::Corrupt(
                    "a piece is empty or longer than the limit",
                ));
            }
            max_len = max_len.max(piece.len());
            if ids.insert(piece.clone(), id).is_some() {
                return Err(TokenizerError::Corrupt("the same piece is listed twice"));
            }
        }
        Ok(Self {
            costs,
            ids,
            max_len,
        })
    }

    pub(crate) fn costs(&self) -> &[u32] {
        &self.costs
    }

    /// Cheapest segmentation of one chunk by summed cost.
    pub(crate) fn encode_chunk(&self, chunk: &str) -> Vec<u32> {
        let bytes = chunk.as_bytes();
        let n = bytes.len();
        let mut best = vec![u64::MAX; n + 1];
        let mut from = vec![0usize; n + 1];
        let mut id_at = vec![0u32; n + 1];
        best[0] = 0;
        for end in 1..=n {
            // Ascending start: on equal costs the first (longest) piece stays.
            for start in end.saturating_sub(self.max_len)..end {
                let Some(&id) = self.ids.get(&bytes[start..end]) else {
                    continue;
                };
                let total = best[start].saturating_add(u64::from(self.costs[id as usize]));
                if total < best[end] {
                    best[end] = total;
                    from[end] = start;
                    id_at[end] = id;
                }
            }
        }
        let mut out = Vec::new();
        let mut end = n;
        while end > 0 {
            out.push(id_at[end]);
            end = from[end];
        }
        out.reverse();
        out
    }
}

/// Training state: every candidate piece with its probability.
struct Model {
    pieces: Vec<Vec<u8>>,
    prob: Vec<f64>,
    index: HashMap<Vec<u8>, usize>,
}

impl Model {
    fn new(pieces: Vec<Vec<u8>>, prob: Vec<f64>) -> Self {
        let index = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), i))
            .collect();
        Self {
            pieces,
            prob,
            index,
        }
    }

    fn learned(&self) -> usize {
        self.pieces.len() - 256
    }
}

fn weight(count: u64) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

/// Candidate pieces: the most frequent substrings of 2 to `MAX_PIECE_LEN` bytes
/// seen at least twice, ranked by frequency times length.
fn seed_pieces(words: &[(&[u8], u64)], limit: usize) -> Vec<(Vec<u8>, u64)> {
    let mut freq: BTreeMap<&[u8], u64> = BTreeMap::new();
    for &(word, count) in words {
        for start in 0..word.len() {
            for end in (start + 2)..=(start + MAX_PIECE_LEN).min(word.len()) {
                let entry = freq.entry(&word[start..end]).or_insert(0);
                *entry = entry.saturating_add(count);
            }
        }
    }
    let rank = |piece: &(&[u8], u64)| {
        piece
            .1
            .saturating_mul(u64::try_from(piece.0.len()).unwrap_or(u64::MAX))
    };
    let mut ranked: Vec<(&[u8], u64)> = freq.into_iter().filter(|&(_, count)| count > 1).collect();
    ranked.sort_by(|a, b| rank(b).cmp(&rank(a)).then_with(|| a.0.cmp(b.0)));
    ranked.truncate(limit);
    ranked
        .into_iter()
        .map(|(piece, count)| (piece.to_vec(), count))
        .collect()
}

/// Initial model: bytes first (ids 0..256), then the seeds, probabilities from counts.
fn initial_model(words: &[(&[u8], u64)], seeds: Vec<(Vec<u8>, u64)>) -> Model {
    let mut byte_counts = [0.0f64; 256];
    for &(word, count) in words {
        for &b in word {
            byte_counts[usize::from(b)] += weight(count);
        }
    }
    let mut pieces: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut counts: Vec<f64> = byte_counts.to_vec();
    for (piece, count) in seeds {
        pieces.push(piece);
        counts.push(weight(count));
    }
    let mut model = Model::new(pieces, counts);
    normalise(&mut model.prob);
    model
}

fn normalise(prob: &mut [f64]) {
    let total: f64 = prob.iter().sum();
    for (i, p) in prob.iter_mut().enumerate() {
        *p = if total > 0.0 { *p / total } else { 0.0 };
        if i < 256 {
            *p = p.max(BYTE_FLOOR);
        }
    }
}

/// Expected use of every piece over the corpus (forward-backward per word).
fn expected_counts(model: &Model, words: &[(&[u8], u64)]) -> Vec<f64> {
    let mut expected = vec![0.0f64; model.pieces.len()];
    for &(word, count) in words {
        let n = word.len();
        let mut matches: Vec<(usize, usize, usize)> = Vec::new();
        for start in 0..n {
            for end in (start + 1)..=(start + MAX_PIECE_LEN).min(n) {
                if let Some(&k) = model.index.get(&word[start..end]) {
                    matches.push((start, end, k));
                }
            }
        }
        let mut alpha = vec![0.0f64; n + 1];
        let mut beta = vec![0.0f64; n + 1];
        alpha[0] = 1.0;
        beta[n] = 1.0;
        for &(start, end, k) in &matches {
            alpha[end] += alpha[start] * model.prob[k];
        }
        for &(start, end, k) in matches.iter().rev() {
            beta[start] += model.prob[k] * beta[end];
        }
        let total = alpha[n];
        if total <= 0.0 {
            continue;
        }
        let scale = weight(count) / total;
        for &(start, end, k) in &matches {
            expected[k] += alpha[start] * model.prob[k] * beta[end] * scale;
        }
    }
    expected
}

fn em_steps(model: &mut Model, words: &[(&[u8], u64)]) {
    for _ in 0..EM_STEPS {
        model.prob = expected_counts(model, words);
        normalise(&mut model.prob);
    }
}

/// Keep the bytes and the `keep` learned pieces with the highest probability.
fn prune(model: &Model, keep: usize) -> Model {
    let mut learned: Vec<usize> = (256..model.pieces.len()).collect();
    learned.sort_by(|&a, &b| {
        model.prob[b]
            .total_cmp(&model.prob[a])
            .then_with(|| model.pieces[a].cmp(&model.pieces[b]))
    });
    learned.truncate(keep);
    let mut order: Vec<usize> = (0..256).collect();
    order.extend(learned);
    let pieces = order.iter().map(|&i| model.pieces[i].clone()).collect();
    let prob = order.iter().map(|&i| model.prob[i]).collect();
    Model::new(pieces, prob)
}

/// Number of pruning rounds from `seeded` learned pieces down to `target`.
fn rounds(seeded: usize, target: usize) -> usize {
    let (mut size, mut rounds) = (seeded, 0);
    while size > target {
        size = (size * 4 / 5).max(target);
        rounds += 1;
    }
    rounds
}

/// Learn up to `target_learned` pieces. Returns every piece (specials
/// included, in id order) with its cost.
pub(crate) fn train(
    chunks: &BTreeMap<&str, u64>,
    target_learned: usize,
    report: &mut dyn FnMut(TrainProgress),
) -> (Vec<Vec<u8>>, Vec<u32>) {
    let words: Vec<(&[u8], u64)> = chunks
        .iter()
        .map(|(&chunk, &count)| (chunk.as_bytes(), count))
        .collect();
    let seeds = seed_pieces(&words, target_learned.saturating_mul(SEED_FACTOR));
    let mut model = initial_model(&words, seeds);
    let total = rounds(model.learned(), target_learned) + 1;
    let mut done = 0;
    loop {
        em_steps(&mut model, &words);
        done += 1;
        report(TrainProgress {
            phase: TrainPhase::Learning,
            done,
            total,
        });
        if model.learned() <= target_learned {
            break;
        }
        let keep = (model.learned() * 4 / 5).max(target_learned);
        model = prune(&model, keep);
    }
    finish(&model)
}

/// `-ln(p)` in 1/65536 units, rounded; the one place a float becomes an integer.
fn cost_of(prob: f64) -> u32 {
    let mut rest = (-(prob.max(SCORE_FLOOR).ln()) * COST_SCALE)
        .round()
        .max(0.0);
    let mut cost = 0u32;
    // Exact: subtracting powers of two from a float below 2^30 loses nothing.
    for bit in (0..30).rev() {
        let step = f64::from(1u32 << bit);
        if rest >= step {
            rest -= step;
            cost |= 1 << bit;
        }
    }
    cost
}

/// Order learned pieces by probability (ids are stable once saved) and take costs.
fn finish(model: &Model) -> (Vec<Vec<u8>>, Vec<u32>) {
    let mut learned: Vec<usize> = (256..model.pieces.len()).collect();
    learned.sort_by(|&a, &b| {
        model.prob[b]
            .total_cmp(&model.prob[a])
            .then_with(|| model.pieces[a].cmp(&model.pieces[b]))
    });
    let mut pieces = base_pieces();
    let mut costs: Vec<u32> = model.prob[..256].iter().map(|&p| cost_of(p)).collect();
    costs.resize(usize::try_from(FIRST_LEARNED_ID).unwrap_or(0), 0);
    for k in learned {
        pieces.push(model.pieces[k].clone());
        costs.push(cost_of(model.prob[k]));
    }
    (pieces, costs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pretokenize;

    fn counted(text: &str) -> BTreeMap<&str, u64> {
        let mut chunks = BTreeMap::new();
        for chunk in pretokenize(text) {
            *chunks.entry(chunk).or_insert(0u64) += 1;
        }
        chunks
    }

    const TEXT: &str = "the shadows on the cave wall are the only world the prisoners know. the fire behind them throws the shadows. ";

    fn trained(target_learned: usize) -> Pieces {
        let text = TEXT.repeat(crate::test_support::reps(30));
        let (pieces, costs) = train(&counted(&text), target_learned, &mut |_| {});
        Pieces::new(&pieces, costs).unwrap()
    }

    #[test]
    fn learns_pieces_and_encodes_shorter_than_bytes() {
        let model = trained(80);
        assert!(
            model.ids.len() > 256 + 20,
            "learned only {}",
            model.ids.len() - 256
        );
        let sample = " shadows";
        let ids = model.encode_chunk(sample);
        assert!(ids.len() < sample.len() / 2, "{ids:?}");
    }

    #[test]
    fn never_exceeds_the_target_and_is_deterministic() {
        let text = TEXT.repeat(crate::test_support::reps(30));
        let a = train(&counted(&text), 40, &mut |_| {});
        let b = train(&counted(&text), 40, &mut |_| {});
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert!(a.0.len() <= 264 + 40);
    }

    #[test]
    fn every_chunk_round_trips_even_unseen_bytes() {
        let model = trained(80);
        let pieces = {
            let (p, _) = train(
                &counted(&TEXT.repeat(crate::test_support::reps(30))),
                80,
                &mut |_| {},
            );
            p
        };
        for chunk in ["the", " cave", "\u{e9}\u{1f980}", "12", "\n\n     "] {
            let joined: Vec<u8> = model
                .encode_chunk(chunk)
                .iter()
                .flat_map(|&id| pieces[id as usize].clone())
                .collect();
            assert_eq!(joined, chunk.as_bytes());
        }
    }

    #[test]
    fn progress_counts_rounds_and_ends_at_total() {
        let text = TEXT.repeat(crate::test_support::reps(30));
        let mut seen = Vec::new();
        train(&counted(&text), 40, &mut |p| seen.push((p.done, p.total)));
        let total = seen.last().unwrap().1;
        assert!(
            seen.iter()
                .enumerate()
                .all(|(i, &(done, t))| done == i + 1 && t == total)
        );
        assert_eq!(seen.last().unwrap().0, total);
    }

    #[test]
    fn cost_is_minus_log_probability_in_fixed_point() {
        assert_eq!(cost_of(1.0), 0);
        assert_eq!(cost_of(0.5), 45426); // ln 2 * 65536 = 45426.09
        assert_eq!(cost_of(0.0), cost_of(SCORE_FLOOR));
        assert!(cost_of(0.25) > cost_of(0.5));
    }

    #[test]
    fn rejects_bad_tables() {
        let mut pieces = base_pieces();
        assert!(Pieces::new(&pieces, vec![0; pieces.len()]).is_ok());
        assert!(Pieces::new(&pieces, vec![0; 3]).is_err());
        pieces.push(b"ab".to_vec());
        pieces.push(b"ab".to_vec());
        assert!(Pieces::new(&pieces, vec![0; pieces.len()]).is_err());
        let mut long = base_pieces();
        long.push(vec![b'a'; MAX_PIECE_LEN + 1]);
        assert!(Pieces::new(&long, vec![0; long.len()]).is_err());
    }
}
