//! Byte-level tokenizers for language models.
//!
//! One [`Tokenizer`] type, one way to build it ([`Tokenizer::train`] with a
//! [`TokenizerKind`]), one way to encode ([`Tokenizer::encode`] with an
//! [`Encoding`]) and one way to decode ([`Tokenizer::decode`]). The kinds are:
//!
//! - [`TokenizerKind::Bpe`]: byte pair encoding. Encoding may use BPE-Dropout
//!   ([`Encoding::Dropout`]): during model training, each candidate merge is
//!   skipped with a probability, so the same text is split differently each
//!   time. Dropout is for training data only; it is off unless asked for.
//! - [`TokenizerKind::Unigram`]: a unigram language model over pieces,
//!   encoded by the cheapest segmentation. Dropout is an error here.
//!
//! The base alphabet is the 256 byte values plus a few special tokens, so
//! any input encodes and no unknown token exists. A tokenizer without learned
//! tokens is plain byte level.
//!
//! ```text
//!   0..=255   raw byte values
//!   256..=263 special tokens (261..=263 reserved)
//!   264..     learned tokens, in the order they were learned
//! ```
//!
//! Input is split into chunks first ([`pretokenize`]) and no token spans two
//! chunks. A run of letters is cut every [`MAX_WORD_BYTES`] bytes, which bounds
//! the (quadratic) encoding work per chunk, so a long string of letters cannot
//! stall a thread.
//!
//! Failure policy: bad input is an error, never a silently different result.
//! A vocabulary above [`MAX_VOCAB_SIZE`], a dropout probability outside
//! `0..=1`, an id the vocabulary does not have and any malformed file are all
//! reported as [`TokenizerError`]. Decoding bytes that are not valid UTF-8
//! (a sampled window can end inside a character) is lossy by design.
//!
//! Training is deterministic: the same texts and options give the same bytes.
//! Unigram costs are fixed-point integers, so encoding is exact arithmetic;
//! only training uses `f64` (`ln` can differ in its last bit between platforms,
//! which changes a saved cost only when it lands on a rounding boundary).

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use hmmly_ml_llm_ops::Rng;

mod bpe;
mod pretokenize;
mod serial;
mod unigram;

pub use pretokenize::{MAX_WORD_BYTES, pretokenize};

/// Padding (reserved so a batch-padding implementation need not renumber).
pub const PAD: u32 = 256;
/// Start of a document.
pub const BOS: u32 = 257;
/// End of a document.
pub const EOS: u32 = 258;
/// Start of an instruction.
pub const TASK: u32 = 259;
/// Start of the text that answers the preceding instruction.
pub const STORY: u32 = 260;

/// First id available to a learned token. Three ids after [`STORY`] are
/// reserved: adding a special later must not shift every learned id.
pub const FIRST_LEARNED_ID: u32 = 264;
/// Vocabulary size with nothing learned: plain byte level.
pub const BASE_VOCAB_SIZE: usize = FIRST_LEARNED_ID as usize;
/// Largest vocabulary this crate trains or loads.
pub const MAX_VOCAB_SIZE: usize = 1 << 20;

/// Which tokenizer model is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    /// Byte pair encoding.
    Bpe,
    /// Unigram language model.
    Unigram,
}

impl TokenizerKind {
    /// The name used in configuration files: `bpe` or `unigram`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bpe => "bpe",
            Self::Unigram => "unigram",
        }
    }

    /// Parse a configuration name; anything else is an error.
    pub fn from_name(name: &str) -> Result<Self, TokenizerError> {
        match name {
            "bpe" => Ok(Self::Bpe),
            "unigram" => Ok(Self::Unigram),
            _ => Err(TokenizerError::UnknownKind),
        }
    }
}

/// What can go wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerError {
    /// The wanted vocabulary is above [`MAX_VOCAB_SIZE`].
    VocabTooLarge,
    /// The dropout probability is not a number in `0..=1`.
    BadProbability,
    /// Dropout was asked for with a kind that does not support it.
    DropoutNotSupported(TokenizerKind),
    /// An id the vocabulary does not have.
    UnknownId(u32),
    /// A kind name or kind byte that does not exist.
    UnknownKind,
    /// The file is not a tokenizer file of this format version.
    BadFormat,
    /// The file is malformed; the text says how.
    Corrupt(&'static str),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VocabTooLarge => write!(f, "vocabulary size is above {MAX_VOCAB_SIZE}"),
            Self::BadProbability => write!(f, "dropout probability must be a number from 0 to 1"),
            Self::DropoutNotSupported(kind) => {
                write!(f, "the {} tokenizer does not support dropout", kind.name())
            }
            Self::UnknownId(id) => write!(f, "token id {id} is not in the vocabulary"),
            Self::UnknownKind => write!(f, "unknown tokenizer kind"),
            Self::BadFormat => write!(f, "not a tokenizer file of this format version"),
            Self::Corrupt(why) => write!(f, "corrupt tokenizer file: {why}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

/// Which part of training is running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainPhase {
    /// Counting chunks, one text at a time.
    Counting,
    /// Learning: one step per merge (BPE) or per EM round (unigram).
    Learning,
}

/// How far training has got: `done` of `total` texts while counting, or steps
/// of the learning phase. For unigram the number of rounds is known up front.
/// For BPE `total` is the number of merges wanted; training may stop earlier
/// when no pair occurs more than once.
#[derive(Clone, Copy, Debug)]
pub struct TrainProgress {
    /// The phase.
    pub phase: TrainPhase,
    /// Steps done.
    pub done: usize,
    /// Steps expected.
    pub total: usize,
}

/// What to train.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainOptions {
    /// The tokenizer model.
    pub kind: TokenizerKind,
    /// Wanted vocabulary size including the [`BASE_VOCAB_SIZE`] base ids. The
    /// result may be smaller when the texts do not offer enough.
    pub vocab_size: usize,
}

/// How [`Tokenizer::encode`] splits text.
#[derive(Debug)]
pub enum Encoding<'a> {
    /// The same text always gives the same ids.
    Plain,
    /// BPE-Dropout: each candidate merge is skipped with `probability`, drawn
    /// from `rng`. For model training data only; BPE only.
    Dropout {
        /// Chance to skip a candidate merge, in `0..=1`. `1` gives bytes.
        probability: f32,
        /// Source of the draws; the ids are a function of text, probability and its state.
        rng: &'a mut Rng,
    },
}

impl Encoding<'_> {
    /// Whether to skip the candidate merge in front of us. `Plain` never does.
    fn skips(&mut self) -> bool {
        match self {
            Self::Plain => false,
            Self::Dropout { probability, rng } => rng.next_f32() < *probability,
        }
    }
}

/// Sizes for tests. Miri is slow, so it gets a few repeats and a smaller vocabulary.
#[cfg(test)]
pub(crate) mod test_support {
    /// How many times to repeat a sample text.
    pub(crate) fn reps(normal: usize) -> usize {
        if cfg!(miri) { 3 } else { normal }
    }

    /// The vocabulary size to train.
    pub(crate) fn vocab(normal: usize) -> usize {
        if cfg!(miri) { 300 } else { normal }
    }
}

/// Convert an index into an id offset, failing past [`MAX_VOCAB_SIZE`].
pub(crate) fn id_from_index(index: usize) -> Result<u32, TokenizerError> {
    if index > MAX_VOCAB_SIZE {
        return Err(TokenizerError::VocabTooLarge);
    }
    u32::try_from(index).map_err(|_| TokenizerError::VocabTooLarge)
}

/// Bytes 0..=255, then the specials, which render as nothing.
pub(crate) fn base_pieces() -> Vec<Vec<u8>> {
    let mut pieces: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    pieces.resize(BASE_VOCAB_SIZE, Vec::new());
    pieces
}

#[derive(Clone, Debug)]
enum Model {
    Bpe(bpe::Merges),
    Unigram(unigram::Pieces),
}

/// A trained (or byte-level) tokenizer. Immutable, so it can be shared across threads.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    /// The bytes each id stands for. Specials have none, so decode drops them.
    pieces: Vec<Vec<u8>>,
    model: Model,
}

impl Tokenizer {
    /// Plain byte level: a BPE tokenizer with no merges.
    #[must_use]
    pub fn byte_level() -> Self {
        Self {
            pieces: base_pieces(),
            model: Model::Bpe(bpe::Merges::empty()),
        }
    }

    /// Learn a tokenizer from `texts`. `report` is called once per text while
    /// counting, then once per learning step.
    pub fn train(
        texts: &[&str],
        options: TrainOptions,
        report: &mut dyn FnMut(TrainProgress),
    ) -> Result<Self, TokenizerError> {
        if options.vocab_size > MAX_VOCAB_SIZE {
            return Err(TokenizerError::VocabTooLarge);
        }
        let mut chunks: BTreeMap<&str, u64> = BTreeMap::new();
        for (done, text) in texts.iter().enumerate() {
            for chunk in pretokenize(text) {
                let entry = chunks.entry(chunk).or_insert(0);
                *entry = entry.saturating_add(1);
            }
            report(TrainProgress {
                phase: TrainPhase::Counting,
                done: done + 1,
                total: texts.len(),
            });
        }
        let target_learned = options.vocab_size.saturating_sub(BASE_VOCAB_SIZE);
        match options.kind {
            TokenizerKind::Bpe => {
                let merges = bpe::train(&chunks, target_learned, report)?;
                Ok(Self {
                    pieces: merges.pieces(),
                    model: Model::Bpe(merges),
                })
            }
            TokenizerKind::Unigram => {
                let (pieces, costs) = unigram::train(&chunks, target_learned, report);
                let table = unigram::Pieces::new(&pieces, costs)?;
                Ok(Self {
                    pieces,
                    model: Model::Unigram(table),
                })
            }
        }
    }

    /// The tokenizer model in use.
    #[must_use]
    pub fn kind(&self) -> TokenizerKind {
        match self.model {
            Model::Bpe(_) => TokenizerKind::Bpe,
            Model::Unigram(_) => TokenizerKind::Unigram,
        }
    }

    /// Number of ids, specials included.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Number of learned ids (`vocab_size() - BASE_VOCAB_SIZE`).
    #[must_use]
    pub fn num_learned(&self) -> usize {
        self.pieces.len() - BASE_VOCAB_SIZE
    }

    /// The bytes one id stands for: empty for specials, `None` past the end.
    #[must_use]
    pub fn piece(&self, id: u32) -> Option<&[u8]> {
        self.pieces
            .get(usize::try_from(id).ok()?)
            .map(Vec::as_slice)
    }

    /// Encode text to ids. `Encoding::Dropout` is only valid for BPE and needs a
    /// probability in `0..=1`; both are checked before any work is done.
    pub fn encode(&self, text: &str, mode: &mut Encoding<'_>) -> Result<Vec<u32>, TokenizerError> {
        if let Encoding::Dropout { probability, .. } = mode {
            if self.kind() != TokenizerKind::Bpe {
                return Err(TokenizerError::DropoutNotSupported(self.kind()));
            }
            if !(0.0..=1.0).contains(probability) {
                return Err(TokenizerError::BadProbability);
            }
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        // Chunks repeat constantly in natural text and encoding one is the
        // expensive part, so plain encoding keeps one cache per call. Dropout
        // must not cache: every occurrence draws anew.
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        for chunk in pretokenize(text) {
            if let Some(cached) = cache.get(chunk) {
                out.extend_from_slice(cached);
                continue;
            }
            let encoded = match &self.model {
                Model::Bpe(merges) => merges.encode_chunk(chunk, mode),
                Model::Unigram(pieces) => pieces.encode_chunk(chunk),
            };
            out.extend_from_slice(&encoded);
            if matches!(mode, Encoding::Plain) {
                cache.insert(chunk, encoded);
            }
        }
        Ok(out)
    }

    /// Decode ids to text. Specials contribute nothing; an id the vocabulary
    /// does not have is an error. Invalid UTF-8 is replaced per the standard
    /// lossy rules.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            bytes.extend_from_slice(self.piece(id).ok_or(TokenizerError::UnknownId(id))?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Wrap a token sequence with BOS and EOS, so a model trained on concatenated
/// documents can learn where one ends and the next begins.
#[must_use]
pub fn wrap_with_boundaries(tokens: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(tokens.len() + 2);
    out.push(BOS);
    out.extend_from_slice(tokens);
    out.push(EOS);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text() -> String {
        "the shadows on the cave wall are the only world the prisoners know. \
         the fire behind them throws the shadows. "
            .repeat(test_support::reps(40))
    }

    fn options(kind: TokenizerKind, vocab_size: usize) -> TrainOptions {
        TrainOptions { kind, vocab_size }
    }

    fn train(kind: TokenizerKind, vocab_size: usize) -> Tokenizer {
        Tokenizer::train(&[&text()], options(kind, vocab_size), &mut |_| {}).unwrap()
    }

    fn plain(t: &Tokenizer, s: &str) -> Vec<u32> {
        t.encode(s, &mut Encoding::Plain).unwrap()
    }

    /// One trained tokenizer per kind, shared by the tests that only read it
    /// (training is the slow part under Miri).
    fn shared(kind: TokenizerKind) -> &'static Tokenizer {
        static BPE: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
        static UNIGRAM: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
        let cell = match kind {
            TokenizerKind::Bpe => &BPE,
            TokenizerKind::Unigram => &UNIGRAM,
        };
        cell.get_or_init(|| train(kind, test_support::vocab(400)))
    }

    const KINDS: [TokenizerKind; 2] = [TokenizerKind::Bpe, TokenizerKind::Unigram];

    #[test]
    fn byte_level_round_trips_and_has_one_id_per_byte() {
        let t = Tokenizer::byte_level();
        let s = "caf\u{e9} \u{1f980} \u{65e5}\u{672c}\u{8a9e} Hello, world!";
        assert_eq!(t.decode(&plain(&t, s)).unwrap(), s);
        assert_eq!(plain(&t, s).len(), s.len());
        assert_eq!(t.vocab_size(), BASE_VOCAB_SIZE);
        assert_eq!(plain(&t, ""), Vec::<u32>::new());
        assert_eq!(t.decode(&[]).unwrap(), "");
    }

    #[test]
    fn specials_are_outside_the_byte_range_and_decode_to_nothing() {
        for special in [PAD, BOS, EOS, TASK, STORY] {
            assert!((256..FIRST_LEARNED_ID).contains(&special));
        }
        let t = Tokenizer::byte_level();
        assert_eq!(
            t.decode(&[BOS, 104, 105, EOS, PAD, TASK, STORY]).unwrap(),
            "hi"
        );
        assert_eq!(wrap_with_boundaries(&[7]), vec![BOS, 7, EOS]);
    }

    #[test]
    fn a_huge_letter_run_encodes_and_round_trips_in_the_normal_test_run() {
        let run = "ab".repeat(if cfg!(miri) { 500 } else { 50_000 });
        for kind in KINDS {
            let t = shared(kind);
            assert_eq!(t.decode(&plain(t, &run)).unwrap(), run, "{kind:?}");
        }
        let t = shared(TokenizerKind::Bpe);
        let mut rng = Rng::seed_from_u64(5);
        let mut mode = Encoding::Dropout {
            probability: 0.2,
            rng: &mut rng,
        };
        assert_eq!(t.decode(&t.encode(&run, &mut mode).unwrap()).unwrap(), run);
    }

    #[test]
    fn decode_rejects_ids_outside_the_vocabulary() {
        let t = Tokenizer::byte_level();
        assert_eq!(t.decode(&[104, 9999]), Err(TokenizerError::UnknownId(9999)));
        assert!(t.piece(9999).is_none());
    }

    #[test]
    fn both_kinds_compress_and_round_trip_unseen_text() {
        for kind in KINDS {
            let t = shared(kind);
            assert_eq!(t.kind(), kind);
            assert!(
                t.num_learned() > 30,
                "{kind:?} learned only {}",
                t.num_learned()
            );
            assert_eq!(t.vocab_size(), BASE_VOCAB_SIZE + t.num_learned());
            let sample = "the shadows on the cave wall";
            assert!(plain(t, sample).len() * 2 < sample.len(), "{kind:?}");
            for s in [
                sample,
                "a totally unseen sentence with \u{e9}\u{1f980} and 12345 digits!",
                "",
                "\n\n     SOCRATES\n",
            ] {
                assert_eq!(t.decode(&plain(t, s)).unwrap(), s, "{kind:?} {s:?}");
            }
        }
    }

    #[test]
    fn training_is_deterministic() {
        for kind in KINDS {
            assert_eq!(
                train(kind, test_support::vocab(350)).to_bytes(),
                train(kind, test_support::vocab(350)).to_bytes(),
                "{kind:?}"
            );
        }
    }

    #[test]
    fn training_reports_each_text_then_the_learning_steps() {
        let text = text();
        let texts = [text.as_str(), text.as_str(), text.as_str()];
        for kind in KINDS {
            let mut counting = Vec::new();
            let mut learning = Vec::new();
            let trained =
                Tokenizer::train(
                    &texts,
                    options(kind, BASE_VOCAB_SIZE + 20),
                    &mut |p| match p.phase {
                        TrainPhase::Counting => counting.push((p.done, p.total)),
                        TrainPhase::Learning => learning.push((p.done, p.total)),
                    },
                )
                .unwrap();
            assert_eq!(counting, vec![(1, 3), (2, 3), (3, 3)]);
            assert!(!learning.is_empty());
            assert!(
                learning
                    .iter()
                    .enumerate()
                    .all(|(i, &(done, _))| done == i + 1),
                "{kind:?}"
            );
            if kind == TokenizerKind::Bpe {
                assert_eq!(learning.len(), trained.num_learned());
            }
            let silent =
                Tokenizer::train(&texts, options(kind, BASE_VOCAB_SIZE + 20), &mut |_| {}).unwrap();
            assert_eq!(silent.to_bytes(), trained.to_bytes());
        }
    }

    #[test]
    fn serialization_round_trips_exactly() {
        for kind in KINDS {
            let t = shared(kind);
            let restored = Tokenizer::from_bytes(&t.to_bytes()).unwrap();
            assert_eq!(restored.to_bytes(), t.to_bytes());
            assert_eq!(restored.kind(), kind);
            let sample = "the fire behind them throws the shadows.";
            assert_eq!(plain(&restored, sample), plain(t, sample));
        }
        let byte_level = Tokenizer::byte_level();
        assert_eq!(
            Tokenizer::from_bytes(&byte_level.to_bytes())
                .unwrap()
                .vocab_size(),
            BASE_VOCAB_SIZE
        );
    }

    #[test]
    fn corrupt_files_are_errors() {
        assert_eq!(
            Tokenizer::from_bytes(b"nope").unwrap_err(),
            TokenizerError::BadFormat
        );
        assert!(Tokenizer::from_bytes(b"").is_err());
        for kind in KINDS {
            let good = shared(kind).to_bytes();
            // Every truncation and one trailing byte must fail.
            for cut in (0..good.len()).step_by(if cfg!(miri) { 40 } else { 1 }) {
                assert!(
                    Tokenizer::from_bytes(&good[..cut]).is_err(),
                    "{kind:?} cut at {cut}"
                );
            }
            let mut extra = good.clone();
            extra.push(0);
            assert!(Tokenizer::from_bytes(&extra).is_err());
            let mut other_version = good.clone();
            other_version[4] = 2;
            assert_eq!(
                Tokenizer::from_bytes(&other_version).unwrap_err(),
                TokenizerError::BadFormat
            );
            let mut unknown_kind = good;
            unknown_kind[8] = 9;
            assert_eq!(
                Tokenizer::from_bytes(&unknown_kind).unwrap_err(),
                TokenizerError::UnknownKind
            );
        }
        // A BPE merge that refers to an id that does not exist yet.
        let mut forward = Vec::new();
        forward.extend_from_slice(b"HMTK");
        forward.extend_from_slice(&1u32.to_le_bytes());
        forward.push(0);
        forward.extend_from_slice(&1u32.to_le_bytes());
        forward.extend_from_slice(&FIRST_LEARNED_ID.to_le_bytes());
        forward.extend_from_slice(&97u32.to_le_bytes());
        assert!(matches!(
            Tokenizer::from_bytes(&forward),
            Err(TokenizerError::Corrupt(_))
        ));
        // A learned-token count far larger than the file.
        let mut huge = forward[..9].to_vec();
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            Tokenizer::from_bytes(&huge).unwrap_err(),
            TokenizerError::VocabTooLarge
        );
        let mut many = forward[..9].to_vec();
        many.extend_from_slice(&100_000u32.to_le_bytes());
        assert!(Tokenizer::from_bytes(&many).is_err());
    }

    #[test]
    fn kind_names_round_trip_and_unknown_names_fail() {
        for kind in KINDS {
            assert_eq!(TokenizerKind::from_name(kind.name()), Ok(kind));
        }
        assert_eq!(
            TokenizerKind::from_name("BPE"),
            Err(TokenizerError::UnknownKind)
        );
    }

    #[test]
    fn oversized_vocabulary_is_an_error() {
        let wanted = options(TokenizerKind::Bpe, MAX_VOCAB_SIZE + 1);
        assert_eq!(
            Tokenizer::train(&["a"], wanted, &mut |_| {}).unwrap_err(),
            TokenizerError::VocabTooLarge
        );
    }

    #[test]
    fn a_vocabulary_at_or_below_the_base_is_byte_level() {
        for kind in KINDS {
            let t = Tokenizer::train(&["abab abab"], options(kind, 10), &mut |_| {}).unwrap();
            assert_eq!(t.vocab_size(), BASE_VOCAB_SIZE);
            assert_eq!(plain(&t, "abab").len(), 4);
        }
    }

    #[test]
    fn dropout_changes_the_split_but_never_the_text() {
        let t = shared(TokenizerKind::Bpe);
        let s = "the shadows on the cave wall are the only world the prisoners know. "
            .repeat(test_support::reps(5));
        let exact = plain(t, &s);
        let mut rng = Rng::seed_from_u64(7);
        let dropped = t
            .encode(
                &s,
                &mut Encoding::Dropout {
                    probability: 0.3,
                    rng: &mut rng,
                },
            )
            .unwrap();
        assert_eq!(t.decode(&dropped).unwrap(), s);
        assert!(
            dropped.len() > exact.len(),
            "{} vs {}",
            dropped.len(),
            exact.len()
        );
        assert_ne!(dropped, exact);
        // The same seed gives the same ids.
        let mut again = Rng::seed_from_u64(7);
        assert_eq!(
            t.encode(
                &s,
                &mut Encoding::Dropout {
                    probability: 0.3,
                    rng: &mut again
                }
            )
            .unwrap(),
            dropped
        );
        // Repeated chunks are not cached: two occurrences can differ.
        let mut varied = Rng::seed_from_u64(11);
        let repeated = " shadows".repeat(test_support::reps(30));
        let ids = t
            .encode(
                &repeated,
                &mut Encoding::Dropout {
                    probability: 0.5,
                    rng: &mut varied,
                },
            )
            .unwrap();
        let first = t.encode(" shadows", &mut Encoding::Plain).unwrap();
        assert!(ids.len() > first.len() * test_support::reps(30));
        // Probability 1 is plain bytes.
        let all = t
            .encode(
                "the cave",
                &mut Encoding::Dropout {
                    probability: 1.0,
                    rng: &mut Rng::seed_from_u64(1),
                },
            )
            .unwrap();
        assert_eq!(all.len(), "the cave".len());
    }

    #[test]
    fn dropout_with_zero_probability_equals_plain() {
        let t = shared(TokenizerKind::Bpe);
        let s = text();
        let mut rng = Rng::seed_from_u64(3);
        assert_eq!(
            t.encode(
                &s,
                &mut Encoding::Dropout {
                    probability: 0.0,
                    rng: &mut rng
                }
            )
            .unwrap(),
            plain(t, &s)
        );
    }

    #[test]
    fn dropout_is_checked_before_any_work() {
        let t = shared(TokenizerKind::Bpe);
        let mut rng = Rng::seed_from_u64(1);
        for bad in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
            let mut mode = Encoding::Dropout {
                probability: bad,
                rng: &mut rng,
            };
            assert_eq!(
                t.encode("the", &mut mode),
                Err(TokenizerError::BadProbability),
                "{bad}"
            );
        }
        let unigram = shared(TokenizerKind::Unigram);
        let mut mode = Encoding::Dropout {
            probability: 0.1,
            rng: &mut rng,
        };
        assert_eq!(
            unigram.encode("the", &mut mode),
            Err(TokenizerError::DropoutNotSupported(TokenizerKind::Unigram))
        );
    }
}
