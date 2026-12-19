//! The `.tok` file format.
//!
//! ```text
//!   "HMTK"            4 bytes
//!   version           u32 LE (1)
//!   kind              u8: 0 = bpe, 1 = unigram
//!   learned           u32 LE: number of learned tokens
//!   bpe:     learned x (left u32, right u32)
//!   unigram: 256 x cost (u32 LE, -ln(p) in 1/65536 units), the cost of each byte,
//!            then learned x (length u8, bytes, cost)
//! ```
//!
//! Everything else (pieces, rank map, lookup table) is derived. A change to
//! this layout is a version change; other versions are rejected.

use crate::{
    BASE_VOCAB_SIZE, MAX_VOCAB_SIZE, Model, Tokenizer, TokenizerError, TokenizerKind, base_pieces,
    bpe, unigram,
};

const MAGIC: &[u8; 4] = b"HMTK";
const VERSION: u32 = 1;

/// Reads fixed-size fields and fails, never panics, on a short file.
struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], TokenizerError> {
        if self.rest.len() < n {
            return Err(TokenizerError::Corrupt("the file ends early"));
        }
        let (head, tail) = self.rest.split_at(n);
        self.rest = tail;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, TokenizerError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, TokenizerError> {
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| TokenizerError::Corrupt("the file ends early"))?;
        Ok(u32::from_le_bytes(bytes))
    }
}

impl Tokenizer {
    /// Serialize to the `.tok` format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        let learned = u32::try_from(self.num_learned()).unwrap_or(u32::MAX);
        match &self.model {
            Model::Bpe(merges) => {
                out.push(0);
                out.extend_from_slice(&learned.to_le_bytes());
                for &(left, right) in merges.pairs() {
                    out.extend_from_slice(&left.to_le_bytes());
                    out.extend_from_slice(&right.to_le_bytes());
                }
            }
            Model::Unigram(table) => {
                out.push(1);
                out.extend_from_slice(&learned.to_le_bytes());
                for (id, cost) in table.costs().iter().enumerate() {
                    if (256..BASE_VOCAB_SIZE).contains(&id) {
                        continue;
                    }
                    if id >= BASE_VOCAB_SIZE {
                        let piece = &self.pieces[id];
                        out.push(u8::try_from(piece.len()).unwrap_or(u8::MAX));
                        out.extend_from_slice(piece);
                    }
                    out.extend_from_slice(&cost.to_le_bytes());
                }
            }
        }
        out
    }

    /// Parse the `.tok` format; anything malformed is an error.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let mut reader = Reader { rest: bytes };
        if reader.take(4).ok() != Some(MAGIC.as_slice()) {
            return Err(TokenizerError::BadFormat);
        }
        if reader.u32()? != VERSION {
            return Err(TokenizerError::BadFormat);
        }
        let kind = match reader.u8()? {
            0 => TokenizerKind::Bpe,
            1 => TokenizerKind::Unigram,
            _ => return Err(TokenizerError::UnknownKind),
        };
        let learned = usize::try_from(reader.u32()?).map_err(|_| TokenizerError::VocabTooLarge)?;
        if learned > MAX_VOCAB_SIZE - BASE_VOCAB_SIZE {
            return Err(TokenizerError::VocabTooLarge);
        }
        let tokenizer = match kind {
            TokenizerKind::Bpe => {
                let mut merges = Vec::with_capacity(learned.min(reader.rest.len() / 8));
                for _ in 0..learned {
                    merges.push((reader.u32()?, reader.u32()?));
                }
                let merges = bpe::Merges::new(merges)?;
                Self {
                    pieces: merges.pieces(),
                    model: Model::Bpe(merges),
                }
            }
            TokenizerKind::Unigram => {
                let mut pieces = base_pieces();
                let mut costs = vec![0u32; BASE_VOCAB_SIZE];
                for cost in costs.iter_mut().take(256) {
                    *cost = reader.u32()?;
                }
                for _ in 0..learned {
                    let len = usize::from(reader.u8()?);
                    pieces.push(reader.take(len)?.to_vec());
                    costs.push(reader.u32()?);
                }
                let table = unigram::Pieces::new(&pieces, costs)?;
                Self {
                    pieces,
                    model: Model::Unigram(table),
                }
            }
        };
        if !reader.rest.is_empty() {
            return Err(TokenizerError::Corrupt("bytes after the last token"));
        }
        Ok(tokenizer)
    }
}
