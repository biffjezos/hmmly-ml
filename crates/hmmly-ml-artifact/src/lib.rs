//! Model artifact envelope: header + opaque payload, with a content hash; and
//! the [`optimizer`] state every trainer saves, over bounded [`stream`]s.
//!
//! The payload is opaque; model plugins own its meaning. The envelope only
//! guarantees identity (id, version, kind) and integrity (SHA-256).
//!
//! Wire format: `HMLA` | u32 LE format version | u32 LE header length |
//! header JSON | payload.

pub mod optimizer;
pub mod stream;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const MAGIC: &[u8; 4] = b"HMLA";
/// Current envelope format version.
pub const FORMAT_VERSION: u32 = 1;
/// Upper bound for the header, to reject hostile inputs early.
pub const MAX_HEADER_BYTES: usize = 1 << 20;

/// Errors from reading or building artifacts.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ArtifactError {
    /// Input is not an artifact or is truncated.
    #[error("malformed artifact: {0}")]
    Malformed(&'static str),
    /// Envelope format version is not supported.
    #[error("unsupported format version {0}")]
    UnsupportedFormat(u32),
    /// Payload does not match the recorded hash.
    #[error("content hash mismatch")]
    HashMismatch,
    /// Header could not be parsed.
    #[error("invalid header: {0}")]
    Header(String),
}

/// Identity and integrity data of an artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactHeader {
    /// Stable artifact identifier.
    pub id: String,
    /// Monotonic version of this artifact.
    pub version: u32,
    /// Model family identifier, interpreted by the matching runtime.
    pub kind: String,
    /// Lowercase hex SHA-256 of the payload.
    pub content_hash: String,
    /// Free-form metadata (plugin-defined).
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// An immutable model/checkpoint artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArtifact {
    header: ArtifactHeader,
    payload: Vec<u8>,
}

/// Lowercase hex SHA-256.
#[must_use]
pub fn content_hash(bytes: &[u8]) -> String {
    let mut hasher = ContentHasher::default();
    hasher.update(bytes);
    hasher.finish()
}

/// [`content_hash`] of bytes that arrive in chunks.
#[derive(Debug, Clone, Default)]
pub struct ContentHasher(Sha256);

impl ContentHasher {
    /// Appends `chunk` to what is hashed.
    pub fn update(&mut self, chunk: &[u8]) {
        self.0.update(chunk);
    }

    /// The hash of everything appended, in lowercase hex.
    #[must_use]
    pub fn finish(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = self.0.finalize();
        let mut out = String::with_capacity(digest.len() * 2);
        for b in digest {
            out.push(char::from(HEX[usize::from(b >> 4)]));
            out.push(char::from(HEX[usize::from(b & 0x0f)]));
        }
        out
    }
}

fn read_u32(bytes: &[u8]) -> Result<u32, ArtifactError> {
    let arr: [u8; 4] = bytes
        .try_into()
        .map_err(|_| ArtifactError::Malformed("truncated"))?;
    Ok(u32::from_le_bytes(arr))
}

impl ModelArtifact {
    /// Build an artifact; the content hash is computed from the payload.
    pub fn new(
        id: impl Into<String>,
        version: u32,
        kind: impl Into<String>,
        metadata: BTreeMap<String, String>,
        payload: Vec<u8>,
    ) -> Self {
        let header = ArtifactHeader {
            id: id.into(),
            version,
            kind: kind.into(),
            content_hash: content_hash(&payload),
            metadata,
        };
        Self { header, payload }
    }

    /// Header (identity and hash).
    #[must_use]
    pub fn header(&self) -> &ArtifactHeader {
        &self.header
    }

    /// Opaque payload.
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// Serialize to the wire format.
    ///
    /// Fails if the header exceeds [`MAX_HEADER_BYTES`], so that everything
    /// `encode` produces can be read back by [`ModelArtifact::decode`].
    pub fn encode(&self) -> Result<Vec<u8>, ArtifactError> {
        let prefix = self.prefix()?;
        let mut out = Vec::with_capacity(prefix.len() + self.payload.len());
        out.extend_from_slice(&prefix);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// [`ModelArtifact::encode`] in the payload's own buffer: no second copy
    /// of the payload if it was built with room to spare for the header.
    ///
    /// # Errors
    /// As [`ModelArtifact::encode`].
    pub fn into_bytes(self) -> Result<Vec<u8>, ArtifactError> {
        let prefix = self.prefix()?;
        let mut out = self.payload;
        out.splice(0..0, prefix);
        Ok(out)
    }

    /// What comes before the payload.
    fn prefix(&self) -> Result<Vec<u8>, ArtifactError> {
        let header =
            serde_json::to_vec(&self.header).map_err(|e| ArtifactError::Header(e.to_string()))?;
        if header.len() > MAX_HEADER_BYTES {
            return Err(ArtifactError::Malformed("header too large"));
        }
        let header_len = u32::try_from(header.len())
            .map_err(|_| ArtifactError::Malformed("header too large"))?;
        let mut out = Vec::with_capacity(12 + header.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header);
        Ok(out)
    }

    /// Parse and verify the wire format, including the content hash.
    pub fn decode(bytes: &[u8]) -> Result<Self, ArtifactError> {
        if bytes.len() < 12 || &bytes[..4] != MAGIC {
            return Err(ArtifactError::Malformed("bad magic or length"));
        }
        let version = read_u32(&bytes[4..8])?;
        if version != FORMAT_VERSION {
            return Err(ArtifactError::UnsupportedFormat(version));
        }
        let hlen = usize::try_from(read_u32(&bytes[8..12])?)
            .map_err(|_| ArtifactError::Malformed("header too large"))?;
        if hlen > MAX_HEADER_BYTES {
            return Err(ArtifactError::Malformed("header too large"));
        }
        let rest = &bytes[12..];
        if rest.len() < hlen {
            return Err(ArtifactError::Malformed("truncated header"));
        }
        let (h, payload) = rest.split_at(hlen);
        let header: ArtifactHeader =
            serde_json::from_slice(h).map_err(|e| ArtifactError::Header(e.to_string()))?;
        if header.content_hash != content_hash(payload) {
            return Err(ArtifactError::HashMismatch);
        }
        Ok(Self {
            header,
            payload: payload.to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ModelArtifact {
        let mut m = BTreeMap::new();
        m.insert("k".into(), "v".into());
        ModelArtifact::new("a1", 3, "test", m, vec![1, 2, 3, 4])
    }

    #[test]
    fn roundtrip() {
        let a = sample();
        let bytes = a.encode().unwrap();
        assert_eq!(ModelArtifact::decode(&bytes).unwrap(), a);
        assert_eq!(a.into_bytes().unwrap(), bytes);
    }

    #[test]
    fn known_hash() {
        assert_eq!(
            content_hash(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn tampered_payload_rejected() {
        let mut b = sample().encode().unwrap();
        *b.last_mut().unwrap() ^= 1;
        assert_eq!(ModelArtifact::decode(&b), Err(ArtifactError::HashMismatch));
    }

    #[test]
    // Reason: building and encoding a 1 MiB header takes ~370 s under miri; it
    // runs natively. The miri exception list may only shrink.
    #[cfg_attr(miri, ignore = "1 MiB header is too slow under miri; covered natively")]
    fn encode_refuses_oversized_header() {
        let mut m = BTreeMap::new();
        m.insert("k".into(), "x".repeat(MAX_HEADER_BYTES));
        let a = ModelArtifact::new("a", 1, "t", m, vec![]);
        assert!(a.encode().is_err());
    }

    #[test]
    fn rejects_garbage_and_truncation() {
        assert!(ModelArtifact::decode(b"nope").is_err());
        let b = sample().encode().unwrap();
        assert!(ModelArtifact::decode(&b[..14]).is_err());
    }

    #[test]
    fn rejects_unknown_format_and_huge_header() {
        let mut b = sample().encode().unwrap();
        b[4] = 9;
        assert_eq!(
            ModelArtifact::decode(&b),
            Err(ArtifactError::UnsupportedFormat(9))
        );
        let mut b = sample().encode().unwrap();
        b[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(ModelArtifact::decode(&b).is_err());
    }
}
