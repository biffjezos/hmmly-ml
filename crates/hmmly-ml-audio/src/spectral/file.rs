//! The Spectral model's file: a safetensors stream with the manifest under
//! [`MANIFEST_KEY`] and the F32 tensors `mean` and `transitions`.

use std::io::{Read, Write};

use serde::{Deserialize, Serialize};

use super::Model;
use crate::config::Precision;
use crate::stream::{
    ArtifactError, Tensor, end, read_header_bytes, read_values, valid_id, write_header,
    write_values,
};

/// Names a Spectral model file's manifest in its safetensors metadata.
pub(crate) const MANIFEST_KEY: &str = "fahrstuhl_spectral";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    model_id: String,
    version: u64,
    bins: usize,
    frames_learned: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    #[serde(rename = "__metadata__")]
    metadata: Metadata,
    mean: Tensor,
    transitions: Tensor,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    fahrstuhl_spectral: String,
}

impl Model {
    /// Writes the model file.
    ///
    /// # Errors
    /// [`ArtifactError::Io`] if writing fails.
    pub fn save(&self, mut sink: impl Write) -> Result<(), ArtifactError> {
        let manifest = Manifest {
            model_id: self.id.clone(),
            version: self.version,
            bins: self.bins(),
            frames_learned: self.frames_learned,
        };
        let manifest =
            serde_json::to_string(&manifest).map_err(|e| ArtifactError::Header(e.to_string()))?;
        let mean = self.mean.len() * 4;
        let end = mean + self.transitions.len() * 4;
        let rows = self.transitions.len() / self.bins();
        let header = serde_json::json!({
            "__metadata__": {MANIFEST_KEY: manifest},
            "mean": {"dtype": "F32", "shape": [self.bins()], "data_offsets": [0, mean]},
            "transitions": {
                "dtype": "F32",
                "shape": [rows, self.bins()],
                "data_offsets": [mean, end],
            },
        });
        write_header(&mut sink, &header)?;
        let dtype = Precision::Float32.dtype();
        write_values(&mut sink, dtype, &self.mean)?;
        Ok(write_values(&mut sink, dtype, &self.transitions)?)
    }

    /// Loads a model from `source`, which must end where the weights end.
    ///
    /// # Errors
    /// [`ArtifactError`] for anything but a complete, consistent file.
    pub fn load(mut source: impl Read) -> Result<Self, ArtifactError> {
        let header = read_header_bytes(&mut source)?;
        load_after_header(&header, source)
    }
}

/// [`Model::load`] for a stream whose header has been read.
pub(crate) fn load_after_header(
    header: &[u8],
    mut source: impl Read,
) -> Result<Model, ArtifactError> {
    let header: Header =
        serde_json::from_slice(header).map_err(|e| ArtifactError::Header(e.to_string()))?;
    let manifest: Manifest = serde_json::from_str(&header.metadata.fahrstuhl_spectral)
        .map_err(|e| ArtifactError::Header(e.to_string()))?;
    let bins = manifest.bins;
    if !valid_id(&manifest.model_id) {
        return Err(ArtifactError::Manifest("model_id"));
    }
    if bins < 2 {
        return Err(ArtifactError::Manifest("bins"));
    }
    let rows = match header.transitions.shape[..] {
        [rows, width] if width == bins as u64 => rows,
        _ => return Err(ArtifactError::Manifest("shape")),
    };
    // Both shapes are a file's word: the sizes they claim must be countable.
    let values = usize::try_from(rows)
        .ok()
        .and_then(|rows| rows.checked_mul(bins))
        .ok_or(ArtifactError::Memory)?;
    let ends = (bins as u64).checked_mul(4).zip(
        (values as u64)
            .checked_add(bins as u64)
            .and_then(|n| n.checked_mul(4)),
    );
    let (mean_bytes, end_byte) = ends.ok_or(ArtifactError::Memory)?;
    let fields = [
        (header.mean.shape == [bins as u64], "shape"),
        (
            header.mean.dtype == "F32" && header.transitions.dtype == "F32",
            "dtype",
        ),
        (header.mean.data_offsets == [0, mean_bytes], "data_offsets"),
        (
            header.transitions.data_offsets == [mean_bytes, end_byte],
            "data_offsets",
        ),
    ];
    if let Some((_, field)) = fields.iter().find(|(ok, _)| !ok) {
        return Err(ArtifactError::Manifest(field));
    }
    let dtype = Precision::Float32.dtype();
    let mean = read_values(&mut source, dtype, bins)?;
    let transitions = read_values(&mut source, dtype, values)?;
    end(&mut source)?;
    Ok(Model {
        id: manifest.model_id,
        version: manifest.version,
        mean,
        transitions,
        frames_learned: manifest.frames_learned,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::{ModelInfo, inspect, rename};

    /// A file as fahrstuhlmusik's writer (safetensors 0.8) made it before this
    /// crate took the format over.
    const APP_FILE: &[u8] = include_bytes!("../../fixtures/app-spectral.safetensors");

    #[test]
    fn a_file_the_app_wrote_still_loads() {
        let model = Model::load(APP_FILE).unwrap();
        assert_eq!(model.model_id(), "fixture");
        assert_eq!((model.version(), model.frames_learned()), (2, 5));
        assert_eq!(model.mean(), [0.0, 0.25, 0.5]);
        assert_eq!(model.transitions(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut saved = Vec::new();
        model.save(&mut saved).unwrap();
        assert_eq!(Model::load(&saved[..]).unwrap(), model);
    }

    #[test]
    fn a_new_model_saves_and_is_described_as_untrained() {
        let mut file = Vec::new();
        Model::new("new", 513).unwrap().save(&mut file).unwrap();
        assert_eq!(
            inspect(&file[..]).unwrap(),
            ModelInfo::Spectral {
                model_id: "new".to_owned(),
                version: 0,
                bins: 513,
                frames_learned: 0,
                parameter_count: 513,
                trained: false,
            }
        );
    }

    #[test]
    fn renaming_keeps_the_weights() {
        let mut renamed = Vec::new();
        rename(APP_FILE, &mut renamed, "other").unwrap();
        let (before, after) = (
            Model::load(APP_FILE).unwrap(),
            Model::load(&renamed[..]).unwrap(),
        );
        assert_eq!(after.model_id(), "other");
        assert_eq!(after.transitions(), before.transitions());
        assert_eq!(after.frames_learned(), 5);
    }

    #[test]
    fn a_damaged_or_oversized_file_is_refused() {
        let refused = |from: &str, to: &str| {
            assert_eq!(from.len(), to.len());
            let mut file = APP_FILE.to_vec();
            let at = file
                .windows(from.len())
                .position(|w| w == from.as_bytes())
                .expect("the file holds the text");
            file[at..at + to.len()].copy_from_slice(to.as_bytes());
            Model::load(&file[..]).unwrap_err().to_string()
        };
        assert!(refused(r#"\"bins\":3"#, r#"\"bins\":1"#).contains("bins"));
        assert!(refused("[2,3]", "[9,3]").contains("data_offsets"));
        assert!(refused("[2,3]", "[2,4]").contains("shape"));
        assert!(Model::load(&APP_FILE[..APP_FILE.len() - 1]).is_err());
        let mut longer = APP_FILE.to_vec();
        longer.push(0);
        assert!(matches!(
            Model::load(&longer[..]),
            Err(ArtifactError::Trailing)
        ));
        let mut infinite = APP_FILE.to_vec();
        let last = infinite.len() - 4;
        infinite[last..].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(matches!(
            Model::load(&infinite[..]),
            Err(ArtifactError::NotFinite)
        ));
    }
}
