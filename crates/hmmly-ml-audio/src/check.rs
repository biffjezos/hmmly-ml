//! What the card checks of the backends share: how a result is compared with
//! the CPU reference, and the comparisons themselves, so that every backend is
//! held to the same ones. It reads no files and needs no network.

use std::sync::atomic::AtomicBool;

use hmmly_ml_llm_ops::Rng;

use crate::spectral::{self, Frames, Preprocessing};

/// The largest relative difference a card may show in full precision.
pub const TOLERANCE: f32 = 1e-3;

/// The name of the Spectral model's comparison.
pub const SPECTRAL: &str = "spectral";

/// What one comparison with the CPU reference found.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseReport {
    /// Which model.
    pub name: &'static str,
    /// Who computed the matrix products.
    pub matmul: &'static str,
    /// The largest difference, relative to the largest reference value.
    pub difference: f32,
    /// Whether the difference is within the tolerance.
    pub passed: bool,
}

/// Judges one comparison against `tolerance` and logs the verdict.
pub fn judge(
    log: &mut dyn FnMut(&str),
    name: &'static str,
    matmul: &'static str,
    difference: f32,
    tolerance: f32,
) -> CaseReport {
    let passed = difference <= tolerance;
    log(&format!(
        "{name}, {matmul}: {} (largest difference {difference:e})",
        if passed { "PASS" } else { "FAIL" }
    ));
    CaseReport {
        name,
        matmul,
        difference,
        passed,
    }
}

/// The largest difference between `other` and `reference`, relative to the
/// largest reference value or to `floor`; infinite for another length or a
/// value that is not a number.
#[must_use]
pub fn difference(reference: &[f32], other: &[f32], floor: f32) -> f32 {
    if reference.len() != other.len() {
        return f32::INFINITY;
    }
    let largest = reference.iter().fold(floor, |m: f32, v| m.max(v.abs()));
    let worst = reference
        .iter()
        .zip(other)
        .map(|(a, b)| (a - b).abs())
        .fold(
            0.0,
            |m: f32, d| if d.is_nan() { f32::INFINITY } else { m.max(d) },
        );
    worst / largest
}

/// The Spectral model trained and played on `engine` and on the CPU, from the
/// same random frames: the larger difference of the two.
///
/// # Errors
/// Whatever either side refuses.
pub async fn compare_spectral<E: spectral::Engine>(
    engine: &E,
) -> Result<f32, Box<dyn std::error::Error>>
where
    E::Error: 'static,
{
    let preprocessing = Preprocessing {
        sample_rate: spectral::SAMPLE_RATE,
        fft_size: 256,
        hop_size: 64,
    };
    let mut rng = Rng::seed_from_u64(7);
    let bytes: Vec<u8> = (0..40 * preprocessing.bins()?)
        .flat_map(|_| rng.next_f32().to_le_bytes())
        .collect();
    let frames = Frames::from_le_bytes(&bytes, &preprocessing)?;
    let mut reference = spectral::Model::new("check", frames.bins())?;
    let mut card = reference.clone();
    // Twice, so that the second batch continues from the first.
    for _ in 0..2 {
        spectral::cpu::train(&mut reference, &frames)?;
        engine.train(&mut card, &frames).await?;
    }
    let values = |m: &spectral::Model| [m.mean(), m.transitions()].concat();
    let trained = difference(&values(&reference), &values(&card), 1e-3);
    let run = AtomicBool::new(false);
    let expected = spectral::cpu::generate(&reference, 0.1, 0.8, &run)?;
    let played = engine.generate(&reference, 0.1, 0.8, &run).await?;
    Ok(trained.max(difference(&expected, &played, 1e-3)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_verdict_is_logged_as_it_is_recorded() {
        let mut lines = Vec::new();
        let mut log = |line: &str| lines.push(line.to_owned());
        assert!(judge(&mut log, "a", "kernel", 0.5, 0.5).passed);
        assert!(!judge(&mut log, "b", "kernel", f32::INFINITY, 0.5).passed);
        assert!(lines[0].starts_with("a, kernel: PASS"));
        assert!(lines[1].starts_with("b, kernel: FAIL"));
    }

    #[test]
    fn a_difference_is_relative_and_never_hidden() {
        assert_eq!(
            difference(&[2.0, 4.0], &[2.0, 3.0], 1e-3).to_bits(),
            0.25f32.to_bits()
        );
        assert!(difference(&[1.0], &[f32::NAN], 1e-3).is_infinite());
        assert!(difference(&[1.0], &[], 1e-3).is_infinite());
    }
}
