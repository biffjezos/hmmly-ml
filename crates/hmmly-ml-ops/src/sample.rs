//! Drawing one token from a row of logits: the one sampler of every model.

use std::fmt;

use crate::{OpError, PseudoRandom, argmax};

/// Which tokens may be drawn, and how flat their distribution is. The
/// default is the plain distribution at temperature 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleFilter {
    /// Divides the logits; 0 takes the highest, without drawing.
    pub temperature: f32,
    /// Keeps only the `top_k` highest; 0 keeps all.
    pub top_k: usize,
    /// Keeps only tokens at least `min_p` times as likely as the most likely
    /// one, which always stays; 0 keeps all. Applied after `top_k`.
    pub min_p: f32,
    /// Keeps the most likely tokens whose probabilities reach `top_p`; 1
    /// keeps all. Applied last.
    pub top_p: f32,
}

impl Default for SampleFilter {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            min_p: 0.0,
            top_p: 1.0,
        }
    }
}

/// Why nothing is drawn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleError {
    /// A setting of the filter is out of range.
    Setting(&'static str),
    /// No logit, one that is NaN or infinity, or none above minus infinity.
    NotFinite,
    /// Out of memory.
    Op(OpError),
}

impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Setting(name) => write!(f, "sampling setting {name} is out of range"),
            Self::NotFinite => write!(f, "the logits have no finite distribution"),
            Self::Op(error) => write!(f, "sampling: {error}"),
        }
    }
}

impl std::error::Error for SampleError {}

impl SampleFilter {
    /// Whether every setting is in range.
    ///
    /// # Errors
    /// [`SampleError::Setting`] with the name of the first that is not.
    pub fn check(&self) -> Result<(), SampleError> {
        let at_least_zero = |value: f32| value.is_finite() && value >= 0.0;
        if !at_least_zero(self.temperature) {
            return Err(SampleError::Setting("temperature"));
        }
        if !at_least_zero(self.min_p) {
            return Err(SampleError::Setting("min_p"));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(SampleError::Setting("top_p"));
        }
        Ok(())
    }
}

/// The index of one logit, drawn under `filter`. A logit of minus infinity is
/// never drawn: that is how a caller forbids a token. Equal logits keep the
/// order of their indices.
///
/// # Errors
/// [`SampleError`] for a setting out of range or logits without a
/// distribution.
pub fn sample(
    logits: &[f32],
    filter: &SampleFilter,
    rng: &mut PseudoRandom,
) -> Result<usize, SampleError> {
    filter.check()?;
    if logits.iter().any(|&l| l.is_nan() || l == f32::INFINITY) {
        return Err(SampleError::NotFinite);
    }
    let first = argmax(logits).filter(|&i| logits[i].is_finite());
    let first = first.ok_or(SampleError::NotFinite)?;
    if filter.temperature <= 0.0 {
        return Ok(first);
    }
    let mut order = Vec::new();
    order
        .try_reserve_exact(logits.len())
        .map_err(|_| SampleError::Op(OpError::Allocation))?;
    order.extend(logits.iter().copied().enumerate());
    // Highest first; the sort keeps equal ones in order.
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    if filter.top_k > 0 {
        order.truncate(filter.top_k);
    }
    // From here a score is the likelihood relative to the leader's.
    let highest = order[0].1;
    for (_, score) in &mut order {
        *score = ((*score - highest) / filter.temperature).exp();
    }
    if filter.min_p > 0.0 {
        let kept = order.iter().take_while(|(_, p)| *p >= filter.min_p).count();
        order.truncate(kept.max(1));
    }
    let mut total: f32 = order.iter().map(|(_, p)| p).sum();
    if filter.top_p < 1.0 {
        let limit = filter.top_p * total;
        let mut mass = 0.0;
        let kept = order.iter().position(|(_, p)| {
            mass += p;
            mass >= limit
        });
        if let Some(last) = kept {
            order.truncate(last + 1);
            total = mass;
        }
    }
    let mut draw = rng.next_f32() * total;
    for &(index, p) in &order {
        draw -= p;
        if draw < 0.0 {
            return Ok(index);
        }
    }
    // Rounding can leave a sliver: it belongs to the most likely token.
    Ok(order[0].0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which of the indices 200 draws hit.
    fn drawn(logits: &[f32], filter: &SampleFilter) -> Vec<bool> {
        let mut rng = PseudoRandom::seed_from_u64(3);
        let mut seen = vec![false; logits.len()];
        for _ in 0..200 {
            seen[sample(logits, filter, &mut rng).unwrap()] = true;
        }
        seen
    }

    #[test]
    fn every_cut_narrows_the_field() {
        let logits = [0.0, 2.0, 1.9, -4.0];
        let plain = SampleFilter::default();
        let cut = |filter| drawn(&logits, &filter);
        assert_eq!(cut(plain)[..3], [true, true, true]);
        let greedy = SampleFilter {
            temperature: 0.0,
            ..plain
        };
        assert_eq!(cut(greedy), [false, true, false, false]);
        for filter in [
            SampleFilter { top_k: 2, ..plain },
            SampleFilter {
                min_p: 0.5,
                ..plain
            },
            SampleFilter {
                top_p: 0.7,
                ..plain
            },
        ] {
            assert_eq!(cut(filter), [false, true, true, false], "{filter:?}");
        }
        // The leader stays whatever the cut.
        let all = SampleFilter {
            min_p: 5.0,
            ..plain
        };
        assert_eq!(cut(all), [false, true, false, false]);
    }

    #[test]
    fn a_forbidden_token_is_never_drawn() {
        let logits = [f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY];
        assert_eq!(
            drawn(&logits, &SampleFilter::default()),
            [false, true, false]
        );
    }

    #[test]
    fn bad_settings_and_logits_are_refused() {
        let mut rng = PseudoRandom::seed_from_u64(1);
        let plain = SampleFilter::default();
        for logits in [&[][..], &[f32::NAN], &[f32::INFINITY], &[f32::NEG_INFINITY]] {
            assert_eq!(
                sample(logits, &plain, &mut rng),
                Err(SampleError::NotFinite)
            );
        }
        for (name, filter) in [
            (
                "temperature",
                SampleFilter {
                    temperature: -1.0,
                    ..plain
                },
            ),
            (
                "min_p",
                SampleFilter {
                    min_p: f32::NAN,
                    ..plain
                },
            ),
            (
                "top_p",
                SampleFilter {
                    top_p: 0.0,
                    ..plain
                },
            ),
        ] {
            assert_eq!(
                sample(&[1.0], &filter, &mut rng),
                Err(SampleError::Setting(name))
            );
        }
    }
}
