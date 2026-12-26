//! Benchmark results, in one shape for every backend.
//!
//! A benchmark runs **only on request**, never at startup. Its results are
//! stored once per device and later used to pick a kernel option
//! ([`mark_selected`], [`chosen_variant`]). The cases, the options and the
//! kernels belong to the crate that measures them; this crate only fixes the
//! answer. Nothing here is padded: a number that was not measured is absent.
//!
//! Privacy: results describe the machine they were measured on. They leave it
//! only to the server the user chose, and are never logged.
//!
//! Taken over from scriptonait's `llm-core`.

use std::fmt::Write as _;

/// The most bytes an id (benchmark, kernel option or device class) may have.
pub const MAX_ID_BYTES: usize = 64;

/// Largest difference from the reference an option may show and still be
/// chosen.
pub const MATCH_TOLERANCE: f32 = 1e-2;

/// A later-listed option replaces the current best only when it takes less
/// than this share of its time, so a choice does not flip between runs on
/// noise.
pub const SWITCH_MARGIN: f64 = 0.98;

/// Whether `id` is a well-formed id: 1 to [`MAX_ID_BYTES`] bytes, each a
/// lower-case ASCII letter, a digit or `_`. This is the one definition for
/// benchmark ids, kernel option ids and device class names; kernel option
/// registries in backend crates use it too.
#[must_use]
pub fn is_valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_ID_BYTES
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// The median of `samples` (milliseconds), or `None` if there are none or
/// any is not a finite non-negative number. Even counts average the two
/// middle values.
#[must_use]
pub fn median_ms(samples: &[f64]) -> Option<f64> {
    if samples.is_empty() || samples.iter().any(|s| !(s.is_finite() && *s >= 0.0)) {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    Some(if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        f64::midpoint(sorted[mid - 1], sorted[mid])
    })
}

/// One measured case.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchResult {
    /// Where it ran: `cpu`, `cuda`, `webgpu`.
    pub backend: String,
    /// What was measured, such as `linear_fwd`.
    pub id: String,
    /// The kernel option measured, when the backend has several.
    pub variant: Option<String>,
    /// The problem's size in words, such as `128x256x256`.
    pub shape: String,
    /// The median time of the measured runs.
    pub median_ms: f64,
    /// Work per second, in `unit`.
    pub rate: f64,
    /// The unit of `rate`, such as `GFLOP/s`, `GB/s` or `Mrows/s`.
    pub unit: String,
    /// Largest difference from the reference, where one was checked.
    pub max_error: Option<f32>,
    /// Set by [`mark_selected`]: the option to prefer on this shape.
    pub selected: bool,
}

impl BenchResult {
    /// A result of `work`, counted in the unit's own measure (10⁹ operations
    /// for `GFLOP/s`), that took `median_ms`. It has no option, is unchecked
    /// and not selected.
    #[must_use]
    pub fn new(
        backend: &str,
        id: &str,
        shape: String,
        work: f64,
        unit: &str,
        median_ms: f64,
    ) -> Self {
        Self {
            backend: backend.to_owned(),
            id: id.to_owned(),
            variant: None,
            shape,
            median_ms,
            rate: work / (median_ms.max(1e-9) / 1000.0),
            unit: unit.to_owned(),
            max_error: None,
            selected: false,
        }
    }
}

/// In each (backend, case, shape) group of options, marks the one to prefer:
/// among those that matched the reference, the earliest listed, unless a later
/// one is at least 2% faster than the best so far.
pub fn mark_selected(results: &mut [BenchResult]) {
    for result in results.iter_mut() {
        result.selected = false;
    }
    let mut best: Vec<usize> = Vec::new();
    for (index, result) in results.iter().enumerate() {
        let matched = result.max_error.is_some_and(|e| e <= MATCH_TOLERANCE);
        if result.variant.is_none() || !matched {
            continue;
        }
        let group = |r: &BenchResult| {
            r.backend == result.backend && r.id == result.id && r.shape == result.shape
        };
        match best.iter_mut().find(|at| group(&results[**at])) {
            None => best.push(index),
            Some(at) => {
                if result.median_ms < results[*at].median_ms * SWITCH_MARGIN {
                    *at = index;
                }
            }
        }
    }
    for at in best {
        results[at].selected = true;
    }
}

/// The variant to run for `backend` and case `id`: the one selected on the
/// most shapes, ties going to the lower total time. `None` when no option
/// matched the reference.
#[must_use]
pub fn chosen_variant(results: &[BenchResult], backend: &str, id: &str) -> Option<String> {
    let mut tally: Vec<(&str, usize, f64)> = Vec::new();
    for result in results
        .iter()
        .filter(|r| r.backend == backend && r.id == id)
    {
        let Some(variant) = result.variant.as_deref() else {
            continue;
        };
        match tally.iter_mut().find(|t| t.0 == variant) {
            Some(t) => {
                t.1 += usize::from(result.selected);
                t.2 += result.median_ms;
            }
            None => tally.push((variant, usize::from(result.selected), result.median_ms)),
        }
    }
    tally.retain(|t| t.1 > 0);
    tally.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.total_cmp(&b.2)));
    tally.first().map(|t| t.0.to_owned())
}

/// `text` as a JSON string.
fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c < ' ' => {
                // Writing to a `String` cannot fail.
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A number JSON can hold, or `null`.
fn json_number<T: std::fmt::Display + Into<f64> + Copy>(value: T) -> String {
    if value.into().is_finite() {
        value.to_string()
    } else {
        "null".to_owned()
    }
}

/// `results` as a JSON array, the form an app's page and server both read.
#[must_use]
pub fn to_json(results: &[BenchResult]) -> String {
    let rows: Vec<String> = results
        .iter()
        .map(|r| {
            let variant = r.variant.as_deref().map_or("null".to_owned(), json_string);
            let error = r.max_error.map_or("null".to_owned(), json_number);
            format!(
                "{{\"backend\":{},\"id\":{},\"variant\":{variant},\"shape\":{},\"medianMs\":{},\"rate\":{},\"unit\":{},\"maxError\":{error},\"selected\":{}}}",
                json_string(&r.backend),
                json_string(&r.id),
                json_string(&r.shape),
                json_number(r.median_ms),
                json_number(r.rate),
                json_string(&r.unit),
                r.selected
            )
        })
        .collect();
    format!("[{}]", rows.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(variant: &str, shape: &str, ms: f64, error: f32) -> BenchResult {
        BenchResult {
            variant: Some(variant.to_owned()),
            max_error: Some(error),
            ..BenchResult::new("cuda", "linear_fwd", shape.to_owned(), 1.0, "GFLOP/s", ms)
        }
    }

    #[test]
    fn selection_prefers_the_earlier_option_within_two_percent_and_never_a_wrong_one() {
        let mut rows = vec![
            result("a", "s1", 10.0, 0.0),
            result("b", "s1", 9.9, 0.0), // 1% faster: not enough to switch
            result("c", "s1", 5.0, 0.5), // faster but wrong
            result("a", "s2", 10.0, 0.0),
            result("b", "s2", 9.0, 0.0), // 10% faster: switches
        ];
        mark_selected(&mut rows);
        let picked: Vec<_> = rows
            .iter()
            .filter(|r| r.selected)
            .map(|r| (r.variant.as_deref().unwrap(), r.shape.as_str()))
            .collect();
        assert_eq!(picked, [("a", "s1"), ("b", "s2")]);
        // One shape each; the total time breaks the tie.
        assert_eq!(
            chosen_variant(&rows, "cuda", "linear_fwd").as_deref(),
            Some("b")
        );
        assert_eq!(chosen_variant(&rows, "cuda", "attention_fwd"), None);
        let mut nan = vec![result("a", "s", 1.0, f32::NAN)];
        mark_selected(&mut nan);
        assert!(!nan[0].selected, "a NaN error does not match");
    }

    #[test]
    fn json_escapes_text_and_says_null_for_what_it_cannot_hold() {
        let mut row = result("a", "4 \"x\"\n", 2.0, f32::NAN);
        row.variant = None;
        assert_eq!(
            to_json(&[row]),
            "[{\"backend\":\"cuda\",\"id\":\"linear_fwd\",\"variant\":null,\
             \"shape\":\"4 \\\"x\\\"\\u000a\",\"medianMs\":2,\"rate\":500,\"unit\":\"GFLOP/s\",\
             \"maxError\":null,\"selected\":false}]"
        );
        assert_eq!(to_json(&[]), "[]");
    }

    #[test]
    fn the_median_refuses_what_is_not_a_time() {
        assert_eq!(median_ms(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median_ms(&[4.0, 2.0]), Some(3.0));
        assert_eq!(median_ms(&[]), None);
        assert_eq!(median_ms(&[1.0, f64::NAN]), None);
        assert_eq!(median_ms(&[-1.0]), None);
    }

    #[test]
    fn ids_are_bounded() {
        assert!(is_valid_id("tile_64x64_4x4"));
        assert!(is_valid_id(&"x".repeat(MAX_ID_BYTES)));
        assert!(!is_valid_id(&"x".repeat(MAX_ID_BYTES + 1)));
        for bad in ["", "A", "a b", "a-b"] {
            assert!(!is_valid_id(bad), "{bad}");
        }
    }
}
