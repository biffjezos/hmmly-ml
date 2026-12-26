//! The CPU reference benchmarks, in the shape every backend reports in
//! ([`BenchResult`]).
//!
//! The clock is passed in, so the same code runs natively (`Instant`) and in
//! the browser (`performance.now`), neither of which this crate may assume.
//! Nothing runs unless a caller asks.
//!
//! Taken over from scriptonait's `llm-core`.

use std::hint::black_box;

use hmmly_compute::{BenchResult, median_ms};
use hmmly_ml_ops::{AttentionShape, HeadLayout, PseudoRandom, attention_fwd, linear_fwd};
use hmmly_tokenizer::{Encoding, Tokenizer, TokenizerKind, TrainOptions};

/// `count` as a work size: exact far past anything a case here counts.
#[expect(clippy::cast_precision_loss, reason = "a rate to a few digits")]
fn size(count: usize) -> f64 {
    count as f64
}

/// Milliseconds from any monotonic clock.
pub type Clock<'a> = &'a mut dyn FnMut() -> f64;

/// The median time of `runs` runs of `work`, after one to warm up.
fn timed(clock: Clock, runs: usize, mut work: impl FnMut()) -> f64 {
    work();
    let times: Vec<f64> = (0..runs)
        .map(|_| {
            let start = clock();
            work();
            clock() - start
        })
        .collect();
    // A clock that goes backwards times nothing.
    median_ms(&times).unwrap_or(0.0)
}

fn noise(random: &mut PseudoRandom, len: usize) -> Vec<f32> {
    (0..len).map(|_| random.next_f32() - 0.5).collect()
}

/// The CPU cases: the dense matrix product, attention, and encoding and
/// training with the tokenizer. Sized to finish in about a second on a laptop
/// core. A case whose own fixed input is refused is left out.
pub fn run_cpu(clock: Clock) -> Vec<BenchResult> {
    let mut random = PseudoRandom::seed_from_u64(7);
    let mut out = Vec::new();
    let case = |id, shape, work, unit, ms| BenchResult::new("cpu", id, shape, work, unit, ms);

    let (rows, input, output) = (128, 256, 256);
    let inputs = noise(&mut random, rows * input);
    let weights = noise(&mut random, output * input);
    let ms = timed(clock, 5, || {
        black_box(linear_fwd(&inputs, &weights, rows, input, output).ok());
    });
    let flops = 2.0 * size(rows * input * output);
    out.push(case(
        "linear_fwd",
        format!("{rows}x{input}x{output}"),
        flops / 1e9,
        "GFLOP/s",
        ms,
    ));

    let (t_len, heads, kv_heads, head_dim, window) = (128, 4, 2, 32, 64);
    let queries = noise(&mut random, t_len * heads * head_dim);
    let keys = noise(&mut random, t_len * kv_heads * head_dim);
    let values = noise(&mut random, t_len * kv_heads * head_dim);
    let shape = AttentionShape {
        t_len,
        window,
        layout: HeadLayout {
            heads,
            kv_heads,
            head_dim,
        },
    };
    let ms = timed(clock, 5, || {
        black_box(attention_fwd(&queries, &keys, &values, shape).ok());
    });
    out.push(case(
        "attention_fwd",
        format!("t{t_len} h{heads}/{kv_heads} d{head_dim} w{window}"),
        size(t_len * heads) / 1e6,
        "Mrows/s",
        ms,
    ));

    let words = [
        "the", "story", "of", "a", "quiet", "house", "INT.", "night", "and", "rain",
    ];
    let text: String = (0..60_000)
        .filter_map(|_| words.get(random.gen_range(words.len())?))
        .flat_map(|word| [word, " "])
        .collect();
    let options = TrainOptions {
        kind: TokenizerKind::Bpe,
        vocab_size: 1000,
    };
    let Ok(tokenizer) = Tokenizer::train(&[&text], options, &mut |_| {}) else {
        return out;
    };
    let bytes = format!("{} bytes", text.len());
    let megabytes = size(text.len()) / 1e6;
    let ms = timed(clock, 3, || {
        black_box(tokenizer.encode(&text, &mut Encoding::Plain).ok());
    });
    out.push(case(
        "tokenizer_encode",
        bytes.clone(),
        megabytes,
        "MB/s",
        ms,
    ));
    let ms = timed(clock, 1, || {
        black_box(Tokenizer::train(&[&text], options, &mut |_| {}).ok());
    });
    out.push(case("tokenizer_train", bytes, megabytes, "MB/s", ms));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cpu_case_reports_a_positive_rate() {
        let start = std::time::Instant::now();
        let mut clock = || start.elapsed().as_secs_f64() * 1000.0;
        let results = run_cpu(&mut clock);
        assert_eq!(results.len(), 4);
        for r in &results {
            assert!(
                r.rate > 0.0 && r.rate.is_finite(),
                "{} gave {}",
                r.id,
                r.rate
            );
        }
    }
}
