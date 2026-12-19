//! Grouped-query, causal, sliding-window attention: forward, single-step
//! decode and backward.
//!
//! Query head `h` reads key/value head `h / (heads / kv_heads)`, so a group of
//! query heads shares one key/value head (grouped-query attention); with
//! `kv_heads == heads` this is ordinary multi-head attention. Queries and keys
//! are expected to be rotated already ([`crate::rope_apply`]).
//!
//! The attention probabilities are stored **banded**, not dense: `[heads,
//! t_len, band]` with `band = band_width(t_len, window)`. Row `t` holds only
//! the in-window columns, column `j` meaning key position `band_lo(t) + j`
//! (entries past the causal diagonal stay 0). Memory and time are
//! `O(t_len * window)`, not `O(t_len^2)`.
//!
//! The dot products here are vector operations inside one attention row, not a
//! matrix product; the workspace's one matrix product stays in
//! `hmmly-compute-cpu`.

use hmmly_compute_cpu::{OpError, zeroed_f32};

use crate::num::usize_to_f32;
use crate::softmax::softmax_in_place;

/// How the query and key/value heads are laid out in a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadLayout {
    /// Number of query heads; a multiple of `kv_heads`.
    pub heads: usize,
    /// Number of key/value heads.
    pub kv_heads: usize,
    /// Width of one head.
    pub head_dim: usize,
}

/// The shape of a whole-sequence attention call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionShape {
    /// Number of positions (rows of `q`, `k` and `v`).
    pub t_len: usize,
    /// Sliding-window span: each position attends to at most this many keys
    /// (itself and the ones before it). At or above `t_len` it is full causal
    /// attention.
    pub window: usize,
    /// The head layout.
    pub layout: HeadLayout,
}

/// The gradients of [`attention_fwd`].
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionGrad {
    /// Gradient with respect to `q`, `[t_len, heads * head_dim]`.
    pub dq: Vec<f32>,
    /// Gradient with respect to `k`, `[t_len, kv_heads * head_dim]`.
    pub dk: Vec<f32>,
    /// Gradient with respect to `v`, `[t_len, kv_heads * head_dim]`.
    pub dv: Vec<f32>,
}

/// Number of stored probability columns per query row: the window, clamped to
/// the sequence length (and to at least 1).
#[must_use]
pub fn band_width(t_len: usize, window: usize) -> usize {
    window.max(1).min(t_len)
}

/// First key position attended by query position `t` under a `band`-wide
/// window.
fn band_lo(t: usize, band: usize) -> usize {
    t.saturating_sub(band.saturating_sub(1))
}

/// Everything derived from a layout, checked once.
struct Dims {
    hd: usize,
    kvd: usize,
    group: usize,
    scale: f32,
}

fn layout_dims(layout: HeadLayout) -> Result<Dims, OpError> {
    let HeadLayout {
        heads,
        kv_heads,
        head_dim,
    } = layout;
    if heads == 0 || kv_heads == 0 || head_dim == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(OpError::ShapeMismatch);
    }
    Ok(Dims {
        hd: heads.checked_mul(head_dim).ok_or(OpError::Overflow)?,
        kvd: kv_heads.checked_mul(head_dim).ok_or(OpError::Overflow)?,
        group: heads / kv_heads,
        scale: 1.0 / usize_to_f32(head_dim).sqrt(),
    })
}

/// A whole-sequence shape, checked: the layout is valid, `t_len` and `window`
/// are non-zero, and every buffer length fits in `usize`.
struct SeqDims {
    dims: Dims,
    band: usize,
    q_len: usize,
    kv_len: usize,
    probs_len: usize,
}

fn seq_dims(shape: AttentionShape) -> Result<SeqDims, OpError> {
    let dims = layout_dims(shape.layout)?;
    if shape.t_len == 0 || shape.window == 0 {
        return Err(OpError::ShapeMismatch);
    }
    let band = band_width(shape.t_len, shape.window);
    let q_len = shape.t_len.checked_mul(dims.hd).ok_or(OpError::Overflow)?;
    let kv_len = shape.t_len.checked_mul(dims.kvd).ok_or(OpError::Overflow)?;
    let probs_len = shape
        .layout
        .heads
        .checked_mul(shape.t_len)
        .and_then(|n| n.checked_mul(band))
        .ok_or(OpError::Overflow)?;
    Ok(SeqDims {
        dims,
        band,
        q_len,
        kv_len,
        probs_len,
    })
}

/// `sum(a[i] * b[i])`, one accumulator.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `dst += scale * src`.
fn axpy(dst: &mut [f32], src: &[f32], scale: f32) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += scale * s;
    }
}

/// Grouped-query, causal, optionally windowed, scaled dot-product attention.
///
/// `q` is `[t_len, heads * head_dim]`; `k` and `v` are
/// `[t_len, kv_heads * head_dim]`. Returns `(out, probs)` with `out`
/// `[t_len, heads * head_dim]` and `probs` the banded cache described in the
/// module docs, `heads * t_len * band_width(t_len, window)` long, which
/// [`attention_bwd`] needs.
///
/// Values must be finite: a NaN or infinite value in `q`, `k` or `v` gives NaN
/// (garbage in, NaN out).
///
/// # Errors
/// [`OpError::ShapeMismatch`] if `heads`, `kv_heads`, `head_dim`, `t_len` or
/// `window` is zero, `heads` is not a multiple of `kv_heads`, or a slice does
/// not match its shape; [`OpError::Overflow`] if a shape product overflows;
/// [`OpError::Allocation`] if an output cannot be allocated. Everything is
/// checked before anything is allocated.
pub fn attention_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    shape: AttentionShape,
) -> Result<(Vec<f32>, Vec<f32>), OpError> {
    let sd = seq_dims(shape)?;
    if q.len() != sd.q_len || k.len() != sd.kv_len || v.len() != sd.kv_len {
        return Err(OpError::ShapeMismatch);
    }
    let Dims {
        hd,
        kvd,
        group,
        scale,
    } = sd.dims;
    let (t_len, band) = (shape.t_len, sd.band);
    let HeadLayout {
        heads, head_dim, ..
    } = shape.layout;
    let mut out = zeroed_f32(sd.q_len)?;
    let mut probs = zeroed_f32(sd.probs_len)?;
    for h in 0..heads {
        let kvh = h / group;
        for t in 0..t_len {
            let lo = band_lo(t, band);
            let n = t - lo + 1;
            let q_off = t * hd + h * head_dim;
            let query = &q[q_off..q_off + head_dim];
            let base = h * t_len * band + t * band;
            let row = &mut probs[base..base + n];
            for (j, slot) in row.iter_mut().enumerate() {
                let k_off = (lo + j) * kvd + kvh * head_dim;
                *slot = dot(query, &k[k_off..k_off + head_dim]) * scale;
            }
            softmax_in_place(row, 1.0);
            let out_t = &mut out[q_off..q_off + head_dim];
            for (j, &p) in probs[base..base + n].iter().enumerate() {
                let v_off = (lo + j) * kvd + kvh * head_dim;
                axpy(out_t, &v[v_off..v_off + head_dim], p);
            }
        }
    }
    Ok((out, probs))
}

/// Attention for a single query row against an existing key/value cache: the
/// decoding step.
///
/// `q_row` is `[heads * head_dim]` for the new token; `k_cache` and `v_cache`
/// are `[cached_len, kv_heads * head_dim]` and hold every key and value still
/// in the attention window, oldest first, including the new token's own,
/// already rotated. Returns the `[heads * head_dim]` output. No probabilities
/// are returned: nothing backpropagates through decoding.
///
/// # Errors
/// As [`attention_fwd`]; `cached_len` must be at least 1 (the new token's own
/// key is always in the cache).
pub fn attention_step(
    q_row: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    cached_len: usize,
    layout: HeadLayout,
) -> Result<Vec<f32>, OpError> {
    let Dims {
        hd,
        kvd,
        group,
        scale,
    } = layout_dims(layout)?;
    if cached_len == 0 {
        return Err(OpError::ShapeMismatch);
    }
    let cache_floats = cached_len.checked_mul(kvd).ok_or(OpError::Overflow)?;
    if q_row.len() != hd || k_cache.len() != cache_floats || v_cache.len() != cache_floats {
        return Err(OpError::ShapeMismatch);
    }
    let head_dim = layout.head_dim;
    let mut out = zeroed_f32(hd)?;
    let mut scores = zeroed_f32(cached_len)?;
    for h in 0..layout.heads {
        let kvh = h / group;
        let q_h = &q_row[h * head_dim..(h + 1) * head_dim];
        for (s, score) in scores.iter_mut().enumerate() {
            let k_off = s * kvd + kvh * head_dim;
            *score = dot(q_h, &k_cache[k_off..k_off + head_dim]) * scale;
        }
        softmax_in_place(&mut scores, 1.0);
        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        for (s, &p) in scores.iter().enumerate() {
            let v_off = s * kvd + kvh * head_dim;
            axpy(out_h, &v_cache[v_off..v_off + head_dim], p);
        }
    }
    Ok(out)
}

/// The [`AttentionGrad`] of [`attention_fwd`]: `dq` is `[t_len, heads * head_dim]`,
/// `dk` and `dv` are `[t_len, kv_heads * head_dim]`. `probs` is the banded
/// cache `attention_fwd` returned for the same `shape`.
///
/// With grouped-query attention every query head of a group accumulates into
/// the same `dk` and `dv` rows: a shared head's gradient is the sum over the
/// queries that read it.
///
/// # Errors
/// As [`attention_fwd`], with `d_out` and `probs` also checked against `shape`.
pub fn attention_bwd(
    d_out: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    probs: &[f32],
    shape: AttentionShape,
) -> Result<AttentionGrad, OpError> {
    let sd = seq_dims(shape)?;
    if d_out.len() != sd.q_len
        || q.len() != sd.q_len
        || k.len() != sd.kv_len
        || v.len() != sd.kv_len
        || probs.len() != sd.probs_len
    {
        return Err(OpError::ShapeMismatch);
    }
    let Dims {
        hd,
        kvd,
        group,
        scale,
    } = sd.dims;
    let (t_len, band) = (shape.t_len, sd.band);
    let HeadLayout {
        heads, head_dim, ..
    } = shape.layout;
    let mut dq = zeroed_f32(sd.q_len)?;
    let mut dk = zeroed_f32(sd.kv_len)?;
    let mut dv = zeroed_f32(sd.kv_len)?;
    // The gradient with respect to the probabilities is needed only within its
    // own row, so one row of scratch is enough.
    let mut d_probs = zeroed_f32(band)?;
    for h in 0..heads {
        let kvh = h / group;
        for t in 0..t_len {
            let lo = band_lo(t, band);
            let n = t - lo + 1;
            let q_off = t * hd + h * head_dim;
            let d_out_t = &d_out[q_off..q_off + head_dim];
            let base = h * t_len * band + t * band;
            let probs_row = &probs[base..base + n];
            for (j, (&p, dp)) in probs_row.iter().zip(d_probs.iter_mut()).enumerate() {
                let kv_off = (lo + j) * kvd + kvh * head_dim;
                *dp = dot(d_out_t, &v[kv_off..kv_off + head_dim]);
                axpy(&mut dv[kv_off..kv_off + head_dim], d_out_t, p);
            }
            // Softmax backward for this row, then project into dq and dk.
            let weighted: f32 = probs_row.iter().zip(&d_probs).map(|(p, d)| p * d).sum();
            let query = &q[q_off..q_off + head_dim];
            for (j, (&p, &dp)) in probs_row.iter().zip(&d_probs).enumerate() {
                let d_score = p * (dp - weighted) * scale;
                let kv_off = (lo + j) * kvd + kvh * head_dim;
                axpy(
                    &mut dq[q_off..q_off + head_dim],
                    &k[kv_off..kv_off + head_dim],
                    d_score,
                );
                axpy(&mut dk[kv_off..kv_off + head_dim], query, d_score);
            }
        }
    }
    Ok(AttentionGrad { dq, dk, dv })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{assert_close, numerical_grad, seeded_vec};

    fn shape(t_len: usize, window: usize, heads: usize, kv_heads: usize) -> AttentionShape {
        AttentionShape {
            t_len,
            window,
            layout: HeadLayout {
                heads,
                kv_heads,
                head_dim: 4,
            },
        }
    }

    /// Checks dq, dk and dv against numerical gradients.
    fn check_gradients(seed: u64, s: AttentionShape, label: &str) {
        let hd = s.layout.heads * s.layout.head_dim;
        let kvd = s.layout.kv_heads * s.layout.head_dim;
        let q = seeded_vec(seed, s.t_len * hd);
        let k = seeded_vec(seed + 1, s.t_len * kvd);
        let v = seeded_vec(seed + 2, s.t_len * kvd);
        let upstream = seeded_vec(seed + 3, s.t_len * hd);
        let (_, probs) = attention_fwd(&q, &k, &v, s).unwrap();
        let AttentionGrad { dq, dk, dv } = attention_bwd(&upstream, &q, &k, &v, &probs, s).unwrap();
        assert_eq!((dq.len(), dk.len(), dv.len()), (q.len(), k.len(), v.len()));
        let loss_of = |qq: &[f32], kk: &[f32], vv: &[f32]| {
            let (out, _) = attention_fwd(qq, kk, vv, s).unwrap();
            out.iter().zip(&upstream).map(|(a, b)| a * b).sum::<f32>()
        };
        let numeric_q = numerical_grad(&q, |qq| loss_of(qq, &k, &v), 1e-3);
        assert_close(&dq, &numeric_q, 5e-2, &format!("{label} dq"));
        let numeric_k = numerical_grad(&k, |kk| loss_of(&q, kk, &v), 1e-3);
        assert_close(&dk, &numeric_k, 5e-2, &format!("{label} dk"));
        let numeric_v = numerical_grad(&v, |vv| loss_of(&q, &k, vv), 1e-3);
        assert_close(&dv, &numeric_v, 5e-2, &format!("{label} dv"));
    }

    #[test]
    fn gradient_check_full_causal() {
        check_gradients(40, shape(4, 4, 2, 2), "attention");
    }

    #[test]
    fn gradient_check_sliding_window() {
        check_gradients(50, shape(6, 3, 2, 2), "windowed attention");
    }

    #[test]
    fn gradient_check_grouped_query() {
        check_gradients(80, shape(5, 3, 4, 2), "grouped-query attention");
    }

    #[test]
    fn the_banded_cache_is_sized_by_the_window_not_the_context() {
        let (t_len, heads, window) = (64, 2, 8);
        let x = vec![0.05f32; t_len * heads * 4];
        let s = shape(t_len, window, heads, heads);
        let (_, probs) = attention_fwd(&x, &x, &x, s).unwrap();
        assert_eq!(probs.len(), heads * t_len * window);
        // A window at or above the context is full causal attention.
        let (_, full) = attention_fwd(&x, &x, &x, shape(t_len, t_len * 4, heads, heads)).unwrap();
        assert_eq!(full.len(), heads * t_len * t_len);
        assert_eq!(band_width(10, 0), 1);
        assert_eq!(band_width(10, 99), 10);
    }

    #[test]
    fn banded_rows_are_normalized_over_the_window() {
        let (t_len, heads, window) = (16, 2, 5);
        let x: Vec<f32> = (0..t_len * heads * 4)
            .map(|i| (usize_to_f32(i % 7) - 3.0) * 0.3)
            .collect();
        let (_, probs) = attention_fwd(&x, &x, &x, shape(t_len, window, heads, heads)).unwrap();
        for h in 0..heads {
            for t in 0..t_len {
                let n = t - t.saturating_sub(window - 1) + 1;
                let base = h * t_len * window + t * window;
                let row = &probs[base..base + window];
                assert!(
                    (row[..n].iter().sum::<f32>() - 1.0).abs() < 1e-5,
                    "h={h} t={t}"
                );
                assert!(
                    row[n..].iter().all(|&p| p == 0.0),
                    "h={h} t={t} tail not zero"
                );
            }
        }
    }

    #[test]
    fn window_one_attends_only_to_itself() {
        let (t_len, head_dim) = (5, 4);
        let q = seeded_vec(60, t_len * head_dim);
        let k = seeded_vec(61, t_len * head_dim);
        let v = seeded_vec(62, t_len * head_dim);
        let (out, _) = attention_fwd(&q, &k, &v, shape(t_len, 1, 1, 1)).unwrap();
        assert_close(&out, &v, 1e-5, "window 1 attention is V");
    }

    #[test]
    fn a_decode_step_equals_the_last_row_of_the_forward_pass() {
        let (t_len, heads, kv_heads) = (6, 4, 2);
        let s = shape(t_len, t_len, heads, kv_heads);
        let (hd, kvd) = (heads * 4, kv_heads * 4);
        let q = seeded_vec(90, t_len * hd);
        let k = seeded_vec(91, t_len * kvd);
        let v = seeded_vec(92, t_len * kvd);
        let (out, _) = attention_fwd(&q, &k, &v, s).unwrap();
        let step = attention_step(&q[(t_len - 1) * hd..], &k, &v, t_len, s.layout).unwrap();
        assert_close(&step, &out[(t_len - 1) * hd..], 1e-5, "decode step");
    }

    #[test]
    fn bad_shapes_are_errors() {
        fn refused<T: std::fmt::Debug>(r: Result<T, OpError>) {
            assert_eq!(r.unwrap_err(), OpError::ShapeMismatch);
        }
        let s = shape(3, 3, 2, 2);
        let q = vec![0.0; 3 * 8];
        refused(attention_fwd(&q[..23], &q, &q, s));
        refused(attention_fwd(&q, &q[..23], &q, s));
        refused(attention_fwd(&q, &q, &q[..23], s));
        for broken in [
            shape(0, 3, 2, 2),
            shape(3, 0, 2, 2),
            shape(3, 3, 0, 2),
            shape(3, 3, 2, 0),
            shape(3, 3, 3, 2), // heads not a multiple of kv_heads
            AttentionShape {
                layout: HeadLayout {
                    head_dim: 0,
                    ..s.layout
                },
                ..s
            },
        ] {
            refused(attention_fwd(&q, &q, &q, broken));
        }
        let (_, probs) = attention_fwd(&q, &q, &q, s).unwrap();
        refused(attention_bwd(&q[..23], &q, &q, &q, &probs, s));
        refused(attention_bwd(&q, &q[..23], &q, &q, &probs, s));
        refused(attention_bwd(&q, &q, &q[..23], &q, &probs, s));
        refused(attention_bwd(&q, &q, &q, &q[..23], &probs, s));
        refused(attention_bwd(&q, &q, &q, &q, &probs[..probs.len() - 1], s));
        // The decode step: empty cache, wrong query or cache lengths.
        let row = vec![0.0; 8];
        let cache = vec![0.0; 16];
        refused(attention_step(&row, &[], &[], 0, s.layout));
        refused(attention_step(&row[..7], &cache, &cache, 2, s.layout));
        refused(attention_step(&row, &cache[..15], &cache, 2, s.layout));
        refused(attention_step(&row, &cache, &cache[..15], 2, s.layout));
    }

    #[test]
    fn huge_shapes_fail_instead_of_aborting() {
        let big = usize::MAX / 2;
        let none: [f32; 0] = [];
        assert_eq!(
            attention_fwd(&none, &none, &none, shape(big, 4, 4, 2)).unwrap_err(),
            OpError::Overflow
        );
        let layout = HeadLayout {
            heads: 2,
            kv_heads: 2,
            head_dim: big,
        };
        assert_eq!(
            attention_step(&none, &none, &none, 2, layout).unwrap_err(),
            OpError::Overflow
        );
        // The banded cache alone is too large to allocate and its inputs are
        // empty, so the length check refuses it first.
        let huge = 1_usize << 31;
        let s = AttentionShape {
            t_len: huge,
            window: huge,
            layout: HeadLayout {
                heads: 1,
                kv_heads: 1,
                head_dim: 1,
            },
        };
        assert_eq!(
            attention_fwd(&none, &none, &none, s).unwrap_err(),
            OpError::ShapeMismatch
        );
    }
}
