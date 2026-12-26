//! Times the kernels a card runs, on the shapes a model uses.
//!
//! Nothing here runs unless asked to. The caller stores the result and later
//! picks the matrix product's tile with [`Options`](crate::Options), so the
//! measurement is made once per card, not on every start. Every result is
//! checked against the CPU reference of `hmmly-ml-ops`, so a fast wrong
//! kernel is visible as such. Taken over from scriptonait's `llm-cuda`.

use std::time::Instant;

use cudarc::driver::CudaSlice;
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_cuda::{Matmul, Stored, variants_for};
use hmmly_ml_ops::{
    AttentionShape, HeadLayout, attention_bwd, attention_fwd, band_width, linear_fwd,
};

use crate::kernels::Kernels;
use crate::shape::Attention;

/// One dense projection: `rows` inputs of `input` values to `output` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmCase {
    /// Positions.
    pub rows: usize,
    /// Values in.
    pub input: usize,
    /// Values out.
    pub output: usize,
}

/// One causal sliding-window attention over `rows` positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionCase {
    /// Positions.
    pub rows: usize,
    /// Query heads.
    pub heads: usize,
    /// Key and value heads.
    pub kv_heads: usize,
    /// Values of a head.
    pub head_dim: usize,
    /// Positions a query sees.
    pub window: usize,
}

/// One timed kernel on one shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Timing {
    /// `linear_fwd`, `attention_fwd` or `attention_bwd`.
    pub id: &'static str,
    /// The tile, for the matrix product.
    pub variant: Option<&'static str>,
    /// The case in words.
    pub shape: String,
    /// The median time of one launch.
    pub median_ms: f64,
    /// Work per second, in `unit`.
    pub rate: f64,
    /// `GFLOP/s` or `Mrows/s`.
    pub unit: &'static str,
    /// The largest difference from the CPU reference. A tile that is fast and
    /// wrong must not be picked.
    pub max_error: f32,
}

/// Rows of a projection checked against the reference: every tile column, and
/// cheap on the CPU.
const CHECKED_ROWS: usize = 8;
/// Launches per timed run, so a run is long next to the timer's own cost.
const LAUNCHES_PER_RUN: u8 = 5;

fn pattern(count: usize, salt: u32) -> Vec<f32> {
    (0..count)
        .map(|i| {
            #[expect(clippy::cast_possible_truncation, reason = "any bits will do")]
            let mixed = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(salt.wrapping_mul(97));
            let part = u16::try_from((mixed >> 8) % 2001).unwrap_or(0);
            f32::from(part) / 1000.0 - 1.0
        })
        .collect()
}

fn largest_difference(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn failed(error: impl std::fmt::Display) -> ComputeError {
    ComputeError::Launch(error.to_string())
}

fn upload(kernels: &Kernels, values: &[f32]) -> Result<CudaSlice<f32>, ComputeError> {
    kernels.stream.clone_htod(values).map_err(failed)
}

fn zeros(kernels: &Kernels, len: usize) -> Result<CudaSlice<f32>, ComputeError> {
    kernels.stream.alloc_zeros(len).map_err(failed)
}

fn download(kernels: &Kernels, buffer: &CudaSlice<f32>) -> Result<Vec<f32>, ComputeError> {
    kernels.stream.clone_dtoh(buffer).map_err(failed)
}

/// Milliseconds per launch, the median over `runs` timed runs.
fn time_launches(
    kernels: &Kernels,
    runs: usize,
    mut launch: impl FnMut() -> Result<(), ComputeError>,
) -> Result<f64, ComputeError> {
    launch()?; // warm-up
    let mut times = Vec::new();
    for _ in 0..runs.max(1) {
        kernels.stream.synchronize().map_err(failed)?;
        let start = Instant::now();
        for _ in 0..LAUNCHES_PER_RUN {
            launch()?;
        }
        kernels.stream.synchronize().map_err(failed)?;
        times.push(start.elapsed().as_secs_f64() * 1000.0 / f64::from(LAUNCHES_PER_RUN));
    }
    Ok(median(times))
}

#[expect(clippy::cast_precision_loss, reason = "a rate to a few digits")]
fn bench_linear(kernels: &Kernels, case: GemmCase, runs: usize) -> Result<Timing, ComputeError> {
    let GemmCase {
        rows,
        input,
        output,
    } = case;
    let x_host = pattern(rows * input, 1);
    let w_host = pattern(output * input, 2);
    let x = upload(kernels, &x_host)?;
    let w = upload(kernels, &w_host)?;
    let mut y = zeros(kernels, rows * output)?;
    let mut launch = || {
        kernels.matmul(
            &x.as_view(),
            &w.as_view(),
            &mut y.as_view_mut(),
            [rows, input, output],
            Stored::Layer,
        )
    };
    let median_ms = time_launches(kernels, runs, &mut launch)?;
    let checked = CHECKED_ROWS.min(rows);
    let want =
        linear_fwd(&x_host[..checked * input], &w_host, checked, input, output).map_err(failed)?;
    let got = download(kernels, &y)?;
    let flops = 2.0 * (rows * input * output) as f64;
    Ok(Timing {
        id: "linear_fwd",
        variant: Some(kernels.variant()),
        shape: format!("{rows}x{input}x{output}"),
        median_ms,
        rate: flops / 1e9 / (median_ms / 1000.0),
        unit: "GFLOP/s",
        max_error: largest_difference(&got[..checked * output], &want),
    })
}

/// Forward and backward of one attention shape, each against the reference.
#[expect(clippy::cast_precision_loss, reason = "a rate to a few digits")]
fn bench_attention(
    kernels: &Kernels,
    case: AttentionCase,
    runs: usize,
) -> Result<[Timing; 2], ComputeError> {
    let AttentionCase {
        rows,
        heads,
        kv_heads,
        head_dim,
        window,
    } = case;
    let band = band_width(rows, window);
    let shape = Attention {
        rows,
        heads,
        kv_heads,
        head_dim,
        band,
    };
    let q_host = pattern(rows * heads * head_dim, 3);
    let k_host = pattern(rows * kv_heads * head_dim, 4);
    let v_host = pattern(rows * kv_heads * head_dim, 5);
    let d_out_host = pattern(rows * heads * head_dim, 6);
    let q = upload(kernels, &q_host)?;
    let k = upload(kernels, &k_host)?;
    let v = upload(kernels, &v_host)?;
    let d_out = upload(kernels, &d_out_host)?;
    let mut out = zeros(kernels, q_host.len())?;
    let mut table = zeros(kernels, heads * rows * band)?;
    let mut per_row = zeros(kernels, heads * rows)?;
    let mut dq = zeros(kernels, q_host.len())?;
    let mut dk = zeros(kernels, k_host.len())?;
    let mut dv = zeros(kernels, v_host.len())?;

    let forward_ms = time_launches(kernels, runs, || {
        kernels.attention([&q, &k, &v], &mut out, &mut table, shape)
    })?;
    let backward_ms = time_launches(kernels, runs, || {
        kernels.attention_backward(
            [&d_out, &q, &k, &v, &table],
            [&mut dq, &mut dk, &mut dv],
            &mut per_row,
            shape,
        )
    })?;

    let reference = AttentionShape {
        t_len: rows,
        window,
        layout: HeadLayout {
            heads,
            kv_heads,
            head_dim,
        },
    };
    let (want, weights) = attention_fwd(&q_host, &k_host, &v_host, reference).map_err(failed)?;
    let forward_error = largest_difference(&download(kernels, &out)?, &want);
    let gradients = attention_bwd(&d_out_host, &q_host, &k_host, &v_host, &weights, reference)
        .map_err(failed)?;
    let backward_error = largest_difference(&download(kernels, &dq)?, &gradients.dq)
        .max(largest_difference(&download(kernels, &dk)?, &gradients.dk))
        .max(largest_difference(&download(kernels, &dv)?, &gradients.dv));

    let words = format!("t{rows} h{heads}/{kv_heads} d{head_dim} w{window}");
    let timing = |id, median_ms: f64, max_error| Timing {
        id,
        variant: None,
        shape: words.clone(),
        median_ms,
        rate: (rows * heads) as f64 / 1e6 / (median_ms / 1000.0),
        unit: "Mrows/s",
        max_error,
    };
    Ok([
        timing("attention_fwd", forward_ms, forward_error),
        timing("attention_bwd", backward_ms, backward_error),
    ])
}

/// Every tile of this card's class on each projection, and attention on each
/// attention case, `runs` timed runs each. `progress` is told how many
/// measurements are done of how many, and what comes next.
///
/// # Errors
/// [`ComputeError`] for a card that cannot run a case.
pub fn bench_device(
    runtime: &CudaRuntime,
    gemm: &[GemmCase],
    attention: &[AttentionCase],
    runs: usize,
    progress: &mut dyn FnMut(usize, usize, &str),
) -> Result<Vec<Timing>, ComputeError> {
    let tiles = variants_for(runtime.class()?);
    let total = tiles.len() * gemm.len() + attention.len();
    let mut done = 0;
    let mut out = Vec::new();
    for tile in tiles {
        let kernels = Kernels::new(runtime, Matmul::Kernel, Some(tile))?;
        for &case in gemm {
            let GemmCase {
                rows,
                input,
                output,
            } = case;
            progress(
                done,
                total,
                &format!("linear_fwd {tile} {rows}x{input}x{output}"),
            );
            out.push(bench_linear(&kernels, case, runs)?);
            done += 1;
        }
    }
    let kernels = Kernels::new(runtime, Matmul::Kernel, None)?;
    for &case in attention {
        let AttentionCase {
            rows,
            heads,
            kv_heads,
            head_dim,
            ..
        } = case;
        let words = format!("attention t{rows} h{heads}/{kv_heads} d{head_dim}");
        progress(done, total, &words);
        out.extend(bench_attention(&kernels, case, runs)?);
        done += 1;
    }
    progress(total, total, "");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_difference_check_sees_a_wrong_result() {
        assert!(largest_difference(&[1.0, 2.0], &[1.0, 2.0]) <= 0.0);
        assert!(largest_difference(&[1.0, 2.5], &[1.0, 2.0]) > 0.4);
        assert!((median(vec![3.0, 1.0, 2.0]) - 2.0).abs() < 1e-12);
    }

    #[test]
    #[ignore = "requires an NVIDIA card, its driver and NVRTC"]
    fn every_kernel_matches_the_reference() {
        let runtime = CudaRuntime::new(0).unwrap();
        let gemm = [GemmCase {
            rows: 256,
            input: 128,
            output: 192,
        }];
        let attention = [AttentionCase {
            rows: 64,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            window: 32,
        }];
        for timing in bench_device(&runtime, &gemm, &attention, 1, &mut |_, _, _| {}).unwrap() {
            assert!(timing.max_error < 1e-2, "{timing:?}");
        }
    }
}
