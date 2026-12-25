//! Runs [`hmmly_ml_audio_cuda::check::check_all`] and prints its report.
//! Needs an NVIDIA GPU (Pascal or newer) and the CUDA toolkit; no files,
//! secrets or network.
//!
//! `cargo run --release -p hmmly-ml-audio-cuda --example gpu_check`

use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

fn main() -> ExitCode {
    let report = pollster::block_on(hmmly_ml_audio_cuda::check::check_all(
        &AtomicBool::new(false),
        &mut |line| println!("{line}"),
    ));
    if report.passed() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
