//! Runs [`hmmly_ml_audio_cuda::check::check_all`] and prints its report.
//! Needs an NVIDIA GPU (Pascal or newer) and the CUDA toolkit; no files,
//! secrets or network.
//!
//! `cargo run --release -p hmmly-ml-audio-cuda --example gpu_check`

use std::process::ExitCode;

fn main() -> ExitCode {
    if hmmly_ml_audio_cuda::check::check_all(&mut |line| println!("{line}")) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
