//! The check of the device wgpu would use, against the CPU reference. It
//! reads no files and needs no network; its report holds only the device's
//! name, results and error texts.

use std::sync::atomic::{AtomicBool, Ordering};

use hmmly_compute::ComputeDevice;
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::check::{
    CASES, CaseReport, SPECTRAL, TOLERANCE, compare_inference, compare_spectral, judge, model,
};
use hmmly_ml_audio::config::Precision;

use crate::{SpectralEngine, WgpuEngine};

/// Every Transformer case's generation, and the Spectral model.
const COMPARISONS: usize = CASES.len() + 1;

/// The check of one device.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Report {
    /// The device's name; empty if none could be opened.
    pub name: String,
    /// The interface it is driven through, for example `vulkan`.
    pub api: String,
    /// The comparisons that ran.
    pub cases: Vec<CaseReport>,
    /// What stopped the check.
    pub error: Option<String>,
    /// Whether the check was cancelled before it finished.
    pub cancelled: bool,
}

impl Report {
    /// Whether every comparison ran and passed.
    #[must_use]
    pub fn passed(&self) -> bool {
        !self.cancelled
            && self.error.is_none()
            && self.cases.len() == COMPARISONS
            && self.cases.iter().all(|case| case.passed)
    }
}

/// Checks the device [`WgpuDevice::request`] gives, logging each line.
pub async fn check_all(cancel: &AtomicBool, log: &mut dyn FnMut(&str)) -> Report {
    let mut report = Report::default();
    if let Err(error) = check(&mut report, cancel, log).await {
        log(&format!("ERROR: {error}"));
        report.error = Some(error.to_string());
    }
    report.cancelled = cancel.load(Ordering::Relaxed);
    log(if report.cancelled {
        "RESULT: CANCELLED"
    } else if report.passed() {
        "RESULT: PASS"
    } else {
        "RESULT: FAIL"
    });
    report
}

async fn check(
    report: &mut Report,
    cancel: &AtomicBool,
    log: &mut dyn FnMut(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    let device = WgpuDevice::request(0).await?;
    report.name.clone_from(&device.info().name);
    report.api = format!("{:?}", device.adapter_info().backend).to_lowercase();
    log(&format!("device: {} ({})", report.name, report.api));
    for case in &CASES {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let model = model(case, Precision::Float32)?;
        let mut engine = WgpuEngine::new(&device, &model).await?;
        let difference = compare_inference(&mut engine, case).await?;
        let judged = judge(log, case.name, "kernel", difference, TOLERANCE);
        report.cases.push(judged);
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    let engine = SpectralEngine::new(&device).await?;
    let difference = compare_spectral(&engine).await?;
    let case = judge(log, SPECTRAL, "kernel", difference, TOLERANCE);
    report.cases.push(case);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_complete_check_passes() {
        let case = CaseReport {
            name: SPECTRAL,
            matmul: "kernel",
            difference: 0.0,
            passed: true,
        };
        let mut report = Report {
            cases: vec![case.clone(); COMPARISONS],
            ..Report::default()
        };
        assert!(report.passed());
        assert!(!Report::default().passed());
        report.cancelled = true;
        assert!(!report.passed());
        report.cancelled = false;
        report.cases[0].passed = false;
        assert!(!report.passed());
    }
}
