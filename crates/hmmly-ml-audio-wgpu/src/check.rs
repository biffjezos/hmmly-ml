//! The check of the device wgpu would use, against the CPU reference. It
//! reads no files and needs no network; its report holds only the device's
//! name, results and error texts.

use std::sync::atomic::{AtomicBool, Ordering};

use hmmly_compute::ComputeDevice;
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::check::{CaseReport, SPECTRAL, TOLERANCE, compare_spectral};

use crate::SpectralEngine;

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
            && self.cases.len() == 1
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
    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    let engine = SpectralEngine::new(&device).await?;
    let difference = compare_spectral(&engine).await?;
    let passed = difference <= TOLERANCE;
    let verdict = if passed { "PASS" } else { "FAIL" };
    log(&format!(
        "{SPECTRAL}: difference {difference:.2e} {verdict}"
    ));
    report.cases.push(CaseReport {
        name: SPECTRAL,
        matmul: "kernel",
        difference,
        passed,
    });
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
            cases: vec![case.clone()],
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
