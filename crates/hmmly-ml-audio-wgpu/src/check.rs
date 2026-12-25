//! The check of the device wgpu would use, against the CPU reference. It
//! reads no files and needs no network; its report holds only the device's
//! name, results and error texts.

use std::sync::atomic::{AtomicBool, Ordering};

use hmmly_compute::ComputeDevice;
use hmmly_compute_wgpu::{WgpuDevice, detect};
use hmmly_ml_audio::check::{
    CASES, COARSE_TOLERANCE, CODEC, CaseReport, HALVES, REPLICAS, SPECTRAL, TOLERANCE, codec_audio,
    codec_frames, compare_inference, compare_replicas, compare_spectral, compare_training,
    difference, judge, model,
};
use hmmly_ml_audio::codec::{EncodecDecoder, EncodecEncoder, SegmentDecoder};
use hmmly_ml_audio::config::Precision;

use crate::{SpectralEngine, WgpuEncodecDecoder, WgpuEncodecEncoder, WgpuEngine, WgpuTrainer};

/// Every Transformer case's generation and training, the first case's in each
/// half format, `EnCodec`'s encoder and decoder, the Spectral model, and two
/// replicas on one card.
const COMPARISONS: usize = 2 * (CASES.len() + HALVES.len()) + CODEC.len() + 1 + REPLICAS.len();

/// The check of one device.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Report {
    /// The device's name; empty if none could be opened.
    pub name: String,
    /// The interface it is driven through, for example `vulkan`.
    pub api: String,
    /// The comparisons that ran.
    pub cases: Vec<CaseReport>,
    /// The cards there are; with more than one, they are also compared
    /// training together.
    pub cards: usize,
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
            && self.cases.len() == COMPARISONS + if self.cards > 1 { REPLICAS.len() } else { 0 }
            && self.cases.iter().all(|case| case.passed)
    }
}

/// Checks the device [`WgpuDevice::request`] gives first, then training on
/// all cards together, logging each line.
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
    log("half models: weights and moments are stored in 16 bits, the arithmetic is f32");
    let full = CASES.iter().map(|case| {
        let names = (case.name, case.training);
        (case, Precision::Float32, names, TOLERANCE)
    });
    let half = HALVES.iter().map(|&(precision, run, training)| {
        (&CASES[0], precision, (run, training), COARSE_TOLERANCE)
    });
    for (case, precision, (run, train), tolerance) in full.chain(half) {
        for (name, training) in [(run, false), (train, true)] {
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            let model = model(case, precision)?;
            let difference = if training {
                let mut trainer =
                    WgpuTrainer::new(std::slice::from_ref(&device), model.clone(), None).await?;
                compare_training(&mut trainer, model, case).await?
            } else {
                let mut engine = WgpuEngine::new(&device, &model).await?;
                compare_inference(&mut engine, case).await?
            };
            let judged = judge(log, name, "kernel", difference, tolerance);
            report.cases.push(judged);
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    for (name, difference) in CODEC.into_iter().zip(codec(&device).await?) {
        let judged = judge(log, name, "kernel", difference, TOLERANCE);
        report.cases.push(judged);
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    let engine = SpectralEngine::new(&device).await?;
    let difference = compare_spectral(&engine).await?;
    let case = judge(log, SPECTRAL, "kernel", difference, TOLERANCE);
    report.cases.push(case);
    let found = detect().await.devices;
    report.cards = found.len();
    for (precision, name, _) in REPLICAS {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let twice = [WgpuDevice::request(0).await?, WgpuDevice::request(0).await?];
        let difference = replicas(&twice, precision).await?;
        report
            .cases
            .push(judge(log, name, "kernel", difference, TOLERANCE));
    }
    if found.len() < 2 {
        return Ok(());
    }
    for (precision, _, name) in REPLICAS {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let mut cards = Vec::with_capacity(found.len());
        for card in &found {
            cards.push(WgpuDevice::request(card.info.ordinal).await?);
        }
        let difference = replicas(&cards, precision).await?;
        report
            .cases
            .push(judge(log, name, "kernel", difference, TOLERANCE));
    }
    Ok(())
}

/// [`compare_replicas`] on `cards`.
async fn replicas(
    cards: &[WgpuDevice],
    precision: Precision,
) -> Result<f32, Box<dyn std::error::Error>> {
    let model = model(&CASES[0], precision)?;
    let mut trainer = WgpuTrainer::new(cards, model.clone(), None).await?;
    compare_replicas(&mut trainer, model, &CASES[0]).await
}

/// `EnCodec` with made-up weights of the real sizes: the encoder's output and
/// the decoded audio against the CPU's.
async fn codec(device: &WgpuDevice) -> Result<[f32; 2], Box<dyn std::error::Error>> {
    let floor = f32::MIN_POSITIVE;
    let tone = codec_audio()?;
    let encoder = EncodecEncoder::random(1)?;
    let on_device = WgpuEncodecEncoder::new(device, &encoder).await?;
    let reference = encoder.embedding(&tone)?;
    let other = on_device.embedding(&tone).await?;
    let embedding = difference(&reference.data, &other.data, floor);

    let frames = codec_frames();
    let decoder = EncodecDecoder::random(2)?;
    let on_device = WgpuEncodecDecoder::new(device, &decoder).await?;
    let [left, right] = decoder.decode_segment(&frames)?;
    let [other_left, other_right] = on_device.decode_segment(&frames).await?;
    let audio = difference(&left, &other_left, floor).max(difference(&right, &other_right, floor));
    Ok([embedding, audio])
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
