//! The benchmark contract: how a kernel option is measured on a device.
//!
//! A benchmark runs **only on request**, never at startup. Its result is
//! stored once per device and later used to pick a kernel option; the
//! option names and kernels belong to the model plugin or backend crate,
//! this crate only fixes the shape of the question and the answer.
//!
//! A result says which option was measured on which device, for which
//! problem shape, how fast it was (median of the measured runs) and how far
//! its output was from the CPU reference. Nothing here is padded: a number
//! that was not measured is absent.
//!
//! Privacy: a [`BenchResult`] names the device it ran on, so it identifies a
//! machine. It leaves the machine only to the server the user chose, and it
//! is never logged.

use serde::{Deserialize, Serialize};

use crate::{ComputeDevice, ComputeError, DeviceInfo};

/// The most runs one benchmark may measure.
pub const MAX_ITERATIONS: u32 = 10_000;

/// The most dimensions a problem shape may have.
pub const MAX_SHAPE_DIMS: usize = 8;

/// The most bytes an id (benchmark, kernel option or device class) may have.
pub const MAX_ID_BYTES: usize = 64;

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

/// Why a [`BenchConfig`] or [`BenchResult`] was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchError {
    /// The shape is empty, has too many dimensions or a zero dimension.
    BadShape,
    /// The iteration counts are zero or above [`MAX_ITERATIONS`].
    BadIterations,
    /// A number is not finite, or not positive where a positive number is
    /// required (or negative where a non-negative one is).
    BadNumber,
    /// A benchmark id, option id or device class is not a well-formed id
    /// (see [`is_valid_id`]).
    BadId,
}

impl std::fmt::Display for BenchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadShape => write!(f, "bad problem shape"),
            Self::BadIterations => write!(f, "bad iteration count"),
            Self::BadNumber => write!(
                f,
                "a number is not finite, or not positive where a positive number is required"
            ),
            Self::BadId => write!(f, "an id is empty, too long or has a bad character"),
        }
    }
}

impl std::error::Error for BenchError {}

impl From<BenchError> for ComputeError {
    fn from(error: BenchError) -> Self {
        Self::Unsupported(error.to_string())
    }
}

fn valid_shape(shape: &[u64]) -> bool {
    !shape.is_empty() && shape.len() <= MAX_SHAPE_DIMS && shape.iter().all(|&dim| dim > 0)
}

/// What to measure. The meaning of the shape dimensions belongs to the
/// benchmark (for a matrix multiply, `[m, n, k]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchConfig {
    /// The kernel option to measure, by its id; `None` measures the
    /// benchmark's default option.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub option: Option<String>,
    /// The problem shape.
    pub shape: Vec<u64>,
    /// Runs before measuring, to warm caches and clocks.
    pub warmup_iterations: u32,
    /// Measured runs; the result reports their median.
    pub measured_iterations: u32,
}

impl BenchConfig {
    /// Checks the settings. Zero measured runs, a missing or zero shape,
    /// more than [`MAX_ITERATIONS`] runs, or a malformed option id
    /// are refused.
    pub fn validate(&self) -> Result<(), BenchError> {
        if self.option.as_deref().is_some_and(|id| !is_valid_id(id)) {
            return Err(BenchError::BadId);
        }
        if !valid_shape(&self.shape) {
            return Err(BenchError::BadShape);
        }
        if self.measured_iterations == 0
            || self.measured_iterations > MAX_ITERATIONS
            || self.warmup_iterations > MAX_ITERATIONS
        {
            return Err(BenchError::BadIterations);
        }
        Ok(())
    }
}

/// How fast a run was, in the unit that fits the work.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Throughput {
    /// Compute-bound work: billions of floating point operations per second.
    Gflops(f64),
    /// Memory-bound work: gigabytes moved per second.
    GigabytesPerSecond(f64),
}

impl Throughput {
    fn value(self) -> f64 {
        match self {
            Self::Gflops(value) | Self::GigabytesPerSecond(value) => value,
        }
    }
}

/// What one benchmark measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchResult {
    /// The benchmark (its [`Benchmark::id`]).
    pub benchmark: String,
    /// The kernel option that was measured.
    pub option: String,
    /// The device it ran on.
    pub device: DeviceInfo,
    /// The device class, if the backend has one: the string
    /// `GpuClass::name()` returns (for example `pascal`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_class: Option<String>,
    /// The problem shape that was run.
    pub shape: Vec<u64>,
    /// Median time of the measured runs, in milliseconds.
    pub median_ms: f64,
    /// Achieved throughput.
    pub throughput: Throughput,
    /// The largest absolute difference from the CPU reference output, or
    /// `None` if parity was not checked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parity_error: Option<f64>,
}

impl BenchResult {
    /// Checks a result before it is stored or used: a result read from
    /// disk is not trusted. The ids (benchmark, option and, if present,
    /// device class) must satisfy [`is_valid_id`],
    /// the shape must be valid, the median and the throughput positive and
    /// finite, and the parity error finite and not negative.
    pub fn validate(&self) -> Result<(), BenchError> {
        if !is_valid_id(&self.benchmark)
            || !is_valid_id(&self.option)
            || self.gpu_class.as_deref().is_some_and(|id| !is_valid_id(id))
        {
            return Err(BenchError::BadId);
        }
        if !valid_shape(&self.shape) {
            return Err(BenchError::BadShape);
        }
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if !positive(self.median_ms) || !positive(self.throughput.value()) {
            return Err(BenchError::BadNumber);
        }
        if let Some(error) = self.parity_error
            && !(error.is_finite() && error >= 0.0)
        {
            return Err(BenchError::BadNumber);
        }
        Ok(())
    }

    /// Whether the output matched the CPU reference within `tolerance`.
    /// A result whose parity was not checked, or that is not valid, never
    /// qualifies: an option must not be chosen on unverified output.
    #[must_use]
    pub fn within(&self, tolerance: f64) -> bool {
        self.validate().is_ok()
            && tolerance.is_finite()
            && tolerance >= 0.0
            && self.parity_error.is_some_and(|error| error <= tolerance)
    }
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

/// A measurement of one kind of work (matrix multiply, attention, a memory
/// copy) on a device. Implemented next to the kernels it measures; run on
/// request only, never at startup.
pub trait Benchmark: Send + Sync {
    /// A stable id for this benchmark (for example `gemm_f32`).
    fn id(&self) -> &str;

    /// Runs the benchmark on `device`. Implementations validate `config`
    /// first, measure `config.measured_iterations` runs after the warm-up,
    /// check the output against the CPU reference and return a result that
    /// passes [`BenchResult::validate`].
    fn run(
        &self,
        device: &dyn ComputeDevice,
        config: &BenchConfig,
    ) -> Result<BenchResult, ComputeError>;
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::ComputeBackend;

    fn info() -> DeviceInfo {
        DeviceInfo {
            backend: ComputeBackend::Cuda,
            ordinal: 0,
            name: "GTX 1080".to_owned(),
            total_memory_bytes: Some(8_u64 << 30),
        }
    }

    fn result() -> BenchResult {
        BenchResult {
            benchmark: "gemm_f32".to_owned(),
            option: "tile_64x64_4x4".to_owned(),
            device: info(),
            gpu_class: Some("pascal".to_owned()),
            shape: vec![1024, 1024, 1024],
            median_ms: 2.5,
            throughput: Throughput::Gflops(859.0),
            parity_error: Some(1e-5),
        }
    }

    fn config() -> BenchConfig {
        BenchConfig {
            option: None,
            shape: vec![256, 256, 256],
            warmup_iterations: 3,
            measured_iterations: 10,
        }
    }

    #[test]
    fn a_result_round_trips_and_leaves_unmeasured_values_out() {
        let full = result();
        let value = serde_json::to_value(&full).unwrap();
        assert_eq!(value["throughput"], json!({"gflops": 859.0}));
        let back: BenchResult = serde_json::from_value(value).unwrap();
        assert_eq!(back, full);
        let mut bare = result();
        bare.gpu_class = None;
        bare.parity_error = None;
        let value = serde_json::to_value(&bare).unwrap();
        assert!(value.get("gpu_class").is_none() && value.get("parity_error").is_none());
        assert_eq!(serde_json::from_value::<BenchResult>(value).unwrap(), bare);
    }

    #[test]
    fn a_result_that_is_not_sane_is_refused() {
        assert_eq!(result().validate(), Ok(()));
        for (name, change) in [
            (
                "zero median",
                Box::new(|r: &mut BenchResult| r.median_ms = 0.0) as Box<dyn Fn(&mut BenchResult)>,
            ),
            ("negative median", Box::new(|r| r.median_ms = -1.0)),
            ("nan median", Box::new(|r| r.median_ms = f64::NAN)),
            (
                "inf throughput",
                Box::new(|r| r.throughput = Throughput::Gflops(f64::INFINITY)),
            ),
            (
                "zero throughput",
                Box::new(|r| r.throughput = Throughput::GigabytesPerSecond(0.0)),
            ),
            ("negative parity", Box::new(|r| r.parity_error = Some(-1.0))),
            ("nan parity", Box::new(|r| r.parity_error = Some(f64::NAN))),
        ] {
            let mut bad = result();
            change(&mut bad);
            assert_eq!(bad.validate(), Err(BenchError::BadNumber), "{name}");
        }
        for shape in [vec![], vec![4, 0], vec![1; MAX_SHAPE_DIMS + 1]] {
            let mut bad = result();
            bad.shape = shape;
            assert_eq!(bad.validate(), Err(BenchError::BadShape));
        }
    }

    #[test]
    fn ids_read_from_disk_are_bounded() {
        let long = "x".repeat(MAX_ID_BYTES + 1);
        let at_limit = "x".repeat(MAX_ID_BYTES);
        let mut ok = result();
        ok.benchmark.clone_from(&at_limit);
        ok.option.clone_from(&at_limit);
        ok.gpu_class = Some(at_limit.clone());
        assert_eq!(ok.validate(), Ok(()), "the limit itself is allowed");
        for bad_id in [
            String::new(),
            long.clone(),
            "Tile".to_owned(),
            "tile-64".to_owned(),
            "tile 64".to_owned(),
            "caf\u{e9}".to_owned(),
        ] {
            let mut r = result();
            r.benchmark.clone_from(&bad_id);
            assert_eq!(r.validate(), Err(BenchError::BadId), "benchmark");
            let mut r = result();
            r.option.clone_from(&bad_id);
            assert_eq!(r.validate(), Err(BenchError::BadId), "option");
            let mut r = result();
            r.gpu_class = Some(bad_id.clone());
            assert_eq!(r.validate(), Err(BenchError::BadId), "gpu_class");
            let mut c = config();
            c.option = Some(bad_id);
            assert_eq!(c.validate(), Err(BenchError::BadId), "config option");
            assert!(!r.within(1.0), "a bad id never qualifies");
        }
        let mut c = config();
        c.option = Some(at_limit);
        assert_eq!(c.validate(), Ok(()));
    }

    #[test]
    fn the_id_grammar_is_lower_case_ascii_digits_and_underscore() {
        for good in ["a", "gemm_f32", "tile_64x64_4x4_bk8", "_", "0"] {
            assert!(is_valid_id(good), "{good}");
        }
        for bad in [
            "",
            "A",
            "a-b",
            "a b",
            "a.b",
            "caf\u{e9}",
            &"x".repeat(MAX_ID_BYTES + 1),
        ] {
            assert!(!is_valid_id(bad), "{bad}");
        }
        assert!(is_valid_id(&"x".repeat(MAX_ID_BYTES)));
    }

    #[test]
    fn errors_convert_and_say_what_is_true() {
        let error = ComputeError::from(BenchError::BadNumber);
        assert!(matches!(&error, ComputeError::Unsupported(m) if m.contains("positive")));
        assert!(matches!(
            ComputeError::from(BenchError::BadId),
            ComputeError::Unsupported(_)
        ));
    }

    #[test]
    fn an_option_is_only_chosen_on_verified_output() {
        let mut r = result();
        assert!(r.within(1e-4));
        assert!(!r.within(1e-6), "error above the tolerance");
        r.parity_error = None;
        assert!(!r.within(1.0), "parity not checked never qualifies");
        r.parity_error = Some(0.0);
        assert!(r.within(0.0));
        assert!(!r.within(f64::NAN) && !r.within(-1.0));
        r.median_ms = 0.0;
        assert!(!r.within(1.0), "an invalid result never qualifies");
    }

    #[test]
    fn a_config_is_validated() {
        assert_eq!(config().validate(), Ok(()));
        let mut c = config();
        c.measured_iterations = 0;
        assert_eq!(c.validate(), Err(BenchError::BadIterations));
        c.measured_iterations = MAX_ITERATIONS + 1;
        assert_eq!(c.validate(), Err(BenchError::BadIterations));
        c = config();
        c.warmup_iterations = MAX_ITERATIONS + 1;
        assert_eq!(c.validate(), Err(BenchError::BadIterations));
        c = config();
        c.warmup_iterations = 0;
        assert_eq!(c.validate(), Ok(()), "no warm-up is allowed");
        c.shape = vec![];
        assert_eq!(c.validate(), Err(BenchError::BadShape));
        c.shape = vec![8, 0];
        assert_eq!(c.validate(), Err(BenchError::BadShape));
    }

    #[test]
    fn the_median_is_exact_and_refuses_bad_samples() {
        assert_eq!(median_ms(&[3.0]), Some(3.0));
        assert_eq!(median_ms(&[5.0, 1.0, 3.0]), Some(3.0));
        assert_eq!(median_ms(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));
        assert_eq!(median_ms(&[]), None);
        assert_eq!(median_ms(&[1.0, f64::NAN]), None);
        assert_eq!(median_ms(&[1.0, -2.0]), None);
        assert_eq!(median_ms(&[1.0, f64::INFINITY]), None);
    }

    struct Fixed;
    struct NoDevice(DeviceInfo);

    impl ComputeDevice for NoDevice {
        fn info(&self) -> &DeviceInfo {
            &self.0
        }
    }

    impl Benchmark for Fixed {
        fn id(&self) -> &'static str {
            "fixed"
        }

        fn run(
            &self,
            device: &dyn ComputeDevice,
            config: &BenchConfig,
        ) -> Result<BenchResult, ComputeError> {
            config.validate()?;
            let mut out = result();
            out.benchmark = self.id().to_owned();
            out.device = device.info().clone();
            out.shape.clone_from(&config.shape);
            Ok(out)
        }
    }

    #[test]
    fn a_benchmark_runs_through_the_trait_object() {
        let benchmark: Box<dyn Benchmark> = Box::new(Fixed);
        let device = NoDevice(info());
        let out = benchmark.run(&device, &config()).unwrap();
        assert_eq!(out.benchmark, "fixed");
        assert_eq!(out.shape, [256, 256, 256]);
        assert_eq!(out.validate(), Ok(()));
        let mut bad = config();
        bad.shape = vec![];
        assert!(matches!(
            benchmark.run(&device, &bad),
            Err(ComputeError::Unsupported(_))
        ));
    }
}
