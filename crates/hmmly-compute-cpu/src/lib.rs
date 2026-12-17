//! Explicit CPU backend.
//!
//! CPU is never selected silently: a caller must construct a [`CpuDevice`]
//! deliberately. It is the reference that GPU kernels are checked against and
//! the device for user-chosen CPU inference.

use hmmly_compute::{ComputeBackend, ComputeDevice, DType, DeviceInfo};

/// Errors from the reference operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpError {
    /// A slice length does not match the given shape.
    ShapeMismatch,
    /// A shape product overflows `usize`.
    Overflow,
    /// The output buffer could not be allocated.
    Allocation,
}

impl std::fmt::Display for OpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ShapeMismatch => write!(f, "slice length does not match shape"),
            Self::Overflow => write!(f, "shape product overflows"),
            Self::Allocation => write!(f, "output buffer allocation failed"),
        }
    }
}

impl std::error::Error for OpError {}

/// The CPU as an explicitly chosen compute device.
#[derive(Debug, Clone)]
pub struct CpuDevice {
    info: DeviceInfo,
}

impl CpuDevice {
    /// Create the CPU device. Memory is reported as unknown, so a runtime
    /// requirement with a minimum memory cannot be satisfied by this device.
    #[must_use]
    pub fn new() -> Self {
        Self {
            info: DeviceInfo {
                backend: ComputeBackend::Cpu,
                ordinal: 0,
                name: "cpu".to_string(),
                total_memory_bytes: None,
            },
        }
    }
}

impl Default for CpuDevice {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputeDevice for CpuDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn dtypes(&self) -> &[DType] {
        &[DType::F32]
    }
}

/// Reference row-major matrix product: `lhs` is `rows x inner`, `rhs` is
/// `inner x cols`, the result is `rows x cols`.
///
/// # Errors
/// [`OpError::ShapeMismatch`] if a slice does not match its shape;
/// [`OpError::Overflow`] if a shape product overflows;
/// [`OpError::Allocation`] if the output buffer cannot be allocated.
pub fn matmul_f32(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Result<Vec<f32>, OpError> {
    let lhs_len = rows.checked_mul(inner).ok_or(OpError::Overflow)?;
    let rhs_len = inner.checked_mul(cols).ok_or(OpError::Overflow)?;
    let out_len = rows.checked_mul(cols).ok_or(OpError::Overflow)?;
    if lhs.len() != lhs_len || rhs.len() != rhs_len {
        return Err(OpError::ShapeMismatch);
    }
    let mut out: Vec<f32> = Vec::new();
    out.try_reserve_exact(out_len)
        .map_err(|_| OpError::Allocation)?;
    out.resize(out_len, 0.0);
    for row in 0..rows {
        for k in 0..inner {
            let value = lhs[row * inner + k];
            for col in 0..cols {
                out[row * cols + col] += value * rhs[k * cols + col];
            }
        }
    }
    Ok(out)
}

/// Reference element-wise addition.
///
/// # Errors
/// [`OpError::ShapeMismatch`] if the slices differ in length.
pub fn add_f32(lhs: &[f32], rhs: &[f32]) -> Result<Vec<f32>, OpError> {
    if lhs.len() != rhs.len() {
        return Err(OpError::ShapeMismatch);
    }
    Ok(lhs.iter().zip(rhs).map(|(x, y)| x + y).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_is_explicit_cpu_with_f32() {
        let d = CpuDevice::new();
        assert_eq!(d.info().backend, ComputeBackend::Cpu);
        assert_eq!(d.dtypes(), &[DType::F32]);
        assert!(d.info().total_memory_bytes.is_none());
    }

    #[test]
    fn matmul_known_result() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]; // 3x2
        assert_eq!(
            matmul_f32(&a, &b, 2, 3, 2).unwrap(),
            vec![58.0, 64.0, 139.0, 154.0]
        );
    }

    #[test]
    fn matmul_rejects_bad_shapes_and_overflow() {
        assert_eq!(
            matmul_f32(&[1.0], &[1.0, 2.0], 1, 1, 1),
            Err(OpError::ShapeMismatch)
        );
        assert_eq!(
            matmul_f32(&[], &[], usize::MAX, 2, 1),
            Err(OpError::Overflow)
        );
    }

    #[test]
    fn matmul_huge_empty_product_fails_instead_of_aborting() {
        // inner = 0: both inputs are empty, so the shape checks pass, but the
        // output would be 2^62 elements.
        let huge = 1_usize << 31;
        assert_eq!(
            matmul_f32(&[], &[], huge, 0, huge),
            Err(OpError::Allocation)
        );
    }

    #[test]
    fn add_checks_length() {
        assert_eq!(add_f32(&[1.0, 2.0], &[3.0, 4.0]).unwrap(), vec![4.0, 6.0]);
        assert_eq!(add_f32(&[1.0], &[]), Err(OpError::ShapeMismatch));
    }
}
