//! Small numeric helpers shared by every module: integer to float conversion
//! without `as` casts, and fallible buffer allocation.

use hmmly_compute_cpu::OpError;

/// An empty vector with room reserved for `len` elements, or
/// [`OpError::Allocation`].
pub(crate) fn reserve(len: usize) -> Result<Vec<f32>, OpError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| OpError::Allocation)?;
    Ok(v)
}

/// A vector of `len` zeros, or [`OpError::Allocation`].
pub(crate) fn zeroed(len: usize) -> Result<Vec<f32>, OpError> {
    let mut v = reserve(len)?;
    v.resize(len, 0.0);
    Ok(v)
}

/// `n` as an `f32`: exact below 2^24, the nearest representable value above
/// that, and `u32::MAX` as an `f32` for anything larger than `u32::MAX`.
#[must_use]
pub(crate) fn usize_to_f32(n: usize) -> f32 {
    let n = u32::try_from(n).unwrap_or(u32::MAX);
    let high = u16::try_from(n >> 16).unwrap_or(u16::MAX);
    let low = u16::try_from(n & 0xFFFF).unwrap_or(u16::MAX);
    f32::from(high) * 65_536.0 + f32::from(low)
}

#[cfg(test)]
mod tests {
    use super::usize_to_f32;

    #[test]
    fn small_values_are_exact() {
        assert!(usize_to_f32(0).abs() < f32::EPSILON);
        assert!((usize_to_f32(1) - 1.0).abs() < f32::EPSILON);
        assert!((usize_to_f32(65_536) - 65_536.0).abs() < f32::EPSILON);
        assert!((usize_to_f32((1 << 24) - 1) - 16_777_215.0).abs() < f32::EPSILON);
    }

    #[test]
    fn a_huge_value_saturates_instead_of_wrapping() {
        let huge = usize_to_f32(usize::MAX);
        assert!(huge > 4.0e9);
    }
}
