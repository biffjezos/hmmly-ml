//! The formats weights and optimizer state are stored in. Values are computed
//! as `f32` and rounded to the stored format.

use half::{bf16, f16};
pub use hmmly_compute::DType;

use crate::PseudoRandom;

/// The bytes of one value.
#[must_use]
pub fn size(dtype: DType) -> usize {
    match dtype {
        DType::F32 => 4,
        DType::F16 | DType::Bf16 => 2,
    }
}

/// The format's name in a `safetensors` header.
#[must_use]
pub fn safetensors_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::Bf16 => "BF16",
    }
}

/// Appends `value`, rounded to nearest, in little-endian order.
pub fn encode(dtype: DType, value: f32, out: &mut Vec<u8>) {
    match dtype {
        DType::F32 => out.extend(value.to_le_bytes()),
        DType::F16 => out.extend(f16::from_f32(value).to_le_bytes()),
        DType::Bf16 => out.extend(bf16::from_f32(value).to_le_bytes()),
    }
}

/// The value of the first [`size`] bytes of `bytes`.
///
/// # Panics
/// If `bytes` is shorter than that.
#[must_use]
pub fn decode(dtype: DType, bytes: &[u8]) -> f32 {
    match dtype {
        DType::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        DType::F16 => f16::from_le_bytes([bytes[0], bytes[1]]).to_f32(),
        DType::Bf16 => bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32(),
    }
}

/// The bits of `values` in a 16-bit format, rounded to nearest.
///
/// # Panics
/// If `dtype` is [`DType::F32`].
#[must_use]
pub fn to_bits16(dtype: DType, values: &[f32]) -> Vec<u16> {
    match dtype {
        DType::F32 => panic!("f32 is no 16-bit format"),
        DType::F16 => values.iter().map(|&v| f16::from_f32(v).to_bits()).collect(),
        DType::Bf16 => values
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect(),
    }
}

/// The values of 16-bit floats.
///
/// # Panics
/// If `dtype` is [`DType::F32`].
#[must_use]
pub fn from_bits16(dtype: DType, bits: &[u16]) -> Vec<f32> {
    match dtype {
        DType::F32 => panic!("f32 is no 16-bit format"),
        DType::F16 => bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect(),
        DType::Bf16 => bits.iter().map(|&b| bf16::from_bits(b).to_f32()).collect(),
    }
}

/// `value` rounded to nearest, as stored.
#[must_use]
pub fn round(dtype: DType, value: f32) -> f32 {
    match dtype {
        DType::F32 => value,
        DType::F16 => f16::from_f32(value).to_f32(),
        DType::Bf16 => bf16::from_f32(value).to_f32(),
    }
}

/// `value` rounded to one of its two neighbours, the farther from zero with
/// the probability that keeps the expected result `value`: `unit` is uniform
/// in `[0, 1)`. Steps smaller than half a unit in the last place then still
/// move a stored weight, as often as their size says.
#[must_use]
pub fn round_stochastic(dtype: DType, value: f32, unit: f32) -> f32 {
    let (bits, widen): (u16, fn(u16) -> f32) = match dtype {
        DType::F32 => return value,
        DType::F16 => (f16::from_f32(value).to_bits(), |b| {
            f16::from_bits(b).to_f32()
        }),
        DType::Bf16 => (bf16::from_f32(value).to_bits(), |b| {
            bf16::from_bits(b).to_f32()
        }),
    };
    let nearest = widen(bits);
    #[expect(clippy::float_cmp, reason = "a value the format holds exactly")]
    if !value.is_finite() || nearest == value {
        return nearest;
    }
    // The neighbour towards zero: the bits are sign and magnitude.
    let bits = bits - u16::from(nearest.abs() > value.abs());
    let (near, far) = (widen(bits), widen(bits + 1));
    if far.is_finite() && unit < (value - near).abs() / (far - near).abs() {
        far
    } else {
        near
    }
}

/// The uniform number for value `index` of array `array` at optimizer step
/// `step`: the same on every device, with no generator state to save.
#[must_use]
pub fn unit(step: u64, array: u32, index: usize) -> f32 {
    let seed = (step << 32) ^ (u64::from(array) << 29) ^ index as u64;
    PseudoRandom::seed_from_u64(seed).next_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stochastic_rounding_gives_neighbours_and_keeps_the_mean() {
        for dtype in [DType::F16, DType::Bf16] {
            for value in [0.02_f32, -0.02, 1.0 + 1e-4, -3e-6] {
                let rounded: Vec<f32> = (0..20_000)
                    .map(|i| round_stochastic(dtype, value, unit(1, 0, i)))
                    .collect();
                #[expect(clippy::cast_precision_loss, reason = "a count of 20000")]
                let mean = rounded.iter().sum::<f32>() / rounded.len() as f32;
                assert!(
                    (mean - value).abs() <= value.abs() * 2e-4,
                    "{dtype:?} {value} {mean}"
                );
                assert!(rounded.iter().all(|&r| {
                    round(dtype, r).to_bits() == r.to_bits()
                        && (r - value).abs() <= value.abs() * 0.03
                }));
            }
        }
        assert_eq!(
            round_stochastic(DType::F16, 0.5, 0.0).to_bits(),
            0.5_f32.to_bits()
        );
    }

    #[test]
    fn sixteen_bit_values_come_back_from_their_bits() {
        for dtype in [DType::F16, DType::Bf16] {
            let values = [0.1_f32, -2.5, 0.0];
            let back = from_bits16(dtype, &to_bits16(dtype, &values));
            assert_eq!(back, values.map(|v| round(dtype, v)));
        }
    }

    #[test]
    fn values_come_back_from_their_bytes() {
        for dtype in [DType::F32, DType::F16, DType::Bf16] {
            let mut bytes = Vec::new();
            encode(dtype, 0.1, &mut bytes);
            assert_eq!(bytes.len(), size(dtype));
            assert_eq!(decode(dtype, &bytes).to_bits(), round(dtype, 0.1).to_bits());
        }
    }
}
