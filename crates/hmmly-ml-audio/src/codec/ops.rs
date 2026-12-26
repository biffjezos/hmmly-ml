//! The layers of `EnCodec` and their operations on the CPU. Signals are
//! `[channels, time]`, row-major.

use hmmly_compute_cpu::{MatmulShape, OpError, Transpose, matmul_f32, reserve_f32, zeroed_f32};
use hmmly_ml_ops::sigmoid;

use super::net::Ops;

/// Added to the variance before the square root of a normalisation.
pub const NORM_EPS: f32 = 1e-5;

/// A signal of several channels.
#[derive(Debug, Clone, PartialEq)]
pub struct Signal {
    /// Rows of `data`.
    pub channels: usize,
    /// Columns of `data`.
    pub time: usize,
    /// `[channels, time]`, row-major.
    pub data: Vec<f32>,
}

/// A 1-D convolution followed by one-group normalisation. `weight` is
/// `[out, in, kernel]`.
#[derive(Debug)]
pub struct Conv {
    /// The weights, as the layer says.
    pub weight: Vec<f32>,
    /// One per output channel.
    pub bias: Vec<f32>,
    /// The normalisation after it.
    pub norm: Norm,
    /// Samples per step.
    pub stride: usize,
}

/// A transposed convolution followed by one-group normalisation and the trim
/// of `kernel - stride` samples. `weight` is `[in, out, kernel]`.
#[derive(Debug)]
pub struct Upsample {
    /// The weights, as the layer says.
    pub weight: Vec<f32>,
    /// One per output channel.
    pub bias: Vec<f32>,
    /// The normalisation after it.
    pub norm: Norm,
    /// Samples per step.
    pub stride: usize,
}

/// Normalisation over all channels and times, then a gain and shift per
/// channel.
#[derive(Debug)]
pub struct Norm {
    /// The gain of each channel.
    pub weight: Vec<f32>,
    /// The shift of each channel.
    pub bias: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &mut Signal) {
        #[expect(clippy::cast_precision_loss, reason = "a mean over a signal")]
        let count = x.data.len().max(1) as f32;
        // Summed in f64: a signal has millions of values.
        let mean = x.data.iter().map(|&v| f64::from(v)).sum::<f64>() / f64::from(count);
        let variance = x
            .data
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / f64::from(count);
        #[expect(clippy::cast_possible_truncation, reason = "back to the signal's type")]
        let (mean, inverse) = (
            mean as f32,
            (variance + f64::from(NORM_EPS)).sqrt().recip() as f32,
        );
        for ((row, &gain), &shift) in x
            .data
            .chunks_exact_mut(x.time.max(1))
            .zip(&self.weight)
            .zip(&self.bias)
        {
            for v in row {
                *v = (*v - mean) * inverse * gain + shift;
            }
        }
    }
}

/// The sizes of one convolution's pass, which every device computes alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvShape {
    /// Taps of the kernel.
    pub kernel: usize,
    /// Output steps.
    pub outputs: usize,
    /// Reflected samples in front.
    pub left: usize,
    /// Samples the signal is extended to with zeros before reflecting.
    pub length: usize,
}

impl ConvShape {
    /// The sizes for `weights` values from `inputs` to `channels` channels
    /// over `time` samples; `None` if they do not fit together.
    #[must_use]
    pub fn new(
        weights: usize,
        [inputs, channels]: [usize; 2],
        stride: usize,
        time: usize,
    ) -> Option<Self> {
        let step = channels.checked_mul(inputs).filter(|&n| n > 0)?;
        let kernel = weights / step;
        let total = kernel.checked_sub(stride)?;
        if !weights.is_multiple_of(step) || stride == 0 || time == 0 {
            return None;
        }
        let outputs = time.div_ceil(stride);
        let left = total - total / 2;
        let right = total / 2 + outputs * stride - time;
        Some(Self {
            kernel,
            outputs,
            left,
            length: time.max(left.max(right) + 1),
        })
    }
}

/// The sizes of one transposed convolution's pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpShape {
    /// Taps of the kernel.
    pub kernel: usize,
    /// Output steps before trimming.
    pub full: usize,
    /// Output steps kept.
    pub kept: usize,
    /// Steps trimmed in front.
    pub left: usize,
}

impl UpShape {
    /// The sizes for `weights` values from `inputs` to `channels` channels
    /// over `time` steps; `None` if they do not fit together.
    #[must_use]
    pub fn new(
        weights: usize,
        [inputs, channels]: [usize; 2],
        stride: usize,
        time: usize,
    ) -> Option<Self> {
        let step = channels.checked_mul(inputs).filter(|&n| n > 0)?;
        let kernel = weights / step;
        let trim = kernel.checked_sub(stride)?;
        if !weights.is_multiple_of(step) || stride == 0 || time == 0 {
            return None;
        }
        Some(Self {
            kernel,
            full: (time - 1).checked_mul(stride)?.checked_add(kernel)?,
            kept: time.checked_mul(stride)?,
            left: trim - trim / 2,
        })
    }
}

/// Where the sample at `index` of a signal padded by `left` comes from, with
/// reflection at both ends; `None` is a zero. A signal no longer than the
/// padding is first extended with zeros, as the reference does.
fn reflect(index: usize, left: usize, time: usize, pad: usize) -> Option<usize> {
    let length = time.max(pad + 1);
    let last = length - 1;
    let at = if index < left {
        left - index
    } else {
        let inside = index - left;
        if inside <= last {
            inside
        } else {
            (2 * last).saturating_sub(inside)
        }
    };
    (at < time).then_some(at)
}

impl Conv {
    /// Convolves with reflected padding: one output per `stride` inputs, the
    /// last possibly of fewer, which are padded on the right.
    pub(super) fn apply(&self, x: &Signal) -> Result<Signal, OpError> {
        let channels = self.bias.len();
        let time = x.time;
        let ConvShape {
            kernel,
            outputs,
            left,
            length,
        } = ConvShape::new(self.weight.len(), [x.channels, channels], self.stride, time)
            .filter(|_| x.data.len() == x.channels * time)
            .ok_or(OpError::ShapeMismatch)?;
        // Each column holds the `in * kernel` samples one output step sees.
        let inner = x.channels * kernel;
        let mut columns = zeroed_f32(inner.checked_mul(outputs).ok_or(OpError::Overflow)?)?;
        for (i, row) in columns.chunks_exact_mut(outputs).enumerate() {
            let (channel, tap) = (i / kernel, i % kernel);
            let source = &x.data[channel * time..(channel + 1) * time];
            for (t, value) in row.iter_mut().enumerate() {
                *value = reflect(t * self.stride + tap, left, time, length - 1)
                    .map_or(0.0, |s| source[s]);
            }
        }
        let shape = MatmulShape {
            rows: channels,
            inner,
            cols: outputs,
        };
        let mut out = Signal {
            channels,
            time: outputs,
            data: matmul_f32(&self.weight, Transpose::No, &columns, Transpose::No, shape)?,
        };
        for (row, &bias) in out.data.chunks_exact_mut(outputs).zip(&self.bias) {
            for v in row {
                *v += bias;
            }
        }
        self.norm.apply(&mut out);
        Ok(out)
    }
}

impl Upsample {
    /// The inputs of an upsampling stage of the decoder: twice its outputs.
    #[must_use]
    pub fn inputs(&self) -> usize {
        2 * self.bias.len()
    }

    /// The weights, `[in, out, kernel]`, reordered to `[out * kernel, in]`.
    ///
    /// # Errors
    /// [`OpError`] if the memory for the copy cannot be had.
    pub fn transposed_weight(&self, inputs: usize) -> Result<Vec<f32>, OpError> {
        let outputs = self.bias.len();
        let kernel = self.weight.len() / (outputs * inputs).max(1);
        let mut out = reserve_f32(self.weight.len())?;
        for channel in 0..outputs {
            for tap in 0..kernel {
                out.extend(
                    (0..inputs).map(|i| self.weight[(i * outputs + channel) * kernel + tap]),
                );
            }
        }
        Ok(out)
    }

    /// Lengthens the signal `stride` times.
    pub(super) fn apply(&self, x: &Signal) -> Result<Signal, OpError> {
        let channels = self.bias.len();
        let time = x.time;
        let UpShape {
            kernel,
            full,
            kept,
            left,
        } = UpShape::new(self.weight.len(), [x.channels, channels], self.stride, time)
            .filter(|_| x.data.len() == x.channels * time)
            .ok_or(OpError::ShapeMismatch)?;
        // `[out * kernel, time]` = weight^T x, then added at every stride.
        let shape = MatmulShape {
            rows: channels * kernel,
            inner: x.channels,
            cols: time,
        };
        let transposed = self.transposed_weight(x.channels)?;
        let parts = matmul_f32(&transposed, Transpose::No, &x.data, Transpose::No, shape)?;
        let mut data = zeroed_f32(channels.checked_mul(full).ok_or(OpError::Overflow)?)?;
        for (i, part) in parts.chunks_exact(time).enumerate() {
            let (out, tap) = (i / kernel, i % kernel);
            let row = &mut data[out * full..(out + 1) * full];
            for (t, &v) in part.iter().enumerate() {
                row[t * self.stride + tap] += v;
            }
        }
        for (row, &bias) in data.chunks_exact_mut(full).zip(&self.bias) {
            for v in row {
                *v += bias;
            }
        }
        let mut out = Signal {
            channels,
            time: full,
            data,
        };
        // The reference normalises before it trims.
        self.norm.apply(&mut out);
        let mut data = reserve_f32(channels * kept)?;
        for row in out.data.chunks_exact(full) {
            data.extend_from_slice(&row[left..left + kept]);
        }
        Ok(Signal {
            channels,
            time: kept,
            data,
        })
    }
}

/// One LSTM layer. `input` and `hidden` are `[4 * size, size]`, the gates in
/// the order input, forget, cell, output; `bias` is the sum of both biases.
#[derive(Debug)]
pub struct Lstm {
    /// The gates' weights of the input.
    pub input: Vec<f32>,
    /// The gates' weights of the previous output.
    pub hidden: Vec<f32>,
    /// One per output channel.
    pub bias: Vec<f32>,
}

impl Lstm {
    /// Runs `[channels, time]` through the layer, starting from zero state.
    pub(super) fn apply(&self, x: &Signal) -> Result<Signal, OpError> {
        let (size, time) = (x.channels, x.time);
        let gates = 4 * size;
        let square = gates.checked_mul(size).ok_or(OpError::Overflow)?;
        if self.input.len() != square
            || self.hidden.len() != square
            || self.bias.len() != gates
            || x.data.len() != size * time
        {
            return Err(OpError::ShapeMismatch);
        }
        let shape = MatmulShape {
            rows: gates,
            inner: size,
            cols: time,
        };
        // The input's part of every gate at once: `[gates, time]`.
        let from_input = matmul_f32(&self.input, Transpose::No, &x.data, Transpose::No, shape)?;
        let mut hidden = zeroed_f32(size)?;
        let mut cell = zeroed_f32(size)?;
        let mut sums = zeroed_f32(gates)?;
        // `[size, gates]`: a column per value of the previous output, so that
        // its products with every gate are added side by side, in the order a
        // gate at a time would add them.
        let mut columns = zeroed_f32(square)?;
        for (g, weights) in self.hidden.chunks_exact(size.max(1)).enumerate() {
            for (j, &w) in weights.iter().enumerate() {
                columns[j * gates + g] = w;
            }
        }
        let mut data = zeroed_f32(size * time)?;
        for t in 0..time {
            sums.fill(0.0);
            for (column, &h) in columns.chunks_exact(gates.max(1)).zip(&hidden) {
                for (sum, &w) in sums.iter_mut().zip(column) {
                    *sum += w * h;
                }
            }
            for (g, (sum, &bias)) in sums.iter_mut().zip(&self.bias).enumerate() {
                *sum = from_input[g * time + t] + *sum + bias;
            }
            let (input_gate, rest) = sums.split_at(size);
            let (forget, rest) = rest.split_at(size);
            let (new, output) = rest.split_at(size);
            for i in 0..size {
                cell[i] = sigmoid(forget[i]) * cell[i] + sigmoid(input_gate[i]) * new[i].tanh();
                hidden[i] = sigmoid(output[i]) * cell[i].tanh();
                data[i * time + t] = hidden[i];
            }
        }
        Ok(Signal {
            channels: size,
            time,
            data,
        })
    }
}

/// The CPU reference.
pub(super) struct Cpu;

impl Ops for Cpu {
    type Signal = Signal;
    type Conv = Conv;
    type Upsample = Upsample;
    type Lstm = Lstm;
    type Error = OpError;

    fn conv(&self, layer: &Conv, x: &Signal) -> Result<Signal, OpError> {
        layer.apply(x)
    }

    fn upsample(&self, layer: &Upsample, x: &Signal) -> Result<Signal, OpError> {
        layer.apply(x)
    }

    fn lstm(&self, layer: &Lstm, x: &Signal) -> Result<Signal, OpError> {
        layer.apply(x)
    }

    fn elu(&self, mut x: Signal) -> Result<Signal, OpError> {
        for v in &mut x.data {
            if *v < 0.0 {
                *v = v.exp_m1();
            }
        }
        Ok(x)
    }

    fn add(&self, mut x: Signal, other: &Signal) -> Result<Signal, OpError> {
        if x.channels != other.channels || x.time != other.time {
            return Err(OpError::ShapeMismatch);
        }
        for (a, b) in x.data.iter_mut().zip(&other.data) {
            *a += b;
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_reflects_and_extends_short_signals() {
        // Three samples padded by three on both sides: a zero is appended
        // before reflecting, as in the reference.
        let read = |time| -> Vec<Option<usize>> {
            (0..time + 6).map(|i| reflect(i, 3, time, 3)).collect()
        };
        assert_eq!(
            read(5),
            [3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1].map(Some).to_vec()
        );
        assert_eq!(
            read(3),
            [
                None,
                Some(2),
                Some(1),
                Some(0),
                Some(1),
                Some(2),
                None,
                Some(2),
                Some(1)
            ]
        );
    }

    fn unit_norm() -> Norm {
        Norm {
            weight: vec![1.0],
            bias: vec![0.0],
        }
    }

    fn signal(data: Vec<f32>) -> Signal {
        Signal {
            channels: 1,
            time: data.len(),
            data,
        }
    }

    /// Zero mean and unit variance, as the norm leaves them.
    fn normalised(values: &[f32]) -> Vec<f32> {
        let mean = values.iter().sum::<f32>() / 4.0;
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
        values
            .iter()
            .map(|v| (v - mean) / (variance + NORM_EPS).sqrt())
            .collect()
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        assert!(
            a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5),
            "{a:?} {b:?}"
        );
    }

    #[test]
    fn a_convolution_weights_the_neighbours_and_normalises() {
        let conv = Conv {
            weight: vec![1.0, 0.0, 10.0],
            bias: vec![0.0],
            norm: unit_norm(),
            stride: 1,
        };
        let out = conv.apply(&signal(vec![1.0, 2.0, 3.0, 4.0])).unwrap();
        close(&out.data, &normalised(&[22.0, 31.0, 42.0, 33.0]));
    }

    #[test]
    fn a_strided_convolution_pads_the_last_step() {
        // Kernel 4, stride 2, five samples: three outputs, one sample of
        // padding on the left and two on the right.
        let conv = Conv {
            weight: vec![1.0, 10.0, 100.0, 1000.0],
            bias: vec![0.0],
            norm: unit_norm(),
            stride: 2,
        };
        let out = conv.apply(&signal(vec![1.0, 2.0, 3.0, 4.0, 5.0])).unwrap();
        let raw = [3212.0, 5432.0, 3454.0];
        let mean = raw.iter().sum::<f32>() / 3.0;
        let variance = raw.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 3.0;
        let expected: Vec<f32> = raw
            .iter()
            .map(|v| (v - mean) / (variance + NORM_EPS).sqrt())
            .collect();
        close(&out.data, &expected);
    }

    #[test]
    fn upsampling_adds_at_every_stride_and_trims() {
        let up = Upsample {
            weight: vec![1.0, 2.0, 3.0, 4.0],
            bias: vec![0.0],
            norm: unit_norm(),
            stride: 2,
        };
        let out = up.apply(&signal(vec![1.0, 10.0])).unwrap();
        // Untrimmed: 1 2 13 24 30 40, normalised over all six, then one
        // sample off each end.
        let full = [1.0_f32, 2.0, 13.0, 24.0, 30.0, 40.0];
        let mean = full.iter().sum::<f32>() / 6.0;
        let variance = full.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 6.0;
        let expected: Vec<f32> = full[1..5]
            .iter()
            .map(|v| (v - mean) / (variance + NORM_EPS).sqrt())
            .collect();
        close(&out.data, &expected);
    }

    #[test]
    fn an_lstm_keeps_its_cell_between_steps() {
        // Gates wide open and a constant input: the cell grows by tanh(1).
        let lstm = Lstm {
            input: vec![0.0, 0.0, 1.0, 0.0],
            hidden: vec![0.0; 4],
            bias: vec![100.0, 100.0, 0.0, 100.0],
        };
        let out = lstm.apply(&signal(vec![1.0, 1.0])).unwrap();
        let step = 1.0_f32.tanh();
        close(&out.data, &[step.tanh(), (2.0 * step).tanh()]);
    }
}
