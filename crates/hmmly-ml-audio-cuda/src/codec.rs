//! `EnCodec` on a CUDA device: the CPU reference's network, run layer by
//! layer by kernels. Looking up the codebooks and quantising stay on the host
//! and are the CPU's own code.

use std::sync::atomic::AtomicBool;

use cudarc::driver::CudaSlice;
use hmmly_audio::Planar;
use hmmly_compute::ComputeError;
use hmmly_compute_cuda::CudaRuntime;
use hmmly_ml_audio::codec::{
    CodecError, Conv, DecoderNet, EncodecDecoder, EncodecEncoder, EncoderNet, Lstm, NORM_EPS, Norm,
    Ops, Signal, Upsample, channels, join,
};
use hmmly_ml_audio::model::Frame;
use thiserror::Error;

use crate::Matmul;
use crate::codec_kernels::CodecKernels;
use crate::kernels::{Kernels, Stored};

/// Why `EnCodec` failed on the device.
#[derive(Debug, Error)]
pub enum CudaCodecError {
    /// The input or output was refused, as on the CPU.
    #[error(transparent)]
    Codec(#[from] CodecError),
    /// The device failed. Nothing falls back to the CPU.
    #[error(transparent)]
    Device(#[from] ComputeError),
}

/// A signal on the device.
struct DeviceSignal {
    channels: usize,
    time: usize,
    data: CudaSlice<f32>,
}

/// A layer's normalisation.
struct DeviceNorm {
    gain: CudaSlice<f32>,
    shift: CudaSlice<f32>,
}

struct DeviceConv {
    /// `[out, in * kernel]`.
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    norm: DeviceNorm,
    outputs: usize,
    stride: usize,
}

struct DeviceUpsample {
    /// `[out * kernel, in]`.
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    norm: DeviceNorm,
    outputs: usize,
    kernel: usize,
    stride: usize,
}

struct DeviceLstm {
    input: CudaSlice<f32>,
    hidden: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

/// The kernels and the device they run on.
struct Device<'a> {
    runtime: &'a CudaRuntime,
    kernels: Kernels,
    codec: CodecKernels,
}

/// Why the layers of loaded weights could not have these sizes.
fn shape(why: &str) -> ComputeError {
    ComputeError::Unsupported(format!("EnCodec layer refused: {why}"))
}

fn times(a: usize, b: usize) -> Result<usize, ComputeError> {
    a.checked_mul(b)
        .filter(|&n| n > 0)
        .ok_or_else(|| shape("an empty or too large signal"))
}

impl<'a> Device<'a> {
    fn new(runtime: &'a CudaRuntime, matmul: Matmul) -> Result<Self, ComputeError> {
        Ok(Self {
            runtime,
            kernels: Kernels::with_matmul(runtime, matmul)?,
            codec: CodecKernels::load(runtime)?,
        })
    }

    fn upload(&self, x: &Signal) -> Result<DeviceSignal, ComputeError> {
        Ok(DeviceSignal {
            channels: x.channels,
            time: x.time,
            data: self.runtime.upload(&x.data)?,
        })
    }

    fn download(&self, x: &DeviceSignal) -> Result<Signal, ComputeError> {
        Ok(Signal {
            channels: x.channels,
            time: x.time,
            data: self.runtime.read(&x.data.as_view())?,
        })
    }

    fn norm(&self, norm: &Norm) -> Result<DeviceNorm, ComputeError> {
        Ok(DeviceNorm {
            gain: self.runtime.upload(&norm.weight)?,
            shift: self.runtime.upload(&norm.bias)?,
        })
    }

    fn convolution(&self, layer: &Conv) -> Result<DeviceConv, ComputeError> {
        Ok(DeviceConv {
            weight: self.runtime.upload(&layer.weight)?,
            bias: self.runtime.upload(&layer.bias)?,
            norm: self.norm(&layer.norm)?,
            outputs: layer.bias.len(),
            stride: layer.stride,
        })
    }

    /// The weights `[in, out, kernel]` reordered to `[out * kernel, in]`.
    fn transposed(&self, layer: &Upsample, inputs: usize) -> Result<DeviceUpsample, ComputeError> {
        let outputs = layer.bias.len();
        let step = times(outputs, inputs)?;
        if !layer.weight.len().is_multiple_of(step) {
            return Err(shape("weight size"));
        }
        let kernel = layer.weight.len() / step;
        let mut weight = Vec::with_capacity(layer.weight.len());
        for out in 0..outputs {
            for tap in 0..kernel {
                weight
                    .extend((0..inputs).map(|i| layer.weight[(i * outputs + out) * kernel + tap]));
            }
        }
        Ok(DeviceUpsample {
            weight: self.runtime.upload(&weight)?,
            bias: self.runtime.upload(&layer.bias)?,
            norm: self.norm(&layer.norm)?,
            outputs,
            kernel,
            stride: layer.stride,
        })
    }

    fn lstm_layer(&self, layer: &Lstm) -> Result<DeviceLstm, ComputeError> {
        Ok(DeviceLstm {
            input: self.runtime.upload(&layer.input)?,
            hidden: self.runtime.upload(&layer.hidden)?,
            bias: self.runtime.upload(&layer.bias)?,
        })
    }

    /// One-group normalisation in place; the sums are taken in double
    /// precision, as on the CPU.
    fn normalise(&self, x: &mut DeviceSignal, norm: &DeviceNorm) -> Result<(), ComputeError> {
        let stream = self.runtime.default_stream();
        let failed = |e: cudarc::driver::DriverError| ComputeError::Launch(e.to_string());
        let len = times(x.channels, x.time)?;
        let mut sums = stream
            .alloc_zeros::<f64>(2 * CodecKernels::stretches(len))
            .map_err(failed)?;
        self.codec.moments(&x.data.as_view(), &mut sums)?;
        let sums = stream.clone_dtoh(&sums).map_err(failed)?;
        let (mut sum, mut squares) = (0.0, 0.0);
        for pair in sums.chunks_exact(2) {
            sum += pair[0];
            squares += pair[1];
        }
        #[expect(clippy::cast_precision_loss, reason = "a mean over a signal")]
        let count = len as f64;
        let mean = sum / count;
        let variance = (squares / count - mean * mean).max(0.0);
        #[expect(clippy::cast_possible_truncation, reason = "back to the signal's type")]
        let moments = [
            mean as f32,
            (variance + f64::from(NORM_EPS)).sqrt().recip() as f32,
        ];
        self.codec.group_norm(
            &mut x.data.as_view_mut(),
            [&norm.gain.as_view(), &norm.shift.as_view()],
            [x.channels, x.time],
            moments,
        )
    }
}

impl Ops for Device<'_> {
    type Signal = DeviceSignal;
    type Conv = DeviceConv;
    type Upsample = DeviceUpsample;
    type Lstm = DeviceLstm;
    type Error = ComputeError;

    fn conv(&self, layer: &DeviceConv, x: &DeviceSignal) -> Result<DeviceSignal, ComputeError> {
        let step = times(layer.outputs, x.channels)?;
        if !layer.weight.len().is_multiple_of(step) {
            return Err(shape("weight size"));
        }
        let kernel = layer.weight.len() / step;
        let total = kernel
            .checked_sub(layer.stride)
            .filter(|_| layer.stride > 0)
            .ok_or_else(|| shape("stride"))?;
        let outputs = x.time.div_ceil(layer.stride);
        let left = total - total / 2;
        let right = total / 2 + outputs * layer.stride - x.time;
        let length = x.time.max(left.max(right) + 1);
        let inner = times(x.channels, kernel)?;
        let mut columns = self.runtime.zeros(times(inner, outputs)?)?;
        self.codec.gather(
            &x.data.as_view(),
            &mut columns.as_view_mut(),
            [x.channels, kernel, x.time, outputs],
            [layer.stride, left, length],
        )?;
        let mut out = DeviceSignal {
            channels: layer.outputs,
            time: outputs,
            data: self.runtime.zeros(times(layer.outputs, outputs)?)?,
        };
        self.kernels.matmul(
            &layer.weight.as_view(),
            &columns.as_view(),
            &mut out.data.as_view_mut(),
            [layer.outputs, inner, outputs],
            Stored::Plain,
        )?;
        self.codec.add_rows(
            &mut out.data.as_view_mut(),
            &layer.bias.as_view(),
            out.channels,
            out.time,
        )?;
        self.normalise(&mut out, &layer.norm)?;
        Ok(out)
    }

    fn upsample(
        &self,
        layer: &DeviceUpsample,
        x: &DeviceSignal,
    ) -> Result<DeviceSignal, ComputeError> {
        let rows = times(layer.outputs, layer.kernel)?;
        let trim = layer
            .kernel
            .checked_sub(layer.stride)
            .ok_or_else(|| shape("stride"))?;
        let full = times(x.time.saturating_sub(1), layer.stride).unwrap_or(0) + layer.kernel;
        let mut parts = self.runtime.zeros(times(rows, x.time)?)?;
        self.kernels.matmul(
            &layer.weight.as_view(),
            &x.data.as_view(),
            &mut parts.as_view_mut(),
            [rows, x.channels, x.time],
            Stored::Plain,
        )?;
        let mut whole = DeviceSignal {
            channels: layer.outputs,
            time: full,
            data: self.runtime.zeros(times(layer.outputs, full)?)?,
        };
        self.codec.overlap(
            &parts.as_view(),
            &layer.bias.as_view(),
            &mut whole.data.as_view_mut(),
            [layer.outputs, layer.kernel, x.time, layer.stride, full],
        )?;
        // The reference normalises before it trims.
        self.normalise(&mut whole, &layer.norm)?;
        let kept = times(x.time, layer.stride)?;
        let mut out = DeviceSignal {
            channels: layer.outputs,
            time: kept,
            data: self.runtime.zeros(times(layer.outputs, kept)?)?,
        };
        self.codec.trim(
            &whole.data.as_view(),
            &mut out.data.as_view_mut(),
            [layer.outputs, full, kept, trim - trim / 2],
        )?;
        Ok(out)
    }

    fn lstm(&self, layer: &DeviceLstm, x: &DeviceSignal) -> Result<DeviceSignal, ComputeError> {
        let (size, time) = (x.channels, x.time);
        let gates = times(4, size)?;
        let len = times(gates, time)?;
        let mut from_input = self.runtime.zeros(len)?;
        self.kernels.matmul(
            &layer.input.as_view(),
            &x.data.as_view(),
            &mut from_input.as_view_mut(),
            [gates, size, time],
            Stored::Plain,
        )?;
        let mut cell = self.runtime.zeros(size)?;
        let mut data = self.runtime.zeros(times(size, time)?)?;
        for t in 0..time {
            self.codec.lstm_step(
                [
                    &from_input.as_view(),
                    &layer.hidden.as_view(),
                    &layer.bias.as_view(),
                ],
                &mut cell.as_view_mut(),
                &mut data.as_view_mut(),
                [size, time, t],
            )?;
        }
        Ok(DeviceSignal {
            channels: size,
            time,
            data,
        })
    }

    fn elu(&self, mut x: DeviceSignal) -> Result<DeviceSignal, ComputeError> {
        self.codec.elu(&mut x.data.as_view_mut())?;
        Ok(x)
    }

    fn add(&self, mut x: DeviceSignal, other: &DeviceSignal) -> Result<DeviceSignal, ComputeError> {
        if x.channels != other.channels || x.time != other.time {
            return Err(shape("sum of different sizes"));
        }
        let len = x.data.len();
        self.kernels
            .add(&mut x.data.as_view_mut(), &other.data.as_view(), len)?;
        Ok(x)
    }
}

/// The encoder on a CUDA device.
pub struct CudaEncodecEncoder<'a> {
    host: &'a EncodecEncoder,
    device: Device<'a>,
    net: EncoderNet<DeviceConv, DeviceLstm>,
}

impl<'a> CudaEncodecEncoder<'a> {
    /// Puts `encoder` on the device of `runtime`.
    ///
    /// # Errors
    /// [`CudaCodecError::Device`] if the device is older than Pascal, lacks
    /// the memory or cannot compile the kernels.
    pub fn new(
        runtime: &'a CudaRuntime,
        encoder: &'a EncodecEncoder,
    ) -> Result<Self, CudaCodecError> {
        Self::with_matmul(runtime, encoder, Matmul::Kernel)
    }

    /// [`Self::new`] with the matrix products computed as `matmul` says.
    ///
    /// # Errors
    /// As [`Self::new`], and if the card or the machine lacks that choice.
    pub fn with_matmul(
        runtime: &'a CudaRuntime,
        encoder: &'a EncodecEncoder,
        matmul: Matmul,
    ) -> Result<Self, CudaCodecError> {
        let device = Device::new(runtime, matmul)?;
        let net = encoder.net().try_map(
            |layer| device.convolution(layer),
            |layer| device.lstm_layer(layer),
        )?;
        Ok(Self {
            host: encoder,
            device,
            net,
        })
    }

    /// As [`EncodecEncoder::encode_segment`].
    ///
    /// # Errors
    /// [`CudaCodecError`].
    pub async fn encode_segment(&self, audio: &Planar) -> Result<Vec<Frame>, CudaCodecError> {
        Ok(self.host.codes(&self.embedding(audio)?)?)
    }

    /// The network's output, before quantisation.
    pub(crate) fn embedding(&self, audio: &Planar) -> Result<Signal, CudaCodecError> {
        let input = self.device.upload(&EncodecEncoder::signal(audio)?)?;
        let output = self.net.forward(&self.device, &input)?;
        Ok(self.device.download(&output)?)
    }
}

/// The decoder on a CUDA device.
pub struct CudaEncodecDecoder<'a> {
    host: &'a EncodecDecoder,
    device: Device<'a>,
    net: DecoderNet<DeviceConv, DeviceUpsample, DeviceLstm>,
}

impl<'a> CudaEncodecDecoder<'a> {
    /// Puts `decoder` on the device of `runtime`.
    ///
    /// # Errors
    /// As [`CudaEncodecEncoder::new`].
    pub fn new(
        runtime: &'a CudaRuntime,
        decoder: &'a EncodecDecoder,
    ) -> Result<Self, CudaCodecError> {
        Self::with_matmul(runtime, decoder, Matmul::Kernel)
    }

    /// [`Self::new`] with the matrix products computed as `matmul` says.
    ///
    /// # Errors
    /// As [`Self::new`], and if the card or the machine lacks that choice.
    pub fn with_matmul(
        runtime: &'a CudaRuntime,
        decoder: &'a EncodecDecoder,
        matmul: Matmul,
    ) -> Result<Self, CudaCodecError> {
        let device = Device::new(runtime, matmul)?;
        // An upsampling stage's inputs are twice its outputs.
        let net = decoder.net().try_map(
            |layer| device.convolution(layer),
            |layer| device.transposed(layer, 2 * layer.bias.len()),
            |layer| device.lstm_layer(layer),
        )?;
        Ok(Self {
            host: decoder,
            device,
            net,
        })
    }

    /// As [`EncodecDecoder::decode_segment`].
    ///
    /// # Errors
    /// [`CudaCodecError`].
    pub async fn decode_segment(&self, frames: &[Frame]) -> Result<[Vec<f32>; 2], CudaCodecError> {
        let input = self.device.upload(&self.host.embed(frames)?)?;
        let output = self.net.forward(&self.device, &input)?;
        Ok(channels(self.device.download(&output)?)?)
    }

    /// As [`EncodecDecoder::decode`].
    ///
    /// # Errors
    /// [`CudaCodecError`].
    pub async fn decode(
        &self,
        frames: &[Frame],
        scale: f32,
        cancel: &AtomicBool,
    ) -> Result<Planar, CudaCodecError> {
        join(frames, scale, cancel, async |frames| {
            self.decode_segment(frames).await
        })
        .await
    }
}
