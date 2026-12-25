//! `EnCodec` on a wgpu device: the CPU reference's network, run layer by
//! layer by kernels. Looking up the codebooks and quantising stay on the host
//! and are the CPU's own code. Nothing is read back before the end of a
//! segment, so that a browser need not wait in between.

use std::sync::atomic::AtomicBool;

use hmmly_audio::Planar;
use hmmly_compute::{ComputeError, DType};
use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_audio::codec::{
    Conv, ConvShape, DecoderNet, DeviceCodecError, EncodecDecoder, EncodecEncoder, EncoderNet,
    Lstm, NORM_EPS, Norm, Ops, Signal, UpShape, Upsample, channels, join,
};
use hmmly_ml_audio::model::Frame;
use hmmly_ml_llm_ops::wgsl;

use crate::gpu::{
    self, ELEMENTS_PER_DISPATCH, Gpu, Values, WORK_PER_DISPATCH, padded, pieces, words,
};
use crate::shape;

/// Values one block of a sum adds.
const SUMMED: usize = 256;

/// The fields of the kernels' `Params`.
#[derive(Default, Clone, Copy)]
struct Params {
    channels: usize,
    time: usize,
    kernel: usize,
    stride: usize,
    left: usize,
    length: usize,
    first: usize,
    count: usize,
    /// Values one block of a sum adds.
    block: usize,
}

struct Pipelines {
    matmul: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    transpose: wgpu::ComputePipeline,
    overlap: wgpu::ComputePipeline,
    add_rows: wgpu::ComputePipeline,
    trim: wgpu::ComputePipeline,
    sum: wgpu::ComputePipeline,
    squares: wgpu::ComputePipeline,
    mean: wgpu::ComputePipeline,
    inverse: wgpu::ComputePipeline,
    group_norm: wgpu::ComputePipeline,
    elu: wgpu::ComputePipeline,
    lstm_step: wgpu::ComputePipeline,
}

/// A signal on the device.
struct DeviceSignal {
    channels: usize,
    time: usize,
    data: Values,
}

/// A layer's normalisation.
struct DeviceNorm {
    gain: Values,
    shift: Values,
}

struct DeviceConv {
    /// `[out, in * kernel]`.
    weight: Values,
    bias: Values,
    norm: DeviceNorm,
    outputs: usize,
    stride: usize,
}

struct DeviceUpsample {
    /// `[out * kernel, in]`.
    weight: Values,
    bias: Values,
    norm: DeviceNorm,
    outputs: usize,
    stride: usize,
}

struct DeviceLstm {
    input: Values,
    hidden: Values,
    bias: Values,
}

/// The kernels and the device they run on.
struct Device {
    gpu: Gpu,
    pipelines: Pipelines,
}

/// Why the layers of loaded weights could not have these sizes.
fn refused(why: &str) -> ComputeError {
    ComputeError::Unsupported(format!("EnCodec layer refused: {why}"))
}

fn times(a: usize, b: usize) -> Result<usize, ComputeError> {
    a.checked_mul(b)
        .filter(|&n| n > 0)
        .ok_or_else(|| refused("an empty or too large signal"))
}

impl Device {
    fn new(gpu: Gpu) -> Self {
        let source = include_str!("../kernels/encodec.wgsl");
        let own = |entry| gpu::pipeline(&gpu.device, source, entry);
        let shared = |source| gpu::pipeline(&gpu.device, source, "main");
        let pipelines = Pipelines {
            matmul: shared(&wgsl::with_format(wgsl::MATMUL, DType::F32)),
            add: shared(wgsl::ADD),
            gather: own("gather"),
            transpose: own("transpose"),
            overlap: own("overlap"),
            add_rows: own("add_rows"),
            trim: own("trim"),
            sum: own("sum"),
            squares: own("squares"),
            mean: own("mean"),
            inverse: own("inverse"),
            group_norm: own("group_norm"),
            elu: own("elu"),
            lstm_step: own("lstm_step"),
        };
        Self { gpu, pipelines }
    }

    fn run(
        &self,
        pipeline: &wgpu::ComputePipeline,
        p: Params,
        storage: &[(u32, &Values)],
        groups: [u32; 2],
    ) -> Result<(), ComputeError> {
        let mut bytes = words(&[
            p.channels, p.time, p.kernel, p.stride, p.left, p.length, p.first, p.count, p.block,
        ])?;
        bytes.extend_from_slice(&NORM_EPS.to_le_bytes());
        self.gpu.dispatch(pipeline, &padded(bytes), storage, groups);
        Ok(())
    }

    fn signal(&self, channels: usize, time: usize) -> Result<DeviceSignal, ComputeError> {
        Ok(DeviceSignal {
            channels,
            time,
            data: self.gpu.zeros(times(channels, time)?)?,
        })
    }

    fn upload(&self, x: &Signal) -> Result<DeviceSignal, ComputeError> {
        Ok(DeviceSignal {
            channels: x.channels,
            time: x.time,
            data: self.gpu.upload(&x.data)?,
        })
    }

    async fn download(&self, x: &DeviceSignal) -> Result<Signal, ComputeError> {
        Ok(Signal {
            channels: x.channels,
            time: x.time,
            data: self.gpu.download(&x.data).await?,
        })
    }

    fn norm(&self, norm: &Norm) -> Result<DeviceNorm, ComputeError> {
        Ok(DeviceNorm {
            gain: self.gpu.upload(&norm.weight)?,
            shift: self.gpu.upload(&norm.bias)?,
        })
    }

    fn convolution(&self, layer: &Conv) -> Result<DeviceConv, ComputeError> {
        Ok(DeviceConv {
            weight: self.gpu.upload(&layer.weight)?,
            bias: self.gpu.upload(&layer.bias)?,
            norm: self.norm(&layer.norm)?,
            outputs: layer.bias.len(),
            stride: layer.stride,
        })
    }

    fn transposed(&self, layer: &Upsample, inputs: usize) -> Result<DeviceUpsample, ComputeError> {
        let outputs = layer.bias.len();
        if !layer.weight.len().is_multiple_of(times(outputs, inputs)?) {
            return Err(refused("weight size"));
        }
        Ok(DeviceUpsample {
            weight: self.gpu.upload(
                &layer
                    .transposed_weight(inputs)
                    .map_err(|error| ComputeError::Allocation(error.to_string()))?,
            )?,
            bias: self.gpu.upload(&layer.bias)?,
            norm: self.norm(&layer.norm)?,
            outputs,
            stride: layer.stride,
        })
    }

    fn lstm_layer(&self, layer: &Lstm) -> Result<DeviceLstm, ComputeError> {
        Ok(DeviceLstm {
            input: self.gpu.upload(&layer.input)?,
            hidden: self.gpu.upload(&layer.hidden)?,
            bias: self.gpu.upload(&layer.bias)?,
        })
    }

    /// `[time, channels]` of `x`, `[channels, time]`.
    fn transpose(&self, x: &DeviceSignal) -> Result<Values, ComputeError> {
        let (channels, time) = (x.channels, x.time);
        let out = self.gpu.zeros(times(channels, time)?)?;
        let size: &[usize] = &[channels, time];
        let groups = shape::grid(&[(out.len, size), (x.data.len, size)], [channels, time])?;
        let p = Params {
            channels,
            time,
            ..Params::default()
        };
        let storage = [(1, &out), (2, &x.data)];
        self.run(&self.pipelines.transpose, p, &storage, groups)?;
        Ok(out)
    }

    /// Sums `values`, or with `about` their squared distances from the mean,
    /// into a buffer of one value.
    fn total(&self, values: &Values, about: Option<&Values>) -> Result<Values, ComputeError> {
        let mut len = values.len;
        let mut current: Option<Values> = None;
        loop {
            let count = len.div_ceil(SUMMED);
            let out = self.gpu.zeros(count)?;
            let source = current.as_ref().unwrap_or(values);
            let groups = shape::elementwise(&[out.len], [0, count])?;
            if source.len < len {
                return Err(refused("a buffer is too short"));
            }
            let p = Params {
                length: len,
                count,
                block: SUMMED,
                ..Params::default()
            };
            if let (Some(mean), None) = (about, &current) {
                let storage = [(1, &out), (2, source), (3, mean)];
                self.run(&self.pipelines.squares, p, &storage, groups)?;
            } else {
                let storage = [(1, &out), (2, source)];
                self.run(&self.pipelines.sum, p, &storage, groups)?;
            }
            if count == 1 {
                return Ok(out);
            }
            len = count;
            current = Some(out);
        }
    }

    /// One-group normalisation in place, then a gain and shift per channel.
    fn normalise(&self, x: &DeviceSignal, norm: &DeviceNorm) -> Result<(), ComputeError> {
        let (channels, time) = (x.channels, x.time);
        let len = times(channels, time)?;
        let stats = self.gpu.zeros(2)?;
        let whole = Params {
            length: len,
            ..Params::default()
        };
        let sum = self.total(&x.data, None)?;
        let storage = [(1, &stats), (2, &sum)];
        self.run(&self.pipelines.mean, whole, &storage, [1, 1])?;
        // A copy, as one dispatch cannot both read and write `stats`.
        let mean = self.gpu.zeros(1)?;
        self.gpu.copy(&stats, &mean, 0, 1)?;
        let squares = self.total(&x.data, Some(&mean))?;
        let storage = [(1, &stats), (2, &squares)];
        self.run(&self.pipelines.inverse, whole, &storage, [1, 1])?;

        let needs: [(usize, &[usize]); 3] = [
            (x.data.len, &[channels, time]),
            (norm.gain.len, &[channels]),
            (norm.shift.len, &[channels]),
        ];
        let groups = shape::grid(&needs, [time, channels])?;
        let p = Params {
            channels,
            time,
            ..Params::default()
        };
        let storage = [(1, &x.data), (2, &norm.gain), (3, &stats), (4, &norm.shift)];
        self.run(&self.pipelines.group_norm, p, &storage, groups)
    }

    /// `[rows, cols] = x[rows, inner] * w[cols, inner]^T`.
    fn matmul(&self, [x, w, y]: [&Values; 3], sizes: [usize; 3]) -> Result<(), ComputeError> {
        self.gpu
            .matmul(&self.pipelines.matmul, WORK_PER_DISPATCH, [x, w, y], sizes)
    }
}

impl Ops for Device {
    type Signal = DeviceSignal;
    type Conv = DeviceConv;
    type Upsample = DeviceUpsample;
    type Lstm = DeviceLstm;
    type Error = ComputeError;

    fn conv(&self, layer: &DeviceConv, x: &DeviceSignal) -> Result<DeviceSignal, ComputeError> {
        let ConvShape {
            kernel,
            outputs,
            left,
            length,
        } = ConvShape::new(
            layer.weight.len,
            [x.channels, layer.outputs],
            layer.stride,
            x.time,
        )
        .ok_or_else(|| refused("sizes"))?;
        let inner = times(x.channels, kernel)?;
        let columns = self.gpu.zeros(times(outputs, inner)?)?;
        for [first, count] in pieces(outputs, inner, ELEMENTS_PER_DISPATCH) {
            let needs: [(usize, &[usize]); 2] = [
                (columns.len, &[outputs, inner]),
                (x.data.len, &[x.channels, x.time]),
            ];
            let groups = shape::grid(&needs, [inner, count])?;
            let p = Params {
                channels: x.channels,
                time: x.time,
                kernel,
                stride: layer.stride,
                left,
                length,
                first,
                count,
                ..Params::default()
            };
            let storage = [(1, &columns), (2, &x.data)];
            self.run(&self.pipelines.gather, p, &storage, groups)?;
        }
        let out = self.signal(layer.outputs, outputs)?;
        self.matmul(
            [&layer.weight, &columns, &out.data],
            [layer.outputs, inner, outputs],
        )?;
        let needs: [(usize, &[usize]); 2] = [
            (out.data.len, &[layer.outputs, outputs]),
            (layer.bias.len, &[layer.outputs]),
        ];
        let groups = shape::grid(&needs, [outputs, layer.outputs])?;
        let p = Params {
            channels: layer.outputs,
            time: outputs,
            ..Params::default()
        };
        let storage = [(1, &out.data), (2, &layer.bias)];
        self.run(&self.pipelines.add_rows, p, &storage, groups)?;
        self.normalise(&out, &layer.norm)?;
        Ok(out)
    }

    fn upsample(
        &self,
        layer: &DeviceUpsample,
        x: &DeviceSignal,
    ) -> Result<DeviceSignal, ComputeError> {
        let UpShape {
            kernel,
            full,
            kept,
            left,
        } = UpShape::new(
            layer.weight.len,
            [x.channels, layer.outputs],
            layer.stride,
            x.time,
        )
        .ok_or_else(|| refused("sizes"))?;
        let rows = times(layer.outputs, kernel)?;
        let turned = self.transpose(x)?;
        let parts = self.gpu.zeros(times(rows, x.time)?)?;
        self.matmul([&layer.weight, &turned, &parts], [rows, x.channels, x.time])?;

        let whole = self.signal(layer.outputs, full)?;
        let needs: [(usize, &[usize]); 3] = [
            (whole.data.len, &[layer.outputs, full]),
            (parts.len, &[rows, x.time]),
            (layer.bias.len, &[layer.outputs]),
        ];
        let groups = shape::grid(&needs, [full, layer.outputs])?;
        let p = Params {
            channels: layer.outputs,
            time: x.time,
            kernel,
            stride: layer.stride,
            length: full,
            ..Params::default()
        };
        let storage = [(1, &whole.data), (2, &parts), (3, &layer.bias)];
        self.run(&self.pipelines.overlap, p, &storage, groups)?;
        // The reference normalises before it trims.
        self.normalise(&whole, &layer.norm)?;

        let out = self.signal(layer.outputs, kept)?;
        let needs: [(usize, &[usize]); 2] = [
            (out.data.len, &[layer.outputs, kept]),
            (whole.data.len, &[layer.outputs, full]),
        ];
        let groups = shape::grid(&needs, [kept, layer.outputs])?;
        if left.checked_add(kept).is_none_or(|end| end > full) {
            return Err(refused("sizes"));
        }
        let p = Params {
            channels: layer.outputs,
            time: kept,
            left,
            length: full,
            ..Params::default()
        };
        let storage = [(1, &out.data), (2, &whole.data)];
        self.run(&self.pipelines.trim, p, &storage, groups)?;
        Ok(out)
    }

    fn lstm(&self, layer: &DeviceLstm, x: &DeviceSignal) -> Result<DeviceSignal, ComputeError> {
        let (size, time) = (x.channels, x.time);
        let gates = times(4, size)?;
        let turned = self.transpose(x)?;
        let from_input = self.gpu.zeros(times(gates, time)?)?;
        self.matmul([&layer.input, &turned, &from_input], [gates, size, time])?;
        let cell = self.gpu.zeros(size)?;
        let out = self.signal(size, time)?;
        let needs: [(usize, &[usize]); 4] = [
            (from_input.len, &[gates, time]),
            (layer.hidden.len, &[gates, size]),
            (layer.bias.len, &[gates]),
            (out.data.len, &[size, time]),
        ];
        let groups = shape::grid(&needs, [size, 1])?;
        for t in 0..time {
            let p = Params {
                channels: size,
                time,
                first: t,
                ..Params::default()
            };
            let storage = [
                (1, &out.data),
                (2, &from_input),
                (3, &layer.hidden),
                (4, &layer.bias),
                (5, &cell),
            ];
            self.run(&self.pipelines.lstm_step, p, &storage, groups)?;
        }
        Ok(out)
    }

    fn elu(&self, x: DeviceSignal) -> Result<DeviceSignal, ComputeError> {
        for [first, count] in pieces(x.data.len, 1, ELEMENTS_PER_DISPATCH) {
            let groups = shape::elementwise(&[x.data.len], [first, count])?;
            let p = Params {
                first,
                count,
                ..Params::default()
            };
            self.run(&self.pipelines.elu, p, &[(1, &x.data)], groups)?;
        }
        Ok(x)
    }

    fn add(&self, x: DeviceSignal, other: &DeviceSignal) -> Result<DeviceSignal, ComputeError> {
        if x.channels != other.channels || x.time != other.time {
            return Err(refused("sum of different sizes"));
        }
        self.gpu
            .add(&self.pipelines.add, &x.data, &other.data, x.data.len)?;
        Ok(x)
    }
}

/// The encoder on a wgpu device.
pub struct WgpuEncodecEncoder<'a> {
    host: &'a EncodecEncoder,
    device: Device,
    net: EncoderNet<DeviceConv, DeviceLstm>,
}

impl<'a> WgpuEncodecEncoder<'a> {
    /// Puts `encoder` on `device`.
    ///
    /// # Errors
    /// [`DeviceCodecError::Device`] if the device cannot hold the layers or
    /// refuses the kernels.
    pub async fn new(
        device: &WgpuDevice,
        encoder: &'a EncodecEncoder,
    ) -> Result<Self, DeviceCodecError<ComputeError>> {
        Self::on(Gpu::new(device), encoder).await
    }

    pub(crate) async fn on(
        gpu: Gpu,
        encoder: &'a EncodecEncoder,
    ) -> Result<Self, DeviceCodecError<ComputeError>> {
        gpu.clone()
            .guarded(DeviceCodecError::Device, async move {
                let device = Device::new(gpu);
                let net = encoder
                    .net()
                    .try_map(
                        |layer| device.convolution(layer),
                        |layer| device.lstm_layer(layer),
                    )
                    .map_err(DeviceCodecError::Device)?;
                Ok(Self {
                    host: encoder,
                    device,
                    net,
                })
            })
            .await
    }

    /// As [`EncodecEncoder::encode_segment`].
    ///
    /// # Errors
    /// [`DeviceCodecError`].
    pub async fn encode_segment(
        &self,
        audio: &Planar,
    ) -> Result<Vec<Frame>, DeviceCodecError<ComputeError>> {
        Ok(self.host.codes(&self.embedding(audio).await?)?)
    }

    /// The network's output, before quantisation.
    pub(crate) async fn embedding(
        &self,
        audio: &Planar,
    ) -> Result<Signal, DeviceCodecError<ComputeError>> {
        let signal = EncodecEncoder::signal(audio)?;
        let device = &self.device;
        device
            .gpu
            .guarded(DeviceCodecError::Device, async {
                let input = device.upload(&signal).map_err(DeviceCodecError::Device)?;
                let output = self
                    .net
                    .forward(device, &input)
                    .map_err(DeviceCodecError::Device)?;
                device
                    .download(&output)
                    .await
                    .map_err(DeviceCodecError::Device)
            })
            .await
    }
}

/// The decoder on a wgpu device.
pub struct WgpuEncodecDecoder<'a> {
    host: &'a EncodecDecoder,
    device: Device,
    net: DecoderNet<DeviceConv, DeviceUpsample, DeviceLstm>,
}

impl<'a> WgpuEncodecDecoder<'a> {
    /// Puts `decoder` on `device`.
    ///
    /// # Errors
    /// As [`WgpuEncodecEncoder::new`].
    pub async fn new(
        device: &WgpuDevice,
        decoder: &'a EncodecDecoder,
    ) -> Result<Self, DeviceCodecError<ComputeError>> {
        Self::on(Gpu::new(device), decoder).await
    }

    pub(crate) async fn on(
        gpu: Gpu,
        decoder: &'a EncodecDecoder,
    ) -> Result<Self, DeviceCodecError<ComputeError>> {
        gpu.clone()
            .guarded(DeviceCodecError::Device, async move {
                let device = Device::new(gpu);
                let net = decoder
                    .net()
                    .try_map(
                        |layer| device.convolution(layer),
                        |layer| device.transposed(layer, layer.inputs()),
                        |layer| device.lstm_layer(layer),
                    )
                    .map_err(DeviceCodecError::Device)?;
                Ok(Self {
                    host: decoder,
                    device,
                    net,
                })
            })
            .await
    }

    /// As [`EncodecDecoder::decode_segment`].
    ///
    /// # Errors
    /// [`DeviceCodecError`].
    pub async fn decode_segment(
        &self,
        frames: &[Frame],
    ) -> Result<[Vec<f32>; 2], DeviceCodecError<ComputeError>> {
        let embedded = self.host.embed(frames)?;
        let device = &self.device;
        device
            .gpu
            .guarded(DeviceCodecError::Device, async {
                let input = device.upload(&embedded).map_err(DeviceCodecError::Device)?;
                let output = self
                    .net
                    .forward(device, &input)
                    .map_err(DeviceCodecError::Device)?;
                Ok(channels(
                    device
                        .download(&output)
                        .await
                        .map_err(DeviceCodecError::Device)?,
                )?)
            })
            .await
    }

    /// As [`EncodecDecoder::decode`].
    ///
    /// # Errors
    /// [`DeviceCodecError`].
    pub async fn decode(
        &self,
        frames: &[Frame],
        scale: f32,
        cancel: &AtomicBool,
    ) -> Result<Planar, DeviceCodecError<ComputeError>> {
        join(frames, scale, cancel, async |frames| {
            self.decode_segment(frames).await
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use hmmly_ml_audio::check::{TOLERANCE, codec_audio, codec_frames, difference};
    use pollster::block_on;

    use super::*;
    use crate::test_device::gpu;

    #[test]
    fn the_kernels_are_valid_wgsl() {
        let module = naga::front::wgsl::parse_str(include_str!("../kernels/encodec.wgsl")).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    fn the_encoder_agrees_with_the_cpu() {
        let encoder = EncodecEncoder::random(1).unwrap();
        let device = block_on(WgpuEncodecEncoder::on(gpu(), &encoder)).unwrap();
        let audio = codec_audio().unwrap();
        let reference = encoder.embedding(&audio).unwrap();
        let other = block_on(device.embedding(&audio)).unwrap();
        let found = difference(&reference.data, &other.data, f32::MIN_POSITIVE);
        assert!(found <= TOLERANCE, "{found}");
    }

    #[test]
    fn the_decoder_agrees_with_the_cpu() {
        let decoder = EncodecDecoder::random(2).unwrap();
        let device = block_on(WgpuEncodecDecoder::on(gpu(), &decoder)).unwrap();
        let frames = codec_frames();
        let reference = decoder.decode_segment(&frames).unwrap();
        let other = block_on(device.decode_segment(&frames)).unwrap();
        for (reference, other) in reference.iter().zip(&other) {
            let found = difference(reference, other, f32::MIN_POSITIVE);
            assert!(found <= TOLERANCE, "{found}");
        }
    }
}
