//! The kernels against the CPU reference, on any adapter there is: a GPU or
//! Mesa's software Vulkan (lavapipe). One test, so that one device is at work
//! at a time.

use hmmly_ml_ops::number::DType;
use hmmly_ml_ops::{
    Activation, AttentionGrad, AttentionShape, HeadLayout, PseudoRandom, attention_bwd,
    attention_fwd, attention_step, cross_entropy, distill_loss, wgsl,
};
use pollster::block_on;

/// How far a kernel may be from the reference.
const TOLERANCE: f32 = 2e-4;

struct Device {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// A buffer of one kernel: what goes in, and after the run what is in it.
type Words = Vec<u32>;

fn floats(values: &[f32]) -> Words {
    values.iter().map(|v| v.to_bits()).collect()
}

fn zeros(len: usize) -> Words {
    vec![0; len]
}

fn words(values: &[usize]) -> Words {
    values.iter().map(|&v| u32::try_from(v).unwrap()).collect()
}

fn read(words: &[u32]) -> Vec<f32> {
    words.iter().map(|&w| f32::from_bits(w)).collect()
}

impl Device {
    fn new() -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("a Vulkan, Metal or DX12 adapter; on Linux, install mesa-vulkan-drivers");
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("a device of the adapter");
        Self { device, queue }
    }

    fn buffer(&self, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    fn upload(&self, words: &[u32], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let buffer = self.buffer(bytes.len() as u64, usage | wgpu::BufferUsages::COPY_DST);
        self.queue.write_buffer(&buffer, 0, &bytes);
        buffer
    }

    /// Runs `source` with `params` at binding 0 and `buffers` from 1 on, and
    /// reads the buffers back.
    fn run(&self, source: &str, params: &[u32], buffers: &mut [Words], groups: [u32; 2]) {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let mut uniform = params.to_vec();
        uniform.resize(params.len().next_multiple_of(4), 0);
        let uniform = self.upload(&uniform, wgpu::BufferUsages::UNIFORM);
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let storage: Vec<_> = buffers.iter().map(|b| self.upload(b, usage)).collect();
        let entries: Vec<_> = std::iter::once(&uniform)
            .chain(&storage)
            .zip(0..)
            .map(|(buffer, binding)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
        }
        let copies: Vec<_> = storage
            .iter()
            .map(|from| {
                let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
                let to = self.buffer(from.size(), usage);
                encoder.copy_buffer_to_buffer(from, 0, &to, 0, from.size());
                to
            })
            .collect();
        self.queue.submit([encoder.finish()]);
        for copy in &copies {
            copy.slice(..)
                .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        }
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        for (words, copy) in buffers.iter_mut().zip(&copies) {
            let mapped = copy.slice(..).get_mapped_range().unwrap();
            for (word, bytes) in words.iter_mut().zip(mapped.chunks_exact(4)) {
                *word = u32::from_le_bytes(bytes.try_into().unwrap());
            }
        }
    }
}

fn values(seed: u64, len: usize) -> Vec<f32> {
    let mut rng = PseudoRandom::seed_from_u64(seed);
    (0..len).map(|_| rng.next_gaussian() * 0.5).collect()
}

fn close(what: &str, found: &[u32], expected: &[f32]) {
    let found = read(found);
    assert_eq!(found.len(), expected.len(), "{what}");
    for (i, (a, b)) in found.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= TOLERANCE, "{what}[{i}]: {a} {b}");
    }
}

fn groups(x: usize, x_size: usize, y: usize, y_size: usize) -> [u32; 2] {
    [x.div_ceil(x_size), y.div_ceil(y_size)].map(|n| u32::try_from(n).unwrap())
}

/// Grouped queries under a sliding window: forward, both backward passes and
/// a decode step from a ring that has wrapped.
fn attention(gpu: &Device) {
    let (rows, window, heads, kv_heads, head_dim) = (11, 4, 4, 2, 6);
    let layout = HeadLayout {
        heads,
        kv_heads,
        head_dim,
    };
    let shape = AttentionShape {
        t_len: rows,
        window,
        layout,
    };
    let (wide, narrow) = (rows * heads * head_dim, rows * kv_heads * head_dim);
    let (q, k, v) = (values(1, wide), values(2, narrow), values(3, narrow));
    let d_out = values(4, wide);
    let (out, probs) = attention_fwd(&q, &k, &v, shape).unwrap();
    let grad = attention_bwd(&d_out, &q, &k, &v, &probs, shape).unwrap();

    let params = words(&[0, rows, 0, heads, kv_heads, head_dim, window]);
    let mut buffers = [floats(&q), floats(&k), floats(&v), zeros(wide)];
    gpu.run(
        wgsl::ATTENTION,
        &params,
        &mut buffers,
        groups(heads, 1, rows, 1),
    );
    close("attention", &buffers[3], &out);

    let params = words(&[0, rows, heads, kv_heads, head_dim, window]);
    let mut buffers = [
        floats(&q),
        floats(&k),
        floats(&v),
        floats(&out),
        floats(&d_out),
        zeros(rows * heads * 3),
        zeros(wide),
    ];
    gpu.run(
        wgsl::ATTENTION_DQ,
        &params,
        &mut buffers,
        groups(heads, 8, rows, 4),
    );
    close("dq", &buffers[6], &grad.dq);
    let params = words(&[0, rows, rows, heads, kv_heads, head_dim, window]);
    let mut buffers = [
        floats(&q),
        floats(&k),
        floats(&v),
        floats(&d_out),
        buffers[5].clone(),
        zeros(narrow),
        zeros(narrow),
    ];
    gpu.run(
        wgsl::ATTENTION_DKV,
        &params,
        &mut buffers,
        groups(kv_heads, 8, rows, 4),
    );
    close("dk", &buffers[5], &grad.dk);
    close("dv", &buffers[6], &grad.dv);

    cached(gpu, shape, [&q, &k, &v, &d_out], (&out, &probs), &grad);

    // The ring holds the last `window` rows, the oldest not first.
    let (width, row) = (kv_heads * head_dim, heads * head_dim);
    let ring = |all: &[f32]| {
        let mut ring = all[(rows - window) * width..].to_vec();
        ring.rotate_right(width);
        ring
    };
    let newest = &q[(rows - 1) * row..];
    let expected = attention_step(newest, &ring(&k), &ring(&v), window, layout).unwrap();
    let params = words(&[0, 1, window - 1, heads, kv_heads, head_dim, window]);
    let mut buffers = [
        floats(newest),
        floats(&ring(&k)),
        floats(&ring(&v)),
        zeros(row),
    ];
    gpu.run(
        wgsl::ATTENTION,
        &params,
        &mut buffers,
        groups(heads, 1, 1, 1),
    );
    close("decode", &buffers[3], &expected);
}

/// The same three with the table of weights kept, laid out as the reference's
/// but by row first.
fn cached(
    gpu: &Device,
    shape: AttentionShape,
    [q, k, v, d_out]: [&[f32]; 4],
    (out, probs): (&[f32], &[f32]),
    grad: &AttentionGrad,
) {
    let AttentionShape {
        t_len: rows,
        window,
        layout,
    } = shape;
    let HeadLayout {
        heads,
        kv_heads,
        head_dim,
    } = layout;
    let band = window.min(rows);
    let kept: Vec<f32> = (0..rows)
        .flat_map(|row| (0..heads).map(move |head| (head * rows + row) * band))
        .flat_map(|at| probs[at..at + band].to_vec())
        .collect();
    let entries = rows * heads * band;

    let params = words(&[0, rows, 0, heads, kv_heads, head_dim, window, band]);
    let mut buffers = [
        floats(q),
        floats(k),
        floats(v),
        zeros(out.len()),
        zeros(entries),
    ];
    let groups_of = groups(heads, 1, rows, 1);
    gpu.run(wgsl::ATTENTION_CACHED, &params, &mut buffers, groups_of);
    close("cached attention", &buffers[3], out);
    let table = buffers[4].clone();
    close("table", &table, &kept);

    let params = words(&[0, rows, heads, kv_heads, head_dim, window, band]);
    let mut buffers = [
        floats(k),
        floats(v),
        table.clone(),
        floats(d_out),
        zeros(entries),
        zeros(q.len()),
    ];
    gpu.run(wgsl::ATTENTION_DQ_CACHED, &params, &mut buffers, groups_of);
    close("cached dq", &buffers[5], &grad.dq);
    let params = words(&[0, rows, rows, heads, kv_heads, head_dim, window, band]);
    let mut buffers = [
        floats(q),
        table,
        buffers[4].clone(),
        floats(d_out),
        zeros(k.len()),
        zeros(k.len()),
    ];
    let groups_of = groups(kv_heads, 1, rows, 1);
    gpu.run(wgsl::ATTENTION_DKV_CACHED, &params, &mut buffers, groups_of);
    close("cached dk", &buffers[4], &grad.dk);
    close("cached dv", &buffers[5], &grad.dv);
}

/// A window and a head wider than one pass over the keys and one feature to
/// an invocation.
fn long_attention(gpu: &Device) {
    let (rows, head_dim) = (300, 70);
    let layout = HeadLayout {
        heads: 1,
        kv_heads: 1,
        head_dim,
    };
    let shape = AttentionShape {
        t_len: rows,
        window: rows,
        layout,
    };
    let len = rows * head_dim;
    let (q, k, v) = (values(12, len), values(13, len), values(14, len));
    let (out, _) = attention_fwd(&q, &k, &v, shape).unwrap();
    let params = words(&[0, rows, 0, 1, 1, head_dim, rows]);
    let mut buffers = [floats(&q), floats(&k), floats(&v), zeros(len)];
    gpu.run(
        wgsl::ATTENTION,
        &params,
        &mut buffers,
        groups(1, 1, rows, 1),
    );
    close("long attention", &buffers[3], &out);
}

fn cross(gpu: &Device) {
    let (rows, vocab) = (5, 700);
    let logits = values(15, rows * vocab);
    let targets: Vec<u32> = vec![0, 699, 256, 3, 511];
    let (loss, grad) = cross_entropy(&logits, &targets, rows, vocab).unwrap();
    let targets: Vec<f32> = targets
        .iter()
        .map(|&t| f32::from(u16::try_from(t).unwrap()))
        .collect();
    let mut buffers = [
        floats(&logits),
        floats(&targets),
        floats(&[0.2; 5]),
        zeros(rows * vocab),
        zeros(rows),
    ];
    let params = words(&[0, rows, vocab]);
    gpu.run(
        wgsl::CROSS_ENTROPY,
        &params,
        &mut buffers,
        groups(rows, 1, 1, 1),
    );
    close("cross entropy gradient", &buffers[3], &grad);
    let total: f32 = read(&buffers[4]).iter().sum();
    assert!((total - loss).abs() <= TOLERANCE, "{total} {loss}");
}

fn activations(gpu: &Device) {
    let count = 150;
    // Far out too: the exponential must not overflow.
    let mut gate = values(5, count);
    gate[..2].copy_from_slice(&[-200.0, 100.0]);
    let (up, dy) = (values(6, count), values(7, count));
    let params = words(&[0, count]);
    let groups = groups(count, 64, 1, 1);
    for (activation, forward, backward) in [
        (Activation::SwiGlu, wgsl::SWIGLU, wgsl::SWIGLU_BWD),
        (Activation::GeGlu, wgsl::GEGLU, wgsl::GEGLU_BWD),
        (
            Activation::SquaredRelu,
            wgsl::SQUARED_RELU,
            wgsl::SQUARED_RELU_BWD,
        ),
    ] {
        let gated = activation.is_gated();
        let used: &[f32] = if gated { &up } else { &[] };
        let out = activation.forward(&gate, used).unwrap();
        let grad = activation.backward(&dy, &gate, used).unwrap();
        let mut buffers = if gated {
            vec![floats(&gate), floats(&up), zeros(count)]
        } else {
            vec![floats(&gate), zeros(count)]
        };
        gpu.run(forward, &params, &mut buffers, groups);
        close(activation.id(), buffers.last().unwrap(), &out);
        let mut buffers = if gated {
            vec![
                floats(&dy),
                floats(&gate),
                floats(&up),
                zeros(count),
                zeros(count),
            ]
        } else {
            vec![floats(&dy), floats(&gate), zeros(count)]
        };
        gpu.run(backward, &params, &mut buffers, groups);
        if gated {
            close(activation.id(), &buffers[3], &grad.d_gate);
            close(activation.id(), &buffers[4], &grad.d_up);
        } else {
            close(activation.id(), &buffers[2], &grad.d_gate);
        }
    }
}

fn distillation(gpu: &Device) {
    let (rows, vocab, alpha, temperature) = (70, 23, 0.7_f32, 2.0_f32);
    let len = rows * vocab;
    let (student, teacher) = (values(8, len), values(9, len));
    let targets: Vec<u16> = (0..).map(|i: u16| (i * 7) % 23).take(rows).collect();
    let ids: Vec<u32> = targets.iter().map(|&t| u32::from(t)).collect();
    let (loss, grad) =
        distill_loss(&student, &teacher, &ids, rows, vocab, alpha, temperature).unwrap();
    let mut params = words(&[0, rows, vocab]);
    params.extend(floats(&[alpha, temperature]));
    let targets: Vec<f32> = targets.iter().map(|&t| f32::from(t)).collect();
    let weights = vec![1.0 / 70.0; rows];
    let mut buffers = [
        floats(&student),
        floats(&teacher),
        floats(&targets),
        floats(&weights),
        zeros(len),
        zeros(rows),
    ];
    gpu.run(wgsl::DISTILL, &params, &mut buffers, groups(rows, 1, 1, 1));
    close("distill gradient", &buffers[4], &grad);
    let total: f32 = read(&buffers[5]).iter().sum();
    assert!((total - loss).abs() <= TOLERANCE, "{total} {loss}");
}

/// The lookup and its gradient, a repeated id included.
fn embedding(gpu: &Device) {
    let (vocab, width) = (9, 5);
    let table = values(10, vocab * width);
    let ids = [3, 0, 8, 3];
    let count = ids.len() * width;
    let row = |id: usize| table[id * width..][..width].to_vec();
    let expected: Vec<f32> = ids.iter().flat_map(|&id| row(id)).collect();
    let mut buffers = [floats(&table), words(&ids), zeros(count)];
    let gather = wgsl::with_format(wgsl::GATHER, DType::F32);
    let params = words(&[0, count, width]);
    gpu.run(&gather, &params, &mut buffers, groups(count, 64, 1, 1));
    close("gather", &buffers[2], &expected);

    let dy = values(11, count);
    let (distinct, offsets, positions) = ([0, 3, 8], [0, 1, 3, 4], [1, 0, 3, 2]);
    let mut sum = table.clone();
    for (at, &id) in ids.iter().enumerate() {
        for column in 0..width {
            sum[id * width + column] += dy[at * width + column];
        }
    }
    let count = distinct.len() * width;
    let mut buffers = [
        floats(&dy),
        words(&distinct),
        words(&offsets),
        words(&positions),
        floats(&table),
    ];
    let params = words(&[0, count, width]);
    gpu.run(
        wgsl::SCATTER_ADD,
        &params,
        &mut buffers,
        groups(count, 64, 1, 1),
    );
    close("scatter", &buffers[4], &sum);
}

#[test]
fn the_kernels_agree_with_the_reference() {
    let gpu = Device::new();
    attention(&gpu);
    long_attention(&gpu);
    cross(&gpu);
    activations(&gpu);
    distillation(&gpu);
    embedding(&gpu);
}
