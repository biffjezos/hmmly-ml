// EnCodec layers, fp32. Signals are [channels, time], row-major. Matrix
// products are music_transformer.cu's matmul. The one code path runs on every class
// from Pascal (sm_60) on. No includes.

#define GROUP 256

// columns[channels * kernel, outputs]: the samples each output step of a
// convolution sees, from x[channels, time] with reflected padding of `left` in
// front. A signal shorter than `length` is first extended with zeros.
extern "C" __global__ void gather(const float* __restrict__ x, float* __restrict__ columns,
                                  int channels, int kernel, int time, int outputs,
                                  int stride, int left, int length) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)channels * kernel * outputs) return;
    const int row = id / outputs, t = id % outputs;
    const int channel = row / kernel, tap = row % kernel;
    const int index = t * stride + tap, last = length - 1;
    int at;
    if (index < left) {
        at = left - index;
    } else {
        const int inside = index - left;
        at = inside <= last ? inside : max(2 * last - inside, 0);
    }
    columns[id] = at < time ? x[(size_t)channel * time + at] : 0.0f;
}

// y[channels, full]: a transposed convolution's output from
// parts[channels * kernel, time], plus the bias of each channel.
extern "C" __global__ void overlap(const float* __restrict__ parts,
                                   const float* __restrict__ bias, float* __restrict__ y,
                                   int channels, int kernel, int time, int stride, int full) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)channels * full) return;
    const int out = id / full, at = id % full;
    float sum = 0.0f;
    for (int tap = 0; tap < kernel; ++tap) {
        const int from = at - tap;
        if (from >= 0 && from % stride == 0 && from / stride < time)
            sum += parts[(size_t)(out * kernel + tap) * time + from / stride];
    }
    y[id] = sum + bias[out];
}

// x[channels, time] += bias[channels]
extern "C" __global__ void add_rows(float* __restrict__ x, const float* __restrict__ bias,
                                    int channels, int time) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id < (long long)channels * time) x[id] += bias[id / time];
}

// sums[2 * block] and sums[2 * block + 1]: the sum and the sum of squares of
// the block's stretch of x, in double precision.
extern "C" __global__ void moments(const float* __restrict__ x, double* __restrict__ sums,
                                   int len, int stretch) {
    __shared__ double values[GROUP];
    __shared__ double squares[GROUP];
    const long long start = (long long)blockIdx.x * stretch;
    double value = 0.0, square = 0.0;
    for (int i = threadIdx.x; i < stretch && start + i < len; i += blockDim.x) {
        const double v = x[start + i];
        value += v;
        square += v * v;
    }
    values[threadIdx.x] = value;
    squares[threadIdx.x] = square;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) {
            values[threadIdx.x] += values[threadIdx.x + step];
            squares[threadIdx.x] += squares[threadIdx.x + step];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sums[2 * blockIdx.x] = values[0];
        sums[2 * blockIdx.x + 1] = squares[0];
    }
}

// The rest of a one-group normalisation, then a gain and shift per channel.
extern "C" __global__ void group_norm(float* __restrict__ x, const float* __restrict__ gain,
                                      const float* __restrict__ shift, int channels, int time,
                                      float mean, float inverse) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)channels * time) return;
    const int channel = id / time;
    x[id] = (x[id] - mean) * inverse * gain[channel] + shift[channel];
}

// y[channels, kept]: the columns of x[channels, full] from `left` on.
extern "C" __global__ void trim(const float* __restrict__ x, float* __restrict__ y,
                                int channels, int full, int kept, int left) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)channels * kept) return;
    y[id] = x[(size_t)(id / kept) * full + left + id % kept];
}

extern "C" __global__ void elu(float* __restrict__ x, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len && x[i] < 0.0f) x[i] = expm1f(x[i]);
}

// Time step t of an LSTM layer of `size` units, one block per unit. The gates
// are in the order input, forget, cell, output; the previous output is column
// t - 1 of out[size, time], and cell is updated in place.
extern "C" __global__ void lstm_step(const float* __restrict__ from_input,
                                     const float* __restrict__ hidden,
                                     const float* __restrict__ bias, float* __restrict__ cell,
                                     float* __restrict__ out, int size, int time, int t) {
    __shared__ float partial[4][GROUP];
    const int unit = blockIdx.x;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (t > 0) {
        for (int j = threadIdx.x; j < size; j += blockDim.x) {
            const float previous = out[(size_t)j * time + t - 1];
            for (int g = 0; g < 4; ++g)
                sums[g] += hidden[(size_t)(g * size + unit) * size + j] * previous;
        }
    }
    for (int g = 0; g < 4; ++g) partial[g][threadIdx.x] = sums[g];
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (threadIdx.x < step)
            for (int g = 0; g < 4; ++g) partial[g][threadIdx.x] += partial[g][threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x != 0) return;
    float gate[4];
    for (int g = 0; g < 4; ++g)
        gate[g] = from_input[(size_t)(g * size + unit) * time + t] + partial[g][0] +
                  bias[g * size + unit];
    const float input = 1.0f / (1.0f + expf(-gate[0]));
    const float forget = 1.0f / (1.0f + expf(-gate[1]));
    const float output = 1.0f / (1.0f + expf(-gate[3]));
    const float next = forget * (t > 0 ? cell[unit] : 0.0f) + input * tanhf(gate[2]);
    cell[unit] = next;
    out[(size_t)unit * time + t] = output * tanhf(next);
}
