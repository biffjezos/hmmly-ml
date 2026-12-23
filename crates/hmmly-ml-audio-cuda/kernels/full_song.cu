// Full-Song inference kernels, fp32. Matrices are row-major. The one code path
// runs on every class from Pascal (sm_60) on; block sizes are tuned for Pascal.
// No includes: NVRTC provides exp and sqrt.

#define TILE 16
#define KSTEP 32
#define ATT_BLOCK 256

// y[rows, cols] = x[rows, inner] * w[cols, inner]^T
extern "C" __global__ void matmul_t(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    float* __restrict__ y,
                                    int rows, int inner, int cols) {
    __shared__ float xs[TILE][KSTEP + 1];
    __shared__ float ws[TILE][KSTEP + 1];
    const int tr = threadIdx.y, tc = threadIdx.x;
    const int r = blockIdx.y * TILE + tr, c = blockIdx.x * TILE + tc;
    const int lane = tr * TILE + tc;  // 256 threads fill 16 x 32 in two loads
    float sum = 0.0f;
    for (int k0 = 0; k0 < inner; k0 += KSTEP) {
        for (int half = 0; half < 2; ++half) {
            const int row = lane / TILE, col = half * TILE + lane % TILE;
            const int gr = blockIdx.y * TILE + row, gc = blockIdx.x * TILE + row;
            const int k = k0 + col;
            xs[row][col] = (gr < rows && k < inner) ? x[(size_t)gr * inner + k] : 0.0f;
            ws[row][col] = (gc < cols && k < inner) ? w[(size_t)gc * inner + k] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < KSTEP; ++k) sum += xs[tr][k] * ws[tc][k];
        __syncthreads();
    }
    if (r < rows && c < cols) y[(size_t)r * cols + c] = sum;
}

// y[rows, dim] = x * rsqrt(mean(x^2) + eps) * gain
extern "C" __global__ void rms_norm(const float* __restrict__ x,
                                    const float* __restrict__ gain,
                                    float* __restrict__ y,
                                    int rows, int dim, float eps) {
    __shared__ float partial[ATT_BLOCK];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* in = x + (size_t)row * dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += in[i] * in[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) partial[threadIdx.x] += partial[threadIdx.x + step];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        y[(size_t)row * dim + i] = in[i] * scale * gain[i];
}

// Rotates the two halves of each head in place; row 0 is at position pos0.
extern "C" __global__ void rope(float* __restrict__ v, int rows, int heads,
                                int head_dim, int pos0, float theta) {
    const int half = head_dim / 2;
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)rows * heads * half) return;
    const int i = id % half;
    const long long head = id / half;
    const int pos = pos0 + (int)(head / heads);
    const float angle = pos * powf(theta, -(float)i / half);
    float s, c;
    sincosf(angle, &s, &c);
    float* h = v + head * head_dim;
    const float left = h[i], right = h[i + half];
    h[i] = left * c - right * s;
    h[i + half] = right * c + left * s;
}

// Causal attention of the rows [past, past + rows) against cached keys and
// values [0, past + rows). One block per (row, head); a single pass with a
// running maximum. head_dim <= ATT_BLOCK. The grid is (rows, heads).
extern "C" __global__ void attention(const float* __restrict__ q,
                                     const float* __restrict__ keys,
                                     const float* __restrict__ values,
                                     float* __restrict__ out,
                                     int past, int heads, int head_dim) {
    __shared__ float shared[ATT_BLOCK];
    const int row = blockIdx.x, head = blockIdx.y, me = threadIdx.x;
    const int seen = past + row + 1;
    const int width = heads * head_dim;
    const float* query = q + (size_t)row * width + head * head_dim;
    const float scale = rsqrtf((float)head_dim);
    float acc = 0.0f, total = 0.0f, high = -3.4e38f;
    for (int base = 0; base < seen; base += ATT_BLOCK) {
        const int count = min(ATT_BLOCK, seen - base);
        float score = -3.4e38f;
        if (me < count) {
            const float* key = keys + (size_t)(base + me) * width + head * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += query[d] * key[d];
            score = dot * scale;
        }
        shared[me] = score;
        __syncthreads();
        for (int step = ATT_BLOCK / 2; step > 0; step /= 2) {
            if (me < step) shared[me] = fmaxf(shared[me], shared[me + step]);
            __syncthreads();
        }
        const float next = fmaxf(high, shared[0]);
        const float rescale = expf(high - next);
        high = next;
        __syncthreads();
        shared[me] = me < count ? expf(score - high) : 0.0f;
        __syncthreads();
        float part = 0.0f;
        if (me < head_dim) {
            for (int j = 0; j < count; ++j)
                part += shared[j] * values[(size_t)(base + j) * width + head * head_dim + me];
        }
        float weight = 0.0f;
        if (me == 0) {
            for (int j = 0; j < count; ++j) weight += shared[j];
        }
        acc = acc * rescale + part;
        total = total * rescale + weight;
        __syncthreads();
    }
    if (me == 0) shared[0] = total;
    __syncthreads();
    if (me < head_dim) out[(size_t)row * width + head * head_dim + me] = acc / shared[0];
}

// y = silu(gate) * up
extern "C" __global__ void swiglu(const float* __restrict__ gate,
                                  const float* __restrict__ up,
                                  float* __restrict__ y, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) y[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

// x += y
extern "C" __global__ void add(float* __restrict__ x, const float* __restrict__ y, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) x[i] += y[i];
}
