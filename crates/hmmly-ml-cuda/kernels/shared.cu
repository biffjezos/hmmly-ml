// Kernels every model's Transformer uses. Matrices are row-major.
// The one code path runs on every class from Pascal (sm_60) on; block sizes are tuned for Pascal.
// No includes: NVRTC provides exp and sqrt.

#include "real.cuh"
#include "reduce.cuh"

#define TILE 16
#define KSTEP 32
#define BLOCK 256

// y[rows, cols] = op(a) * op(b), where op(a) is [rows, inner] and op(b) is
// [inner, cols]; ta and tb say that the stored matrix is the transpose.
extern "C" __global__ void matmul(const real* __restrict__ a,
                                  const real* __restrict__ b,
                                  real* __restrict__ y,
                                  int rows, int inner, int cols, int ta, int tb) {
    __shared__ float as[TILE][KSTEP + 1];
    __shared__ float bs[TILE][KSTEP + 1];
    const int tr = threadIdx.y, tc = threadIdx.x;
    const int r = blockIdx.y * TILE + tr, c = blockIdx.x * TILE + tc;
    const int lane = tr * TILE + tc;  // 256 threads fill 16 x 32 in two loads
    float sum = 0.0f;
    for (int k0 = 0; k0 < inner; k0 += KSTEP) {
        for (int half = 0; half < 2; ++half) {
            const int row = lane / TILE, col = half * TILE + lane % TILE;
            const int gr = blockIdx.y * TILE + row, gc = blockIdx.x * TILE + row;
            const int k = k0 + col;
            as[row][col] = (gr < rows && k < inner)
                ? load(a[ta ? (size_t)k * rows + gr : (size_t)gr * inner + k]) : 0.0f;
            bs[row][col] = (gc < cols && k < inner)
                ? load(b[tb ? (size_t)gc * inner + k : (size_t)k * cols + gc]) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < KSTEP; ++k) sum += as[tr][k] * bs[tc][k];
        __syncthreads();
    }
    if (r < rows && c < cols) y[(size_t)r * cols + c] = store(sum);
}

// y[rows, dim] = x * rsqrt(mean(x^2) + eps) * gain
extern "C" __global__ void rms_norm(const real* __restrict__ x,
                                    const real* __restrict__ gain,
                                    real* __restrict__ y,
                                    int rows, int dim, float eps) {
    __shared__ float partial[BLOCK];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const real* in = x + (size_t)row * dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += load(in[i]) * load(in[i]);
    const float scale = rsqrtf(reduce<false>(partial, sum) / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        y[(size_t)row * dim + i] = store(load(in[i]) * scale * load(gain[i]));
}

// y = silu(gate) * up
extern "C" __global__ void swiglu(const real* __restrict__ gate,
                                  const real* __restrict__ up,
                                  real* __restrict__ y, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) y[i] = store(load(gate[i]) / (1.0f + expf(-load(gate[i]))) * load(up[i]));
}

// x += y
extern "C" __global__ void add(real* __restrict__ x, const real* __restrict__ y, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) x[i] = store(load(x[i]) + load(y[i]));
}

// The gradient of rms_norm at x, and in per_row each row's part of the gain's
// gradient.
extern "C" __global__ void rms_norm_bwd(const real* __restrict__ dy,
                                        const real* __restrict__ x,
                                        const real* __restrict__ gain,
                                        real* __restrict__ dx,
                                        real* __restrict__ per_row,
                                        int rows, int dim, float eps) {
    __shared__ float shared[2 * BLOCK];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const size_t at = (size_t)row * dim;
    float square = 0.0f, dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        square += load(x[at + i]) * load(x[at + i]);
        dot += load(dy[at + i]) * load(gain[i]) * load(x[at + i]);
    }
    float both[2] = {square, dot};
    reduce<false>(shared, both);
    const float n = rsqrtf(both[0] / dim + eps);
    const float back = n * n * n / dim * both[1];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dx[at + i] = store(n * load(gain[i]) * load(dy[at + i]) - back * load(x[at + i]));
        per_row[at + i] = store(load(dy[at + i]) * load(x[at + i]) * n);
    }
}

// y[c] = the sum of column c of x[rows, cols].
extern "C" __global__ void sum_rows(const real* __restrict__ x, real* __restrict__ y,
                                    int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float sum = 0.0f;
    for (int r = 0; r < rows; ++r) sum += load(x[(size_t)r * cols + c]);
    y[c] = store(sum);
}

// The gradients of swiglu at gate and up.
extern "C" __global__ void swiglu_bwd(const real* __restrict__ dy,
                                      const real* __restrict__ gate,
                                      const real* __restrict__ up,
                                      real* __restrict__ d_gate,
                                      real* __restrict__ d_up, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    const float x = load(gate[i]), g = load(dy[i]);
    const float s = 1.0f / (1.0f + expf(-x));
    d_gate[i] = store(g * load(up[i]) * (s + x * s * (1.0f - s)));
    d_up[i] = store(g * x * s);
}

// Cross entropy of each row of logits[rows, vocab] against its target, times
// the row's weight: the losses and the gradient at the logits. One block per
// row.
extern "C" __global__ void cross_entropy(const real* __restrict__ logits,
                                         const float* __restrict__ targets,
                                         const float* __restrict__ weights,
                                         real* __restrict__ d_logits,
                                         float* __restrict__ losses,
                                         int rows, int vocab) {
    __shared__ float partial[BLOCK];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const real* in = logits + (size_t)row * vocab;
    float high = -3.4e38f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) high = fmaxf(high, load(in[i]));
    high = reduce<true>(partial, high);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) sum += expf(load(in[i]) - high);
    sum = reduce<false>(partial, sum);
    int target = (int)targets[row];
    if (target < 0 || target >= vocab) target = 0;  // never read past the row
    const float weight = weights[row];
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float p = expf(load(in[i]) - high) / sum;
        d_logits[(size_t)row * vocab + i] = store(weight * (p - (i == target ? 1.0f : 0.0f)));
    }
    if (threadIdx.x == 0) losses[row] = weight * (logf(sum) + high - load(in[target]));
}

// partial[block] = the sum of squares of the block's stretch of x.
extern "C" __global__ void squares(const real* __restrict__ x,
                                   float* __restrict__ partial, int len, int stretch) {
    __shared__ float shared[BLOCK];
    const long long start = (long long)blockIdx.x * stretch;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < stretch && start + i < len; i += blockDim.x)
        sum += load(x[start + i]) * load(x[start + i]);
    sum = reduce<false>(shared, sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

// One AdamW step with the gradient scaled by clip; c1 and c2 are the bias
// corrections. In half storage v holds the second moment's square root and
// the three results are rounded stochastically, as AdamW::round_to does at
// this step.
extern "C" __global__ void adamw(real* __restrict__ w, const real* __restrict__ g,
                                 real* __restrict__ m, real* __restrict__ v,
                                 int len, float rate, float clip, float c1, float c2,
                                 float beta1, float beta2, float eps, float decay,
                                 unsigned long long step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    const float grad = load(g[i]) * clip;
    const float first = beta1 * load(m[i]) + (1.0f - beta1) * grad;
#ifdef REAL_HALF
    const float held = load(v[i]) * load(v[i]);
#else
    const float held = v[i];
#endif
    const float second = beta2 * held + (1.0f - beta2) * grad * grad;
    const float weight =
        load(w[i]) * (1.0f - rate * decay) - rate * (first / c1) / (sqrtf(second / c2) + eps);
#ifdef REAL_HALF
    const unsigned long long seed = (step << 32) ^ (unsigned long long)i;
    w[i] = store_stochastic(weight, seed);
    m[i] = store_stochastic(first, seed ^ (1ULL << 29));
    v[i] = store_stochastic(sqrtf(second), seed ^ (2ULL << 29));
#else
    w[i] = weight;
    m[i] = first;
    v[i] = second;
#endif
}

// y[len] = x in a half format.
extern "C" __global__ void to_half(const float* __restrict__ x,
                                   unsigned short* __restrict__ y, int len, int brain) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)len) y[i] = narrow(x[i], brain);
}

// y[len] *= factor
extern "C" __global__ void scale(float* __restrict__ y, int len, float factor) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)len) y[i] *= factor;
}
