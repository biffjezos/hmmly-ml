// Music Transformer kernels for inference and training beyond the shared ones
// of hmmly-ml-cuda, fp32. Matrices are row-major.
// The one code path runs on every class from Pascal (sm_60) on; block sizes are tuned for Pascal.
// No includes: NVRTC provides exp and sqrt.

#include "real.cuh"
#include "reduce.cuh"

#define ATT_BLOCK 256

// Rotates the two halves of each head in place; row 0 is at position pos0.
// inverse turns the other way, which is the gradient of the rotation.
extern "C" __global__ void rope(real* __restrict__ v, int rows, int heads,
                                int head_dim, int pos0, float theta, int inverse) {
    const int half = head_dim / 2;
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)rows * heads * half) return;
    const int i = id % half;
    const long long head = id / half;
    const int pos = pos0 + (int)(head / heads);
    const float angle = (inverse ? -pos : pos) * powf(theta, -(float)i / half);
    float s, c;
    sincosf(angle, &s, &c);
    real* h = v + head * head_dim;
    const float left = load(h[i]), right = load(h[i + half]);
    h[i] = store(left * c - right * s);
    h[i + half] = store(right * c + left * s);
}

// Causal attention of the rows [past, past + rows) against cached keys and
// values [0, past + rows). One block per (row, head); a single pass with a
// running maximum. head_dim <= ATT_BLOCK. The grid is (rows, heads). Each
// (row, head) also gets three values in stats: the largest score, the sum of
// the exponentials below it and, for the backward pass, a third.
extern "C" __global__ void attention(const real* __restrict__ q,
                                     const real* __restrict__ keys,
                                     const real* __restrict__ values,
                                     real* __restrict__ out,
                                     float* __restrict__ stats,
                                     int past, int heads, int head_dim) {
    __shared__ float shared[ATT_BLOCK];
    const int row = blockIdx.x, head = blockIdx.y, me = threadIdx.x;
    const int seen = past + row + 1;
    const int width = heads * head_dim;
    const real* query = q + (size_t)row * width + head * head_dim;
    const float scale = rsqrtf((float)head_dim);
    float acc = 0.0f, total = 0.0f, high = -3.4e38f;
    for (int base = 0; base < seen; base += ATT_BLOCK) {
        const int count = min(ATT_BLOCK, seen - base);
        float score = -3.4e38f;
        if (me < count) {
            const real* key = keys + (size_t)(base + me) * width + head * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += load(query[d]) * load(key[d]);
            score = dot * scale;
        }
        const float next = fmaxf(high, reduce<true>(shared, score));
        const float rescale = expf(high - next);
        high = next;
        shared[me] = me < count ? expf(score - high) : 0.0f;
        __syncthreads();
        float part = 0.0f;
        if (me < head_dim) {
            for (int j = 0; j < count; ++j)
                part += shared[j] * load(values[(size_t)(base + j) * width + head * head_dim + me]);
        }
        float weight = 0.0f;
        if (me == 0) {
            for (int j = 0; j < count; ++j) weight += shared[j];
        }
        acc = acc * rescale + part;
        total = total * rescale + weight;
        __syncthreads();
    }
    if (me == 0) {
        stats[((size_t)row * heads + head) * 3] = high;
        stats[((size_t)row * heads + head) * 3 + 1] = total;
        shared[0] = total;
    }
    __syncthreads();
    if (me < head_dim) out[(size_t)row * width + head * head_dim + me] = store(acc / shared[0]);
}

// Training. Attention is causal over the rows [0, rows) of one chunk; the
// probabilities are computed again rather than kept.

// The gradient at the queries. Also fills the third stat: out . d_out. The
// grid is (rows, heads).
extern "C" __global__ void attention_dq(const real* __restrict__ q,
                                        const real* __restrict__ keys,
                                        const real* __restrict__ values,
                                        const real* __restrict__ out,
                                        const real* __restrict__ d_out,
                                        float* __restrict__ stats,
                                        real* __restrict__ dq,
                                        int heads, int head_dim) {
    __shared__ float shared[ATT_BLOCK];
    const int row = blockIdx.x, head = blockIdx.y, me = threadIdx.x;
    const int width = heads * head_dim;
    const size_t at = (size_t)row * width + head * head_dim;
    const size_t stat = ((size_t)row * heads + head) * 3;
    const float high = stats[stat], total = stats[stat + 1];
    const float scale = rsqrtf((float)head_dim);
    float centre = 0.0f;
    for (int d = 0; d < head_dim; ++d) centre += load(out[at + d]) * load(d_out[at + d]);
    float acc = 0.0f;
    for (int base = 0; base <= row; base += ATT_BLOCK) {
        const int count = min(ATT_BLOCK, row + 1 - base);
        if (me < count) {
            const size_t other = (size_t)(base + me) * width + head * head_dim;
            float dot = 0.0f, pull = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += load(q[at + d]) * load(keys[other + d]);
                pull += load(values[other + d]) * load(d_out[at + d]);
            }
            shared[me] = expf(dot * scale - high) / total * (pull - centre);
        }
        __syncthreads();
        if (me < head_dim) {
            for (int j = 0; j < count; ++j)
                acc += shared[j] * load(keys[(size_t)(base + j) * width + head * head_dim + me]);
        }
        __syncthreads();
    }
    if (me == 0) stats[stat + 2] = centre;
    if (me < head_dim) dq[at + me] = store(acc * scale);
}

// The gradients at one key and value: over the queries from its row on. Needs
// the stats attention_dq completed. The grid is (rows, heads).
extern "C" __global__ void attention_dkv(const real* __restrict__ q,
                                         const real* __restrict__ keys,
                                         const real* __restrict__ values,
                                         const real* __restrict__ d_out,
                                         const float* __restrict__ stats,
                                         real* __restrict__ dk,
                                         real* __restrict__ dv,
                                         int rows, int heads, int head_dim) {
    __shared__ float to_value[ATT_BLOCK];
    __shared__ float to_key[ATT_BLOCK];
    const int row = blockIdx.x, head = blockIdx.y, me = threadIdx.x;
    const int width = heads * head_dim;
    const size_t at = (size_t)row * width + head * head_dim;
    const float scale = rsqrtf((float)head_dim);
    float key_sum = 0.0f, value_sum = 0.0f;
    for (int base = row; base < rows; base += ATT_BLOCK) {
        const int count = min(ATT_BLOCK, rows - base);
        if (me < count) {
            const int t = base + me;
            const size_t other = (size_t)t * width + head * head_dim;
            const size_t stat = ((size_t)t * heads + head) * 3;
            float dot = 0.0f, pull = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += load(q[other + d]) * load(keys[at + d]);
                pull += load(values[at + d]) * load(d_out[other + d]);
            }
            const float p = expf(dot * scale - stats[stat]) / stats[stat + 1];
            to_value[me] = p;
            to_key[me] = p * (pull - stats[stat + 2]) * scale;
        }
        __syncthreads();
        if (me < head_dim) {
            for (int j = 0; j < count; ++j) {
                const size_t other = (size_t)(base + j) * width + head * head_dim + me;
                value_sum += to_value[j] * load(d_out[other]);
                key_sum += to_key[j] * load(q[other]);
            }
        }
        __syncthreads();
    }
    if (me < head_dim) {
        dk[at + me] = store(key_sum);
        dv[at + me] = store(value_sum);
    }
}

// Attention as matrix products, for cuBLAS: the scores, the weights they
// give and the gradients are [rows, seen] matrices of one head.

// y[rows, head_dim] = one head's columns of x[rows, heads * head_dim], or with
// merge the other way round.
extern "C" __global__ void head_columns(const float* __restrict__ x, float* __restrict__ y,
                                        int rows, int heads, int head_dim, int head,
                                        int merge) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * head_dim) return;
    const size_t whole =
        (i / head_dim) * (size_t)heads * head_dim + (size_t)head * head_dim + i % head_dim;
    if (merge) y[whole] = x[i];
    else y[i] = x[whole];
}

// The causal softmax of scale * s in place: row r sees its first
// past + r + 1 columns, and the others become zero. One block per row.
extern "C" __global__ void softmax_causal(float* __restrict__ s, int seen, int past,
                                          float scale) {
    __shared__ float shared[ATT_BLOCK];
    const int me = threadIdx.x;
    const int count = past + blockIdx.x + 1;
    float* line = s + (size_t)blockIdx.x * seen;
    float high = -3.4e38f;
    for (int i = me; i < count; i += ATT_BLOCK) high = fmaxf(high, line[i] * scale);
    high = reduce<true>(shared, high);
    float total = 0.0f;
    for (int i = me; i < count; i += ATT_BLOCK) {
        line[i] = expf(line[i] * scale - high);
        total += line[i];
    }
    total = reduce<false>(shared, total);
    for (int i = me; i < seen; i += ATT_BLOCK) line[i] = i < count ? line[i] / total : 0.0f;
}

// The gradient at one head's scores, in place: ds comes in as d_out values^T,
// and each row becomes its weights times (that row less out . d_out). One
// block per row.
extern "C" __global__ void score_gradient(float* __restrict__ ds,
                                          const float* __restrict__ weights,
                                          const float* __restrict__ out,
                                          const float* __restrict__ d_out,
                                          int seen, int head_dim) {
    const size_t at = (size_t)blockIdx.x * head_dim, line = (size_t)blockIdx.x * seen;
    float centre = 0.0f;
    for (int d = 0; d < head_dim; ++d) centre += out[at + d] * d_out[at + d];
    for (int i = threadIdx.x; i < seen; i += blockDim.x)
        ds[line + i] = weights[line + i] * (ds[line + i] - centre);
}
