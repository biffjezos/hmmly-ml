// The kernels only the language model uses, beside the shared ones of
// hmmly-ml-cuda, fp32. Matrices are row-major. The one code path runs on every
// class from Pascal (sm_60) on. Taken over from scriptonait's llm-cuda.
// No includes: NVRTC provides exp and sqrt.

// Embedding lookup. ids are [rows], table is [vocab, hidden].
extern "C" __global__ void gather(const float* __restrict__ table,
                                  const unsigned int* __restrict__ ids,
                                  float* __restrict__ out,
                                  int rows, int vocab, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hidden) return;
    const unsigned int id = ids[i / hidden];
    out[i] = id < (unsigned int)vocab ? table[(size_t)id * hidden + i % hidden] : 0.0f;
}

// The lookup's gradient. Atomic, because an id can occur more than once.
extern "C" __global__ void scatter_add(const unsigned int* __restrict__ ids,
                                       const float* __restrict__ rows_grad,
                                       float* __restrict__ table,
                                       int rows, int vocab, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hidden) return;
    const unsigned int id = ids[i / hidden];
    if (id < (unsigned int)vocab)
        atomicAdd(&table[(size_t)id * hidden + i % hidden], rows_grad[i]);
}

// Rotary position embedding of x[rows, heads, head_dim] in place, row 0 at
// position 0, on adjacent pairs (2k, 2k+1) as the CPU reference. inverse turns
// the other way, which is the gradient of the rotation.
extern "C" __global__ void rope(float* __restrict__ x, int rows, int heads,
                                int head_dim, float theta, int inverse) {
    const int half = head_dim / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads * half) return;
    const int row = i / (heads * half);
    const int head = (i % (heads * half)) / half;
    const int pair = i % half;
    const size_t at = (size_t)(row * heads + head) * head_dim + 2 * pair;
    float angle = (float)row * powf(theta, -(2.0f * (float)pair / (float)head_dim));
    if (inverse) angle = -angle;
    float s, c;
    sincosf(angle, &s, &c);
    const float a = x[at], b = x[at + 1];
    x[at] = a * c - b * s;
    x[at + 1] = a * s + b * c;
}

// The feed-forward activations the shared kernels do not have. GELU is the
// tanh approximation with the reference's constants.
#define GELU_SCALE 0.7978846f
#define GELU_CUBIC 0.044715f

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(GELU_SCALE * (x + GELU_CUBIC * x * x * x)));
}
__device__ __forceinline__ float gelu_grad(float x) {
    const float t = tanhf(GELU_SCALE * (x + GELU_CUBIC * x * x * x));
    const float inner = GELU_SCALE * (1.0f + 3.0f * GELU_CUBIC * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * inner;
}

// y = gelu(gate) * up
extern "C" __global__ void geglu(const float* __restrict__ gate,
                                 const float* __restrict__ up,
                                 float* __restrict__ y, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) y[i] = gelu(gate[i]) * up[i];
}

extern "C" __global__ void geglu_bwd(const float* __restrict__ dy,
                                     const float* __restrict__ gate,
                                     const float* __restrict__ up,
                                     float* __restrict__ d_gate,
                                     float* __restrict__ d_up, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    d_gate[i] = dy[i] * up[i] * gelu_grad(gate[i]);
    d_up[i] = dy[i] * gelu(gate[i]);
}

// y = max(gate, 0)^2
extern "C" __global__ void squared_relu(const float* __restrict__ gate,
                                        float* __restrict__ y, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    const float r = fmaxf(gate[i], 0.0f);
    y[i] = r * r;
}

extern "C" __global__ void squared_relu_bwd(const float* __restrict__ dy,
                                            const float* __restrict__ gate,
                                            float* __restrict__ d_gate, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) d_gate[i] = dy[i] * 2.0f * fmaxf(gate[i], 0.0f);
}

// Grouped-query causal sliding-window attention.

// One warp per (query row, head): the lanes split the head dimension, so every
// key's row is read as one contiguous run, and a dot product is finished with
// a shuffle. No shared memory and no block barrier; only `__syncwarp`.
#define WARP 32
// A lane's arrays hold MAX_LANE_ELEMS elements of a head, so a head is at most
// MAX_LANE_ELEMS * WARP wide; anything past that would be left out silently.
// `kernels.rs` defines it and asserts that every head
// `hmmly_ml_llm::gpu` lets through fits.

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

// Whole-sequence grouped-query causal sliding-window attention.
// probs layout: [heads, rows, band], entry j maps to key lo(row)+j.
// Launched with `rows * heads` warps (rows * heads * 32 threads).
extern "C" __global__ void attention_forward(
    const float* q, const float* k, const float* v,
    float* output, float* probs,
    int rows, int heads, int kv_heads, int head_dim, int band
) {
    int task = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    int lane = threadIdx.x % WARP;
    if (task >= rows * heads) return;
    int row = task / heads, head = task % heads;
    int group = heads / kv_heads, kv_head = head / group;
    int kv_dim = kv_heads * head_dim;
    int lo = row + 1 > band ? row + 1 - band : 0;
    int n = row - lo + 1;
    int prob_base = (head * rows + row) * band;
    int q_base = row * heads * head_dim + head * head_dim;
    float scale = rsqrtf((float)head_dim);
    float qv[MAX_LANE_ELEMS];
    for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
        int d = lane + i * WARP;
        qv[i] = d < head_dim ? q[q_base + d] : 0.0f;
    }
    float max_score = -3.402823466e+38F;
    for (int j = 0; j < n; ++j) {
        int kv_base = (lo + j) * kv_dim + kv_head * head_dim;
        float partial = 0.0f;
        for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
            int d = lane + i * WARP;
            if (d < head_dim) partial += qv[i] * k[kv_base + d];
        }
        float score = warp_sum(partial) * scale;
        if (lane == 0) probs[prob_base + j] = score;
        max_score = fmaxf(max_score, score);
    }
    __syncwarp();
    float sum = 0.0f;
    for (int j = lane; j < n; j += WARP) {
        float e = expf(probs[prob_base + j] - max_score);
        probs[prob_base + j] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    for (int j = lane; j < band; j += WARP)
        probs[prob_base + j] = j < n ? probs[prob_base + j] / sum : 0.0f;
    __syncwarp();
    float acc[MAX_LANE_ELEMS];
    for (int i = 0; i < MAX_LANE_ELEMS; ++i) acc[i] = 0.0f;
    for (int j = 0; j < n; ++j) {
        int kv_base = (lo + j) * kv_dim + kv_head * head_dim;
        float p = probs[prob_base + j];
        for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
            int d = lane + i * WARP;
            if (d < head_dim) acc[i] += p * v[kv_base + d];
        }
    }
    for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
        int d = lane + i * WARP;
        if (d < head_dim) output[q_base + d] = acc[i];
    }
}

// Attention backward in two passes, neither of which needs an atomic.
//
// Rows pass, one warp per (query row, head): d_q, and delta = sum_j p_j dp_j
// for the row, where dp_j = grad_out . v_j. The probabilities of a row sum
// to one, so delta is the one number the softmax backward needs from the
// whole row.
//
// Keys pass, one warp per (key, kv head): the warp owns that key's d_k and
// d_v and walks every query row and grouped head that attends to it, so each
// of them is a sum in registers written once. dp is recomputed from the key's
// value row, which the warp holds, so no per-key buffer is stored between
// the passes. Keys near the start have the most rows; they get the lowest
// task numbers so the longest warps start first.
extern "C" __global__ void attention_backward_rows(
    const float* grad_out, const float* q, const float* k, const float* v,
    const float* probs, float* grad_q, float* delta,
    int rows, int heads, int kv_heads, int head_dim, int band
) {
    int task = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    int lane = threadIdx.x % WARP;
    if (task >= rows * heads) return;
    int row = task / heads, head = task % heads;
    int group = heads / kv_heads, kv_head = head / group;
    int kv_dim = kv_heads * head_dim;
    int lo = row + 1 > band ? row + 1 - band : 0;
    int n = row - lo + 1;
    int prob_base = (head * rows + row) * band;
    int q_base = row * heads * head_dim + head * head_dim;
    float scale = rsqrtf((float)head_dim);
    float go[MAX_LANE_ELEMS], dq[MAX_LANE_ELEMS];
    for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
        int d = lane + i * WARP;
        go[i] = d < head_dim ? grad_out[q_base + d] : 0.0f;
        dq[i] = 0.0f;
    }
    float weighted_dp = 0.0f;
    for (int j = 0; j < n; ++j) {
        int kv_base = (lo + j) * kv_dim + kv_head * head_dim;
        float partial = 0.0f;
        for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
            int d = lane + i * WARP;
            if (d < head_dim) partial += go[i] * v[kv_base + d];
        }
        weighted_dp += probs[prob_base + j] * warp_sum(partial);
    }
    for (int j = 0; j < n; ++j) {
        int kv_base = (lo + j) * kv_dim + kv_head * head_dim;
        float partial = 0.0f;
        for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
            int d = lane + i * WARP;
            if (d < head_dim) partial += go[i] * v[kv_base + d];
        }
        float ds = probs[prob_base + j] * (warp_sum(partial) - weighted_dp);
        for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
            int d = lane + i * WARP;
            if (d < head_dim) dq[i] += ds * k[kv_base + d] * scale;
        }
    }
    for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
        int d = lane + i * WARP;
        if (d < head_dim) grad_q[q_base + d] = dq[i];
    }
    if (lane == 0) delta[head * rows + row] = weighted_dp;
}

// d_k and d_v are overwritten: every key is attended to by at least its own
// row, so every key is written.
extern "C" __global__ void attention_backward_keys(
    const float* grad_out, const float* q, const float* v,
    const float* probs, const float* delta, float* grad_k, float* grad_v,
    int rows, int heads, int kv_heads, int head_dim, int band
) {
    int task = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    int lane = threadIdx.x % WARP;
    if (task >= rows * kv_heads) return;
    int key = task / kv_heads, kv_head = task % kv_heads;
    int group = heads / kv_heads;
    int kv_dim = kv_heads * head_dim;
    int kv_base = key * kv_dim + kv_head * head_dim;
    int last = key + band - 1 < rows - 1 ? key + band - 1 : rows - 1;
    float scale = rsqrtf((float)head_dim);
    float vv[MAX_LANE_ELEMS], dk[MAX_LANE_ELEMS], dv[MAX_LANE_ELEMS];
    for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
        int d = lane + i * WARP;
        vv[i] = d < head_dim ? v[kv_base + d] : 0.0f;
        dk[i] = 0.0f;
        dv[i] = 0.0f;
    }
    for (int g = 0; g < group; ++g) {
        int head = kv_head * group + g;
        for (int row = key; row <= last; ++row) {
            int lo = row + 1 > band ? row + 1 - band : 0;
            float p = probs[(head * rows + row) * band + (key - lo)];
            int q_base = row * heads * head_dim + head * head_dim;
            float partial = 0.0f;
            for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
                int d = lane + i * WARP;
                if (d < head_dim) partial += grad_out[q_base + d] * vv[i];
            }
            float ds = p * (warp_sum(partial) - delta[head * rows + row]) * scale;
            for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
                int d = lane + i * WARP;
                if (d < head_dim) {
                    dv[i] += p * grad_out[q_base + d];
                    dk[i] += ds * q[q_base + d];
                }
            }
        }
    }
    for (int i = 0; i < MAX_LANE_ELEMS; ++i) {
        int d = lane + i * WARP;
        if (d < head_dim) {
            grad_k[kv_base + d] = dk[i];
            grad_v[kv_base + d] = dv[i];
        }
    }
}
