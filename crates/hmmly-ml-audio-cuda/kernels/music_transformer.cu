// Music Transformer kernels for inference and training, fp32. Matrices are row-major.
// The one code path runs on every class from Pascal (sm_60) on; block sizes are tuned for Pascal.
// No includes: NVRTC provides exp and sqrt.

#define TILE 16
#define KSTEP 32
#define ATT_BLOCK 256

// y[rows, cols] = op(a) * op(b), where op(a) is [rows, inner] and op(b) is
// [inner, cols]; ta and tb say that the stored matrix is the transpose.
extern "C" __global__ void matmul(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ y,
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
                ? a[ta ? (size_t)k * rows + gr : (size_t)gr * inner + k] : 0.0f;
            bs[row][col] = (gc < cols && k < inner)
                ? b[tb ? (size_t)gc * inner + k : (size_t)k * cols + gc] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < KSTEP; ++k) sum += as[tr][k] * bs[tc][k];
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
// inverse turns the other way, which is the gradient of the rotation.
extern "C" __global__ void rope(float* __restrict__ v, int rows, int heads,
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
    float* h = v + head * head_dim;
    const float left = h[i], right = h[i + half];
    h[i] = left * c - right * s;
    h[i + half] = right * c + left * s;
}

// Causal attention of the rows [past, past + rows) against cached keys and
// values [0, past + rows). One block per (row, head); a single pass with a
// running maximum. head_dim <= ATT_BLOCK. The grid is (rows, heads). Each
// (row, head) also gets three values in stats: the largest score, the sum of
// the exponentials below it and, for the backward pass, a third.
extern "C" __global__ void attention(const float* __restrict__ q,
                                     const float* __restrict__ keys,
                                     const float* __restrict__ values,
                                     float* __restrict__ out,
                                     float* __restrict__ stats,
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
    if (me == 0) {
        stats[((size_t)row * heads + head) * 3] = high;
        stats[((size_t)row * heads + head) * 3 + 1] = total;
        shared[0] = total;
    }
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

// Training. Attention is causal over the rows [0, rows) of one chunk; the
// probabilities are computed again rather than kept.

// The gradient at the queries. Also fills the third stat: out . d_out. The
// grid is (rows, heads).
extern "C" __global__ void attention_dq(const float* __restrict__ q,
                                        const float* __restrict__ keys,
                                        const float* __restrict__ values,
                                        const float* __restrict__ out,
                                        const float* __restrict__ d_out,
                                        float* __restrict__ stats,
                                        float* __restrict__ dq,
                                        int heads, int head_dim) {
    __shared__ float shared[ATT_BLOCK];
    const int row = blockIdx.x, head = blockIdx.y, me = threadIdx.x;
    const int width = heads * head_dim;
    const size_t at = (size_t)row * width + head * head_dim;
    const size_t stat = ((size_t)row * heads + head) * 3;
    const float high = stats[stat], total = stats[stat + 1];
    const float scale = rsqrtf((float)head_dim);
    float centre = 0.0f;
    for (int d = 0; d < head_dim; ++d) centre += out[at + d] * d_out[at + d];
    float acc = 0.0f;
    for (int base = 0; base <= row; base += ATT_BLOCK) {
        const int count = min(ATT_BLOCK, row + 1 - base);
        if (me < count) {
            const size_t other = (size_t)(base + me) * width + head * head_dim;
            float dot = 0.0f, pull = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += q[at + d] * keys[other + d];
                pull += values[other + d] * d_out[at + d];
            }
            shared[me] = expf(dot * scale - high) / total * (pull - centre);
        }
        __syncthreads();
        if (me < head_dim) {
            for (int j = 0; j < count; ++j)
                acc += shared[j] * keys[(size_t)(base + j) * width + head * head_dim + me];
        }
        __syncthreads();
    }
    if (me == 0) stats[stat + 2] = centre;
    if (me < head_dim) dq[at + me] = acc * scale;
}

// The gradients at one key and value: over the queries from its row on. Needs
// the stats attention_dq completed. The grid is (rows, heads).
extern "C" __global__ void attention_dkv(const float* __restrict__ q,
                                         const float* __restrict__ keys,
                                         const float* __restrict__ values,
                                         const float* __restrict__ d_out,
                                         const float* __restrict__ stats,
                                         float* __restrict__ dk,
                                         float* __restrict__ dv,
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
                dot += q[other + d] * keys[at + d];
                pull += values[at + d] * d_out[other + d];
            }
            const float p = expf(dot * scale - stats[stat]) / stats[stat + 1];
            to_value[me] = p;
            to_key[me] = p * (pull - stats[stat + 2]) * scale;
        }
        __syncthreads();
        if (me < head_dim) {
            for (int j = 0; j < count; ++j) {
                const size_t other = (size_t)(base + j) * width + head * head_dim + me;
                value_sum += to_value[j] * d_out[other];
                key_sum += to_key[j] * q[other];
            }
        }
        __syncthreads();
    }
    if (me < head_dim) {
        dk[at + me] = key_sum;
        dv[at + me] = value_sum;
    }
}

// The gradient of rms_norm at x, and in per_row each row's part of the gain's
// gradient.
extern "C" __global__ void rms_norm_bwd(const float* __restrict__ dy,
                                        const float* __restrict__ x,
                                        const float* __restrict__ gain,
                                        float* __restrict__ dx,
                                        float* __restrict__ per_row,
                                        int rows, int dim, float eps) {
    __shared__ float squares[ATT_BLOCK];
    __shared__ float dots[ATT_BLOCK];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const size_t at = (size_t)row * dim;
    float square = 0.0f, dot = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        square += x[at + i] * x[at + i];
        dot += dy[at + i] * gain[i] * x[at + i];
    }
    squares[threadIdx.x] = square;
    dots[threadIdx.x] = dot;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) {
            squares[threadIdx.x] += squares[threadIdx.x + step];
            dots[threadIdx.x] += dots[threadIdx.x + step];
        }
        __syncthreads();
    }
    const float n = rsqrtf(squares[0] / dim + eps);
    const float back = n * n * n / dim * dots[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dx[at + i] = n * gain[i] * dy[at + i] - back * x[at + i];
        per_row[at + i] = dy[at + i] * x[at + i] * n;
    }
}

// y[c] = the sum of column c of x[rows, cols].
extern "C" __global__ void sum_rows(const float* __restrict__ x, float* __restrict__ y,
                                    int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float sum = 0.0f;
    for (int r = 0; r < rows; ++r) sum += x[(size_t)r * cols + c];
    y[c] = sum;
}

// The gradients of swiglu at gate and up.
extern "C" __global__ void swiglu_bwd(const float* __restrict__ dy,
                                      const float* __restrict__ gate,
                                      const float* __restrict__ up,
                                      float* __restrict__ d_gate,
                                      float* __restrict__ d_up, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    const float s = 1.0f / (1.0f + expf(-gate[i]));
    d_gate[i] = dy[i] * up[i] * (s + gate[i] * s * (1.0f - s));
    d_up[i] = dy[i] * gate[i] * s;
}

// Cross entropy of each row of logits[rows, vocab] against its target, times
// the row's weight: the losses and the gradient at the logits. One block per
// row.
extern "C" __global__ void cross_entropy(const float* __restrict__ logits,
                                         const float* __restrict__ targets,
                                         const float* __restrict__ weights,
                                         float* __restrict__ d_logits,
                                         float* __restrict__ losses,
                                         int rows, int vocab) {
    __shared__ float partial[ATT_BLOCK];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* in = logits + (size_t)row * vocab;
    float high = -3.4e38f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) high = fmaxf(high, in[i]);
    partial[threadIdx.x] = high;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (threadIdx.x < step)
            partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + step]);
        __syncthreads();
    }
    high = partial[0];
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) sum += expf(in[i] - high);
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) partial[threadIdx.x] += partial[threadIdx.x + step];
        __syncthreads();
    }
    sum = partial[0];
    const int target = (int)targets[row];
    const float weight = weights[row];
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float p = expf(in[i] - high) / sum;
        d_logits[(size_t)row * vocab + i] = weight * (p - (i == target ? 1.0f : 0.0f));
    }
    if (threadIdx.x == 0) losses[row] = weight * (logf(sum) + high - in[target]);
}

// partial[block] = the sum of squares of the block's stretch of x.
extern "C" __global__ void squares(const float* __restrict__ x,
                                   float* __restrict__ partial, int len, int stretch) {
    __shared__ float shared[ATT_BLOCK];
    const long long start = (long long)blockIdx.x * stretch;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < stretch && start + i < len; i += blockDim.x)
        sum += x[start + i] * x[start + i];
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) shared[threadIdx.x] += shared[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = shared[0];
}

// One AdamW step with the gradient scaled by clip; c1 and c2 are the bias
// corrections.
extern "C" __global__ void adamw(float* __restrict__ w, const float* __restrict__ g,
                                 float* __restrict__ m, float* __restrict__ v,
                                 int len, float rate, float clip, float c1, float c2,
                                 float beta1, float beta2, float eps, float decay) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    const float grad = g[i] * clip;
    m[i] = beta1 * m[i] + (1.0f - beta1) * grad;
    v[i] = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    w[i] = w[i] * (1.0f - rate * decay) - rate * (m[i] / c1) / (sqrtf(v[i] / c2) + eps);
}

// The bits of v rounded to the nearest 16-bit float (ties to even), or with
// brain to the nearest bfloat16. CUDA's own __float2half and __float2bfloat16
// are in headers that NVRTC finds only with the toolkit's include path.
__device__ __forceinline__ unsigned short narrow(float v, int brain) {
    union { float f; unsigned u; } bits;
    bits.f = v;
    unsigned u = bits.u;
    if (brain) {
        if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
        return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    const unsigned sign = (u >> 16) & 0x8000u;
    u &= 0x7fffffffu;
    if (u >= 0x47800000u) return (unsigned short)(sign | (u > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (u < 0x38800000u) {
        // Adding 0.5 leaves v in units of 2^-24 in the low bits.
        bits.u = u;
        bits.f += 0.5f;
        return (unsigned short)(sign | (bits.u - 0x3f000000u));
    }
    u += 0xc8000000u + 0xfffu + ((u >> 13) & 1u);
    return (unsigned short)(sign | (u >> 13));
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
    shared[me] = high;
    __syncthreads();
    for (int step = ATT_BLOCK / 2; step > 0; step /= 2) {
        if (me < step) shared[me] = fmaxf(shared[me], shared[me + step]);
        __syncthreads();
    }
    high = shared[0];
    __syncthreads();
    float total = 0.0f;
    for (int i = me; i < count; i += ATT_BLOCK) {
        line[i] = expf(line[i] * scale - high);
        total += line[i];
    }
    shared[me] = total;
    __syncthreads();
    for (int step = ATT_BLOCK / 2; step > 0; step /= 2) {
        if (me < step) shared[me] += shared[me + step];
        __syncthreads();
    }
    for (int i = me; i < seen; i += ATT_BLOCK) line[i] = i < count ? line[i] / shared[0] : 0.0f;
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
