// The tiled matrix product:
//   y[rows, cols] = op(a) * op(b), where op(a) is [rows, inner] and op(b) is
//   [inner, cols]; ta and tb say that the stored matrix is the transpose.
// A block computes an MM_BM x MM_BN tile of y with MM_THREADS threads, each
// owning an MM_TM x MM_TN patch in registers, and takes MM_BK of the inner
// size at a time through shared memory. The entry file defines MM_BM, MM_BN,
// MM_BK, MM_TM and MM_TN, and MM_ASYNC to copy the next tile into shared
// memory (cp.async, sm_80 and newer) while the current one is multiplied.
// Only f32 can be copied that way: half storage converts as it loads.

#define MM_THREADS ((MM_BM / MM_TM) * (MM_BN / MM_TN))
#if defined(MM_ASYNC) && !defined(REAL_HALF)
#define MM_STAGES 2
#else
#define MM_STAGES 1
#endif

#if MM_STAGES == 2
__device__ __forceinline__ void mm_copy(float* shared, const float* global) {
    unsigned address = (unsigned)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(address), "l"(global));
}
__device__ __forceinline__ void mm_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void mm_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void mm_wait_one() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
#else
__device__ __forceinline__ void mm_copy(float* shared, const real* global) {
    *shared = load(*global);
}
#endif

// Fills the tile's part of both factors for the inner positions from k0 on.
// The faster-moving index follows whichever stride of a factor is 1, so
// neighbouring threads read neighbouring addresses.
__device__ __forceinline__ void mm_load(
    const real* __restrict__ a, const real* __restrict__ b,
    int rows, int inner, int cols, int ta, int tb, int k0,
    float (*as)[MM_BM], float (*bs)[MM_BN]
) {
    const int m0 = blockIdx.y * MM_BM, n0 = blockIdx.x * MM_BN;
    for (int i = threadIdx.x; i < MM_BM * MM_BK; i += MM_THREADS) {
        const int mm = ta ? i % MM_BM : i / MM_BK, kk = ta ? i / MM_BM : i % MM_BK;
        const int m = m0 + mm, k = k0 + kk;
        if (m < rows && k < inner)
            mm_copy(&as[kk][mm], &a[ta ? (size_t)k * rows + m : (size_t)m * inner + k]);
        else
            as[kk][mm] = 0.0f;
    }
    for (int i = threadIdx.x; i < MM_BK * MM_BN; i += MM_THREADS) {
        const int kk = tb ? i % MM_BK : i / MM_BN, nn = tb ? i / MM_BK : i % MM_BN;
        const int k = k0 + kk, n = n0 + nn;
        if (k < inner && n < cols)
            mm_copy(&bs[kk][nn], &b[tb ? (size_t)n * inner + k : (size_t)k * cols + n]);
        else
            bs[kk][nn] = 0.0f;
    }
}

extern "C" __global__ void __launch_bounds__(MM_THREADS) matmul(
    const real* __restrict__ a, const real* __restrict__ b, real* __restrict__ y,
    int rows, int inner, int cols, int ta, int tb
) {
    __shared__ float as[MM_STAGES][MM_BK][MM_BM];
    __shared__ float bs[MM_STAGES][MM_BK][MM_BN];
    const int tr = threadIdx.x / (MM_BN / MM_TN), tc = threadIdx.x % (MM_BN / MM_TN);
    float acc[MM_TM][MM_TN] = {};

    int stage = 0;
#if MM_STAGES == 2
    mm_load(a, b, rows, inner, cols, ta, tb, 0, as[0], bs[0]);
    mm_commit();
#endif
    for (int k0 = 0; k0 < inner; k0 += MM_BK) {
#if MM_STAGES == 2
        if (k0 + MM_BK < inner) {
            mm_load(a, b, rows, inner, cols, ta, tb, k0 + MM_BK, as[stage ^ 1], bs[stage ^ 1]);
            mm_commit();
            mm_wait_one();
        } else {
            mm_wait_all();
        }
#else
        mm_load(a, b, rows, inner, cols, ta, tb, k0, as[0], bs[0]);
#endif
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < MM_BK; ++kk) {
            float left[MM_TM], right[MM_TN];
            #pragma unroll
            for (int i = 0; i < MM_TM; ++i) left[i] = as[stage][kk][tr * MM_TM + i];
            #pragma unroll
            for (int j = 0; j < MM_TN; ++j) right[j] = bs[stage][kk][tc * MM_TN + j];
            #pragma unroll
            for (int i = 0; i < MM_TM; ++i)
                #pragma unroll
                for (int j = 0; j < MM_TN; ++j) acc[i][j] += left[i] * right[j];
        }
        __syncthreads();
        stage ^= MM_STAGES - 1;
    }
    #pragma unroll
    for (int i = 0; i < MM_TM; ++i) {
        const int m = blockIdx.y * MM_BM + tr * MM_TM + i;
        if (m >= rows) continue;
        #pragma unroll
        for (int j = 0; j < MM_TN; ++j) {
            const int n = blockIdx.x * MM_BN + tc * MM_TN + j;
            if (n < cols) y[(size_t)m * cols + n] = store(acc[i][j]);
        }
    }
}
