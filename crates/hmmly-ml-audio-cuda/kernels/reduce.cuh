#pragma once
// The one reduction over the threads of a block, for both kernel files.

// The largest (with LARGEST) or the sum, over the block's threads, of each of
// the N values, given to all of them. shared has N * blockDim.x elements.
template <bool LARGEST, int N, typename T>
__device__ __forceinline__ void reduce(T* shared, T (&values)[N]) {
    const int me = threadIdx.x, width = blockDim.x;
    for (int n = 0; n < N; ++n) shared[n * width + me] = values[n];
    __syncthreads();
    for (int step = width / 2; step > 0; step /= 2) {
        if (me < step) {
            for (int n = 0; n < N; ++n) {
                T* lane = shared + n * width;
                lane[me] = LARGEST ? fmax(lane[me], lane[me + step]) : lane[me] + lane[me + step];
            }
        }
        __syncthreads();
    }
    for (int n = 0; n < N; ++n) values[n] = shared[n * width];
    __syncthreads();  // shared may be written again
}

// The same for one value.
template <bool LARGEST, typename T>
__device__ __forceinline__ T reduce(T* shared, T mine) {
    T values[1] = {mine};
    reduce<LARGEST, 1>(shared, values);
    return values[0];
}
