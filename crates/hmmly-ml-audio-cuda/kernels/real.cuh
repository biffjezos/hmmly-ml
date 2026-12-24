#pragma once
// The type weights, rows and gradients are stored in: float, or with REAL_F16
// or REAL_BF16 the bits of a 16-bit float. Kernels read stored values with
// load and write them with store; all arithmetic is in float.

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

#if defined(REAL_F16)
typedef unsigned short real;
__device__ __forceinline__ float load(real v) {
    union { float f; unsigned u; } bits;
    const unsigned sign = (unsigned)(v & 0x8000u) << 16;
    const unsigned exponent = (v >> 10) & 0x1fu, mantissa = v & 0x3ffu;
    if (exponent == 0) {
        bits.f = mantissa * 5.9604644775390625e-8f;  // 2^-24
        bits.u |= sign;
    } else {
        bits.u = sign | ((exponent == 31 ? 255u : exponent + 112u) << 23) | (mantissa << 13);
    }
    return bits.f;
}
__device__ __forceinline__ real store(float v) { return narrow(v, 0); }
#define REAL_HALF
#elif defined(REAL_BF16)
typedef unsigned short real;
__device__ __forceinline__ float load(real v) {
    union { float f; unsigned u; } bits;
    bits.u = (unsigned)v << 16;
    return bits.f;
}
__device__ __forceinline__ real store(float v) { return narrow(v, 1); }
#define REAL_HALF
#else
typedef float real;
__device__ __forceinline__ float load(real v) { return v; }
__device__ __forceinline__ real store(float v) { return v; }
#endif

#ifdef REAL_HALF
// v rounded to one of its two neighbours, the farther from zero as often as
// its place between them says, so that steps below half a unit in the last
// place still move a stored value. The draw is SplitMix64's first f32 of the
// seed, as in the CPU reference (hmmly-ml-llm-ops number::unit).
__device__ __forceinline__ real store_stochastic(float v, unsigned long long seed) {
    real bits = store(v);
    const float nearest = load(bits);
    if (nearest == v || !(fabsf(v) < 3.4e38f)) return bits;
    if (fabsf(nearest) > fabsf(v)) --bits;  // the neighbour towards zero
    const float low = load(bits), high = load((real)(bits + 1));
    unsigned long long z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    const float unit = (float)(z >> 40) / 16777216.0f;
    if (fabsf(high) < 3.4e38f && unit < fabsf(v - low) / fabsf(high - low)) ++bits;
    return bits;
}
#endif
