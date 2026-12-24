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
#elif defined(REAL_BF16)
typedef unsigned short real;
__device__ __forceinline__ float load(real v) {
    union { float f; unsigned u; } bits;
    bits.u = (unsigned)v << 16;
    return bits.f;
}
__device__ __forceinline__ real store(float v) { return narrow(v, 1); }
#else
typedef float real;
__device__ __forceinline__ float load(real v) { return v; }
__device__ __forceinline__ real store(float v) { return v; }
#endif
