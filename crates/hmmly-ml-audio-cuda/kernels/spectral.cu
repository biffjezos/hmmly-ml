// The Spectral model's kernels. `hmmly_ml_audio::spectral::cpu` is the
// reference; `shape.rs` checks every index before a launch.

__device__ unsigned int hash_u32(unsigned int x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

#define TAU 6.28318530718f

// One thread per value of a frame: the running mean.
extern "C" __global__ void spectral_mean(
    float* output, const float* frames, const float* old_mean,
    int frame_count, int bins, int old_count
) {
    int bin = blockIdx.x * blockDim.x + threadIdx.x;
    if (bin >= bins) return;
    float sum = old_mean[bin] * (float)old_count;
    for (int f = 0; f < frame_count; ++f) sum += frames[f * bins + bin];
    output[bin] = sum / (float)(old_count + frame_count);
}

// One thread per sampled pair of adjacent frames.
extern "C" __global__ void spectral_transitions(
    float* output, const float* frames,
    int frame_count, int bins, int stride, int pair_count
) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pair_count) return;
    int first = pair * stride;
    int second = first + 1;
    if (second >= frame_count) return;
    float max_a = 1e-6f;
    float max_b = 1e-6f;
    for (int b = 0; b < bins; ++b) {
        max_a = fmaxf(max_a, frames[first * bins + b]);
        max_b = fmaxf(max_b, frames[second * bins + b]);
    }
    for (int b = 0; b < bins; ++b) {
        float a = frames[first * bins + b] / max_a;
        float c = frames[second * bins + b] / max_b;
        output[pair * bins + b] = (a + c) * 0.5f;
    }
}

// One thread per generated coefficient.
extern "C" __global__ void spectral_spectra(
    float* output, const float* mean, const float* transitions,
    int bins, int frame_count, int transition_count, float temperature
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= frame_count * bins) return;
    int frame = index / bins;
    int bin = index % bins;
    float value = mean[bin];
    if (transition_count > 0) {
        unsigned int seed = (unsigned int)frame + 12345u;
        int a = (int)(hash_u32(seed) % (unsigned int)transition_count);
        int b = (int)(hash_u32(seed + 98765u) % (unsigned int)transition_count);
        value = transitions[a * bins + bin] * 0.92f
              + transitions[b * bins + bin] * 0.08f * temperature;
    }
    float envelope = fmaxf(mean[bin], 0.0f);
    output[index] = fmaxf(value, 0.0f) * (0.2f + fminf(envelope, 3.0f) * 0.8f);
}

// Inverse transform and overlap-add of the samples [start, start + count),
// one thread per sample.
extern "C" __global__ void spectral_synthesis(
    float* output, const float* spectra,
    int bins, int frame_count, int nfft, int hop, int start, int count
) {
    int offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= count) return;
    int sample = start + offset;
    int first_frame = max(0, (sample - nfft + 1) / hop);
    int last_frame = min(sample / hop, frame_count - 1);
    float sum = 0.0f;
    float normalization = 0.0f;
    for (int frame = first_frame; frame <= last_frame; ++frame) {
        int position = sample - frame * hop;
        if (position < 0 || position >= nfft) continue;
        float value = 0.0f;
        for (int k = 0; k < bins; ++k) {
            unsigned int seed =
                (unsigned int)frame * 104729u + (unsigned int)k * 7919u + 1u;
            float phase = (float)hash_u32(seed) / 4294967295.0f * TAU;
            float angle = TAU * (float)k * (float)position / (float)nfft + phase;
            value += spectra[frame * bins + k] * cosf(angle);
        }
        value /= (float)bins;
        float window = 0.5f - 0.5f * cosf(TAU * (float)position / (float)(nfft - 1));
        sum += value * window;
        normalization += window * window;
    }
    output[sample] = normalization > 1e-6f ? sum / normalization : 0.0f;
}
