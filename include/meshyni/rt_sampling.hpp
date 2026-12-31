#pragma once
#include "meshyni/rt_brdf.hpp"

namespace meshyni::rt {

// All coordinates are relative to the pixel's upper-left corner, in [0,1).
// Same two RNG draws as legacy, also when rejecting unsupported arguments.
MESHYNI_HD F2 camera_jitter(unsigned sample_index, unsigned total_samples,
                            unsigned& state, int sampling_mode) {
    const float u = rng(state);
    const float v = rng(state);
    if (sampling_mode != 1 || total_samples < 2 || total_samples > 128 ||
        sample_index >= total_samples) return {u,v};

    // For square/power-of-two counts make a regular near-square grid:
    // 16 -> 4x4, 32 -> 8x4, 64 -> 8x8, 128 -> 16x8.
    unsigned rows;
    if ((total_samples & (total_samples-1u)) == 0u) {
        rows = total_samples >= 64u ? 8u : total_samples >= 16u ? 4u :
               total_samples >= 4u ? 2u : 1u;
    } else {
        rows = static_cast<unsigned>(sqrtf(static_cast<float>(total_samples)));
    }
    // A truncated rectangular grid biases the last partial row. Instead, put
    // q+1 cells in each of the first r rows and q in each remaining row;
    // with c columns row height is c/N. Every cell has area (1/c)*(c/N)=1/N.
    // This is exact for primes too, with no shared scramble seed or permutation
    // needed. Unbiased for full N-sample pixel estimates, NOT arbitrary prefixes.
    const unsigned q = total_samples / rows;
    const unsigned r = total_samples - q*rows;
    const unsigned split = (q+1u)*r;
    const bool wide = sample_index < split;
    const unsigned c = wide ? q+1u : q;
    const unsigned col = (wide ? sample_index : sample_index-split) % c;
    const unsigned first = sample_index-col;
    const float x = (static_cast<float>(col)+u)/static_cast<float>(c);
    const float y = (static_cast<float>(first)+static_cast<float>(c)*v)/
                    static_cast<float>(total_samples);
    // A high 24-bit draw added to an integer can round to the pixel boundary.
    constexpr float last = 0x1.fffffep-1f;
    return {x < 1.f ? x : last, y < 1.f ? y : last};
}

} // namespace meshyni::rt
