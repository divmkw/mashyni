#pragma once
#include "meshyni/rt_brdf.hpp"
namespace meshyni::rt {
// Infinite angular emitter: uniform cone in solid angle. axis must be unit
// length. Pass 1-cos(half_angle) calculated on host using 2*sin(half_angle/2)^2
// (stable for tiny sources). 0 = legacy delta sun, no RNG draws or
// normalization. Valid support 0..1 = zero to hemisphere. Intensity denotes
// total incident radiance integrated over solid angle, so callers average
// rather than multiply by cone size.
MESHYNI_HD F3 sample_directional_cone(F3 axis, float one_minus_cos,
                                      unsigned &state) {
  if (!(one_minus_cos > 0.f))
    return axis;
  const float t = clamp01(one_minus_cos) * rng(state);
  const float z = 1.f - t, r = sqrtf(fmaxf(0.f, t * (2.f - t)));
  const float phi = 2.f * pi * rng(state);
  F3 tangent, bitangent;
  make_basis(axis, tangent, bitangent);
  return tangent * (r * cosf(phi)) + bitangent * (r * sinf(phi)) + axis * z;
}
MESHYNI_HD float directional_cone_solid_angle(float one_minus_cos) {
  return 2.f * pi * clamp01(one_minus_cos);
}
} // namespace meshyni::rt
