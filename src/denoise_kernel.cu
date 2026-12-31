// No libdevice/toolkit. ABI: little-endian three contiguous float32 channels.
struct Pixel {
  float x, y, z;
};
extern "C" __attribute__((global)) void
meshyni_denoise(const Pixel *src, Pixel *dst, unsigned w, unsigned h,
                int radius, float sd, float cd, float strength) {
  unsigned thread, block, blocksize;
  asm("mov.u32 %0, %%tid.x;" : "=r"(thread));
  asm("mov.u32 %0, %%ctaid.x;" : "=r"(block));
  asm("mov.u32 %0, %%ntid.x;" : "=r"(blocksize));
  const unsigned id = block * blocksize + thread;
  if (id >= w * h)
    return;
  const int x = id % w, y = id / w;
  const Pixel p = src[id];
  float sx = 0, sy = 0, sz = 0, total = 0;
  for (int j = -radius; j <= radius; ++j) {
    if (y + j < 0 || y + j >= int(h))
      continue;
    for (int i = -radius; i <= radius; ++i) {
      if (x + i < 0 || x + i >= int(w))
        continue;
      const Pixel q = src[(y + j) * int(w) + x + i];
      const float dx = q.x - p.x, dy = q.y - p.y, dz = q.z - p.z;
      const float power2 =
          1.44269504089f *
          (sd * float(i * i + j * j) + cd * (dx * dx + dy * dy + dz * dz));
      float weight;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(weight) : "f"(power2));
      // Center-relative sum avoids overflowing RGBA32F on bright flat inputs.
      sx += weight * dx;
      sy += weight * dy;
      sz += weight * dz;
      total += weight;
    }
  }
  const float k = strength / total;
  dst[id] = {p.x + k * sx, p.y + k * sy, p.z + k * sz};
}
