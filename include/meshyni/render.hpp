#pragma once
#include "meshyni/scene.hpp"
#include <filesystem>

namespace meshyni {
struct RenderSettings { unsigned width{320}, height{240}; };
// Single-sample deterministic CPU reference rasterizer. Writes an RGB8 sRGB P6
// PPM. At most 4096 per axis / 4 Mi pixels. Camera near plane is 1 mm.
void render_ppm(const Scene&, const std::filesystem::path&, const RenderSettings& = {});
} // namespace meshyni
