#pragma once
#include "meshyni/scene.hpp"
#include <filesystem>
namespace meshyni {
// Native JSON v1. Metres, right-handed, +Y up, column-major matrices.
// save_scene validates before replacing a regular output file; load_scene reads
// only this file (never dereferences texture references). Invalid content throws.
void save_scene(const Scene&, const std::filesystem::path&);
Scene load_scene(const std::filesystem::path&);
}
