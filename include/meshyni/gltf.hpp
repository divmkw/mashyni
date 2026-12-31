#pragma once
#include "meshyni/scene.hpp"
#include <filesystem>

namespace meshyni {
// Read a static glTF 2.0 JSON or GLB scene. Throws std::runtime_error on
// malformed data and unsupported features. No network or subprocesses.
Scene import_gltf(const std::filesystem::path &asset);
} // namespace meshyni
