#pragma once
#include "meshyni/scene.hpp"
#include <filesystem>

namespace meshyni {
// Imports static polygon meshes from a local OBJ and its in-tree MTL files.
// Geometry is not axis-converted or scaled. Throws std::runtime_error on
// malformed/unsupported data, limits, or escaping resource references.
Scene import_obj(const std::filesystem::path& path);
}
