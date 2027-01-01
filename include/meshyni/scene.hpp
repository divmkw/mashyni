#pragma once
#include "meshyni/core.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace meshyni {
// Right-handed coordinates, +Y up, metres. Column-major matrices multiply
// column vectors; a node's world transform is parent_world * local.
struct Vec2 { double x{}, y{}; };
struct Mat4 {
    std::array<double, 16> m{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
};
Mat4 multiply(const Mat4&, const Mat4&);
Mat4 translation(Vec3);
Vec3 transform_point(const Mat4&, Vec3);
Vec3 transform_vector(const Mat4&, Vec3);

struct Vec4 { double x{}, y{}, z{}, w{1}; };
// A missing tangent is distinct from a provided tangent; w is handedness (+/-1).
struct Vertex { Vec3 position{}, normal{}; Vec2 uv{}; std::optional<Vec4> tangent{}; };
struct Material {
    std::string name;
    Vec3 base_color{0.7,0.7,0.7};
    double metallic{0}, roughness{0.6};
    std::string base_color_texture;
    std::string normal_texture{}; // optional linear RGB tangent-space data, +Y along increasing V
    double anisotropy{0}; // [0,1], broad microfacet slope along UV-U; zero = isotropic
    int optical_model{0}; // 0 legacy GGX; 1 coated tissue sheet; 2 smooth dielectric boundary
    double ior{1.4}, tissue_thickness_mm{1.0}, tissue_transmission{0}, melanin{0}, hemoglobin{0};
};
struct Mesh {
    std::string name;
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices;
    std::size_t material{0};
};
struct Node {
    std::string name;
    int parent{-1}; // -1 means root; parents need not precede children.
    Mat4 local{};
    std::vector<std::size_t> meshes;
};
struct Camera {
    Vec3 position{3,2,4}, target{0,0,0}, up{0,1,0};
    double fov_y_degrees{45};
};
struct Light {
    Vec3 direction{-1,-2,-1}, color{1,1,1}; // direction of light travel
    double intensity{2};
    double angular_radius_degrees{0}; // infinite directional emitter cone, 0 = delta sun
};
struct NamedLight { std::string id; Light light; };
inline constexpr std::size_t max_additional_lights = 2;
struct Scene {
    std::vector<Material> materials;
    std::vector<Mesh> meshes;
    std::vector<Node> nodes;
    Camera camera;
    Light light; // primary directional light; implicit reserved ID "key"
    std::vector<NamedLight> additional_lights{}; // stable authored order; up to two fill/rim emitters
};
struct Bounds { Vec3 min, max; };
// Throws std::runtime_error for invalid parents, cycles or non-affine transforms.
std::vector<Mat4> world_transforms(const Scene&);
// AABB of instantiated, indexed triangles in world space; throws if no geometry.
Bounds scene_bounds(const Scene&);
// Empty scenes are valid. An 8,000,000 expanded-triangle budget prevents abusive
// instance multiplication on the CPU preview target. Throws std::runtime_error.
void validate_scene(const Scene&);
} // namespace meshyni
