#pragma once
#include "meshyni/core.hpp"
#include "meshyni/rig.hpp"
#include "meshyni/scene.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace meshyni::physics::cloth {

// Resource budgets enforced by validation (throws std::invalid_argument on exceed).
inline constexpr std::size_t kMaxParticles = 200'000;
inline constexpr std::size_t kMaxTriangles = 500'000;
inline constexpr std::size_t kMaxTetrahedra = 500'000;
inline constexpr std::size_t kMaxConstraints = 2'000'000;
inline constexpr std::size_t kMaxColliderTriangles = 500'000;
inline constexpr std::size_t kMaxColliders = 4096;
inline constexpr unsigned kMaxSubsteps = 512;
inline constexpr unsigned kMaxSolverIterations = 64;
inline constexpr double kMaxDt = 10.0;

// Analytic colliders in RH +Y up world space (metres).
struct PlaneCollider {
    Vec3 point{0.0, 0.0, 0.0};
    Vec3 normal{0.0, 1.0, 0.0};
    double friction{0.5};
};

struct SphereCollider {
    Vec3 center{0.0, 0.0, 0.0};
    double radius{0.5};
    double friction{0.5};
};

struct CapsuleCollider {
    Vec3 a{0.0, 0.0, 0.0};
    Vec3 b{0.0, 1.0, 0.0};
    double radius{0.25};
    double friction{0.5};
};

struct BoxCollider {
    Vec3 center{0.0, 0.0, 0.0};
    Vec3 half_extents{0.5, 0.5, 0.5};
    Vec4 rotation{0.0, 0.0, 0.0, 1.0}; // xyzw unit quaternion
    double friction{0.5};
};

// Triangle-mesh collider backed by a deterministic BVH and angle-weighted
// Baerentzen-Aanaes pseudo-normals (per welded position component) for
// point-triangle and edge-triangle clearance, friction, and thickness offset.
struct TriangleMeshCollider {
    struct Triangle {
        std::uint32_t a{}, b{}, c{};
        std::uint32_t component{0};
        Vec3 face_normal{};
        Vec3 edge_normal_ab{}, edge_normal_bc{}, edge_normal_ca{};
        Vec3 pseudo_a{}, pseudo_b{}, pseudo_c{};
        Bounds bounds{};
    };
    struct BvhNode {
        Bounds bounds{};
        std::uint32_t left{}, right{};
        std::uint32_t first{}, count{};
        bool is_leaf() const noexcept { return count > 0; }
    };

    std::vector<Vec3> vertices;
    std::vector<Triangle> triangles;
    std::vector<std::uint32_t> tri_order;
    std::vector<BvhNode> bvh_nodes;
    std::vector<bool> component_closed;
    bool closed_manifold{false};
    double friction{0.5};

    // Preserved optional scene snapshot when built from a posed Scene.
    Scene source_scene{};
    bool has_source_scene{false};

    // Build collider from a single static mesh (transformed by world matrix).
    static TriangleMeshCollider from_mesh(const Mesh& mesh, const Mat4& world = Mat4{}, double friction = 0.5);
    // Build collider from a world-transformed scene (e.g., rig.hpp::bake_pose output).
    static TriangleMeshCollider from_scene(const Scene& scene, double friction = 0.5);
    // Convenience: evaluate rig.hpp::bake_pose(asset, pose) and build collider.
    static TriangleMeshCollider from_posed_asset(const AnimatedAsset& asset, const Pose& pose, double friction = 0.5);
};

struct CollisionWorld {
    std::vector<PlaneCollider> planes;
    std::vector<SphereCollider> spheres;
    std::vector<CapsuleCollider> capsules;
    std::vector<BoxCollider> boxes;
    std::vector<TriangleMeshCollider> meshes;

    void add_plane(const PlaneCollider& p);
    void add_sphere(const SphereCollider& s);
    void add_capsule(const CapsuleCollider& c);
    void add_box(const BoxCollider& b);
    void add_mesh(const Mesh& mesh, const Mat4& world = Mat4{}, double friction = 0.5);
    void add_scene(const Scene& scene, double friction = 0.5);
    void add_posed_asset(const AnimatedAsset& asset, const Pose& pose, double friction = 0.5);

    void validate() const;
};

struct DistanceConstraint {
    std::uint32_t i{}, j{};
    double rest_length{};
    double compliance{}; // m/N (0 = infinitely stiff)
    bool is_shear{false};
};

struct BendingConstraint {
    // Shared edge (a, b) between triangles (a, b, c) and (b, a, d).
    std::uint32_t a{}, b{}, c{}, d{};
    double rest_angle{}; // signed dihedral angle in (-pi, pi]
    double rest_area_sum{};
    double rest_edge_len_sq{};
    double compliance{};
};

struct Tetrahedron {
    std::uint32_t i0{}, i1{}, i2{}, i3{};
    double rest_volume{}; // positive m^3
    double compliance{};  // inverse bulk modulus proxy (0 = incompressible)
};

struct ClothParams {
    double area_density_kg_m2{0.25};
    double volume_density_kg_m3{1000.0};
    double stretch_compliance{1e-7};
    double shear_compliance{5e-4};
    double bend_compliance{50.0};
    double volume_compliance{0.0};
    double thickness_m{0.005};           // collision offset distance from bare collider surface (m)
    double air_drag{0.05};               // aerodynamic drag coefficient (>= 0)
    double air_density_kg_m3{1.225};
    double damping{0.02};                // substep velocity damping factor [0, 1]
    bool enable_strain_limiting{true};
    double max_edge_stretch{1.08};       // >= 1.0
    double min_edge_compress{0.5};       // in (0, 1]
    unsigned strain_iterations{4};
    bool enable_edge_collision{true};    // edge-triangle & edge-analytic clearance checks
    bool enable_self_collision{false};
    bool is_soft_body{false};
    bool add_shear_constraints{true};
    bool add_bending_constraints{true};
    bool weld_seams{false};              // optionally merge coincident surface seam vertices in simulation
};

struct SolverConfig {
    double dt{1.0 / 60.0};
    unsigned substeps{8};
    unsigned constraint_iterations{2};
    Vec3 gravity{0.0, -9.81, 0.0};
    Vec3 wind{0.0, 0.0, 0.0};
};

struct ClothDiagnostics {
    double min_clearance_m{0.0};         // min signed distance to bare collider surfaces (positive = clear)
    double max_penetration_m{0.0};       // max(0.0, -min_clearance_m)
    double max_edge_stretch{1.0};        // max(current_edge_len / rest_edge_len)
    double min_edge_ratio{1.0};          // min(current_edge_len / rest_edge_len)
    double volume_ratio{1.0};            // current_volume / rest_volume (1.0 when not volumetric/closed)
    double rest_volume_m3{0.0};
    double current_volume_m3{0.0};
    double kinetic_energy_j{0.0};
    std::size_t active_contacts{0};
    std::size_t edge_contacts{0};
    std::size_t pinned_count{0};
    std::size_t particle_count{0};
    std::size_t triangle_count{0};
};

struct ClothState {
    std::string name{"cloth"};
    std::size_t material{0};
    ClothParams params{};

    // Particle state (size = N)
    std::vector<Vec3> positions;
    std::vector<Vec3> prev_positions;
    std::vector<Vec3> velocities;
    std::vector<Vec3> rest_positions;
    std::vector<double> inv_masses;
    std::vector<bool> pinned;

    // Surface mesh layout for clean export preserving UVs/material/seams
    std::vector<Vec2> uvs;
    std::vector<bool> has_tangent;
    std::vector<Vec4> tangents;
    std::vector<std::uint32_t> surface_to_particle; // size = surface vertex count
    std::vector<std::uint32_t> surface_indices;     // indexed triangles into surface vertices

    // Constraints
    std::vector<DistanceConstraint> distance_constraints; // stretch + shear
    std::vector<BendingConstraint> bending_constraints;
    std::vector<Tetrahedron> tetrahedra;
    bool has_closed_surface_volume{false};
    double rest_surface_volume_m3{0.0};
    double rest_total_tet_volume_m3{0.0};

    void pin_vertex(std::size_t particle_idx);
    void pin_vertex(std::size_t particle_idx, Vec3 position);
    void unpin_vertex(std::size_t particle_idx, double mass_kg);

    void validate() const;
};

// Construct a triangulated cloth grid (nx by ny quads, i.e., (nx+1)*(ny+1) particles)
// with structural stretch, cross-quad shear, and dihedral bending constraints.
ClothState make_cloth_grid(
    std::size_t nx, std::size_t ny,
    double width_m, double height_m,
    Vec3 origin = {0.0, 1.0, 0.0},
    const ClothParams& params = {},
    bool in_xz_plane = true);

// Construct cloth/garment state from an arbitrary indexed meshyni::Mesh.
ClothState make_cloth_from_mesh(const Mesh& mesh, const ClothParams& params = {});

// Construct a volumetric tetrahedral soft-body box with (nx x ny x nz) grid cells.
ClothState make_soft_box(
    Vec3 lo, Vec3 hi,
    std::size_t nx = 3, std::size_t ny = 3, std::size_t nz = 3,
    const ClothParams& params = {});

// Construct a volumetric tetrahedral soft-body sphere via radial prism tetrahedralization.
ClothState make_soft_sphere(
    Vec3 center, double radius,
    unsigned subdivisions = 2,
    unsigned radial_layers = 2,
    const ClothParams& params = {});

// Construct a volumetric soft body from an existing closed outward-wound surface mesh.
ClothState make_soft_body_from_closed_mesh(const Mesh& mesh, const ClothParams& params = {});

// Construct a volumetric soft body from an explicit surface mesh and tetrahedron list.
ClothState make_soft_body_from_tets(
    const Mesh& surface_mesh,
    const std::vector<Tetrahedron>& tetrahedra,
    const ClothParams& params = {});

// Step deterministic XPBD simulation forward by config.dt over config.substeps fixed substeps.
ClothDiagnostics step(ClothState& state, const CollisionWorld& world, const SolverConfig& config = {});

// Run N macro steps of config.dt.
ClothDiagnostics simulate(ClothState& state, const CollisionWorld& world, const SolverConfig& config, std::size_t steps);

// Compute current diagnostics without mutating state.
ClothDiagnostics compute_diagnostics(const ClothState& state, const CollisionWorld& world);

// Export deformed surface Mesh with recomputed smooth normals (preserving UVs/material).
Mesh export_mesh(const ClothState& state);

inline Material default_cloth_material() {
    Material m;
    m.name = "cloth";
    m.base_color = {0.75, 0.35, 0.25};
    m.metallic = 0.0;
    m.roughness = 0.75;
    return m;
}

inline Material default_collider_material() {
    Material m;
    m.name = "collider";
    m.base_color = {0.55, 0.58, 0.62};
    m.metallic = 0.1;
    m.roughness = 0.5;
    return m;
}

// Export valid meshyni::Scene containing the deformed cloth/soft-body mesh.
Scene export_scene(
    const ClothState& state,
    const Material& cloth_material = default_cloth_material(),
    const Camera* camera = nullptr,
    const Light* light = nullptr);

// Export valid meshyni::Scene containing both deformed cloth/soft-body and collider geometry.
Scene export_scene_with_colliders(
    const ClothState& state,
    const CollisionWorld& world,
    const Material& cloth_material = default_cloth_material(),
    const Material& collider_material = default_collider_material(),
    const Camera* camera = nullptr,
    const Light* light = nullptr);

} // namespace meshyni::physics::cloth
