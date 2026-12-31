#pragma once

#include "meshyni/core.hpp"
#include "meshyni/scene.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace meshyni::physics::particles {

// Resource and stability caps enforced by validation.
inline constexpr std::size_t kMaxParticles = 200'000;
inline constexpr std::size_t kMaxFluidParticles = 100'000;
inline constexpr std::size_t kMaxEmitPerStep = 50'000;
inline constexpr std::size_t kMaxSubsteps = 64;
inline constexpr std::size_t kMaxSolverIterations = 64;
inline constexpr std::size_t kMaxMeshTriangles = 250'000;
inline constexpr std::size_t kMaxFractureFragments = 256;
inline constexpr std::size_t kMaxSceneTriangles = 1'000'000;

// -----------------------------------------------------------------------------
// Particle records, emitters, force fields, and boundary colliders
// -----------------------------------------------------------------------------

/// Single simulated particle (metres, kg, seconds, RH +Y up).
struct Particle {
    Vec3 position{};
    Vec3 velocity{};
    double radius{0.02};
    double mass{1.0};
    double age{0.0};
    double lifetime{5.0};
    Vec3 color{0.8, 0.85, 0.9};
    bool active{false};
};

enum class EmitterType {
    Point,
    Disk,
    MeshSurface
};

/// Deterministic seeded particle emitter.
struct Emitter {
    EmitterType type{EmitterType::Point};
    std::uint64_t seed{1};
    Vec3 position{0.0, 0.0, 0.0};
    Vec3 normal{0.0, 1.0, 0.0};
    double disk_radius{0.5};
    Mesh surface_mesh{};
    double rate{0.0}; // particles per second (>= 0)
    Vec3 base_velocity{0.0, 0.0, 0.0};
    double normal_speed_min{0.0};
    double normal_speed_max{0.0};
    double cone_angle_rad{0.0}; // [0, pi]
    double velocity_jitter{0.0}; // per-axis uniform jitter in m/s (>= 0)
    double radius_min{0.02};
    double radius_max{0.02};
    double mass_min{1.0};
    double mass_max{1.0};
    double lifetime_min{3.0};
    double lifetime_max{3.0};
    Vec3 color_min{0.8, 0.85, 0.9};
    Vec3 color_max{0.8, 0.85, 0.9};
    bool enabled{true};
};

/// Regularized Rankine vortex acceleration field.
struct VortexField {
    Vec3 origin{0.0, 0.0, 0.0};
    Vec3 axis{0.0, 1.0, 0.0};
    double strength{0.0};       // peak tangential acceleration (m/s^2) at core_radius
    double radial_pull{0.0};    // inward radial acceleration (m/s^2) at core_radius
    double core_radius{0.1};    // (> 0)
    double falloff_radius{0.0}; // (>= 0; 0 disables radial cutoff)
};

/// Deterministic divergence-free curl-noise turbulence acceleration field.
struct TurbulenceField {
    std::uint64_t seed{1};
    double strength{0.0};   // m/s^2 (>= 0)
    double frequency{1.0};  // 1/m (> 0)
    double time_scale{1.0}; // (>= 0)
    int octaves{2};         // [1, 4]
};

struct PlaneCollider {
    Vec3 point{0.0, 0.0, 0.0};
    Vec3 normal{0.0, 1.0, 0.0};
    double restitution{0.5};
    double friction{0.1};
};

struct BoxCollider {
    Vec3 min{-1.0, -1.0, -1.0};
    Vec3 max{1.0, 1.0, 1.0};
    bool inside_container{true};
    double restitution{0.5};
    double friction{0.1};
};

struct SphereCollider {
    Vec3 center{0.0, 0.0, 0.0};
    double radius{1.0};
    bool inside_container{false};
    double restitution{0.5};
    double friction{0.1};
};

struct MeshCollider {
    Mesh mesh{};
    double restitution{0.5};
    double friction{0.1};
    bool single_sided{false};
};

struct ParticleSystemConfig {
    std::size_t max_particles{4096};
    Vec3 gravity{0.0, -9.81, 0.0};
    double linear_drag{0.0}; // kg/s exponential damping coefficient (>= 0)
    std::vector<Emitter> emitters{};
    std::vector<VortexField> vortices{};
    std::vector<TurbulenceField> turbulence{};
    std::vector<PlaneCollider> planes{};
    std::vector<BoxCollider> boxes{};
    std::vector<SphereCollider> spheres{};
    std::vector<MeshCollider> meshes{};
};

struct ParticleStats {
    std::size_t active_count{0};
    std::size_t capacity{0};
    std::size_t total_emitted{0};
    std::size_t total_culled{0};
    std::size_t dropped_on_capacity{0};
    std::size_t collisions{0};
    double sim_time{0.0};
};

/// Bounded-capacity deterministic particle simulation with seeded emitters,
/// fields, attribute aging/culling, and analytic/mesh boundary bounces.
class ParticleSystem {
public:
    explicit ParticleSystem(const ParticleSystemConfig& config = {});
    ~ParticleSystem();
    ParticleSystem(const ParticleSystem&);
    ParticleSystem& operator=(const ParticleSystem&);
    ParticleSystem(ParticleSystem&&) noexcept;
    ParticleSystem& operator=(ParticleSystem&&) noexcept;

    void reset();
    std::size_t add_particle(const Particle& particle);
    std::size_t emit_burst(std::size_t emitter_index, std::size_t count);
    void step(double dt, std::size_t substeps = 1);

    const ParticleSystemConfig& config() const noexcept { return config_; }
    const std::vector<Particle>& particles() const noexcept { return particles_; }
    std::vector<Particle>& mutable_particles() noexcept { return particles_; }
    std::vector<Particle> active_particles() const;
    ParticleStats stats() const noexcept;

private:
    struct Impl;
    ParticleSystemConfig config_{};
    std::vector<Particle> particles_{};
    std::vector<std::size_t> free_slots_{};
    std::size_t active_count_{0};
    std::size_t total_emitted_{0};
    std::size_t total_culled_{0};
    std::size_t dropped_on_capacity_{0};
    std::size_t collisions_{0};
    double sim_time_{0.0};
    Impl* impl_{nullptr};

    void rebuild_runtime_state();
    std::size_t spawn_particle(const Particle& p);
    Particle sample_emitter_particle(std::size_t emitter_index);
};

// -----------------------------------------------------------------------------
// Position Based Fluids (PBF) solver
// -----------------------------------------------------------------------------

struct FluidConfig {
    std::size_t max_particles{20000};
    double rest_density{1000.0};       // kg/m^3 (> 0)
    double smoothing_radius{0.1};      // metres (> 0)
    double particle_radius{0.025};     // metres (> 0, <= smoothing_radius)
    double relaxation_eps{1e-3};       // dimensionless CFM regularization (> 0)
    double xsph_viscosity{0.02};       // [0, 1]
    double tensile_k{0.0005};          // (>= 0) artificial pressure scale
    double tensile_n{4.0};             // (>= 1)
    double tensile_dq_fraction{0.2};   // (0, 1)
    double velocity_damping{0.0};      // 1/s (>= 0)
    std::size_t solver_iterations{4};  // [1, kMaxSolverIterations]
    Vec3 gravity{0.0, -9.81, 0.0};
    std::vector<PlaneCollider> planes{};
    std::vector<BoxCollider> boxes{};
    std::vector<SphereCollider> spheres{};
    std::vector<MeshCollider> meshes{};
};

struct FluidMetrics {
    std::size_t particle_count{0};
    std::size_t initial_particle_count{0};
    bool count_conserved{true};
    double avg_density{0.0};
    double min_density{0.0};
    double max_density{0.0};
    double avg_density_error{0.0};     // mean max(0, rho - rho0) / rho0
    double max_density_error{0.0};     // max  max(0, rho - rho0) / rho0
    double avg_raw_density_error{0.0}; // mean |rho - rho0| / rho0
    double max_raw_density_error{0.0}; // max  |rho - rho0| / rho0
    double max_boundary_penetration{0.0};
    double kinetic_energy{0.0};
    double sim_time{0.0};
};

/// SPH Poly6 scalar kernel W(r, h) in 3D (integrates to 1 over sphere radius h).
double poly6_kernel(double r, double h);

/// SPH Spiky gradient grad_r W(r_vec, h) in 3D.
Vec3 spiky_kernel_gradient(Vec3 r_vec, double h);

/// Generates an axis-aligned block of fluid particles on a regular lattice
/// with mass = rest_density * spacing^3.
std::vector<Particle> make_fluid_block(
    Vec3 min_corner,
    Vec3 max_corner,
    double spacing,
    double rest_density = 1000.0,
    double particle_radius_ratio = 0.45,
    Vec3 color = {0.15, 0.55, 0.92});

/// Iterative Position Based Fluids (PBF) solver with spatial-hash neighbor
/// search, Poly6/Spiky kernels, XSPH viscosity, and boundary containment.
class FluidSolver {
public:
    explicit FluidSolver(const FluidConfig& config = {});
    ~FluidSolver();
    FluidSolver(const FluidSolver&);
    FluidSolver& operator=(const FluidSolver&);
    FluidSolver(FluidSolver&&) noexcept;
    FluidSolver& operator=(FluidSolver&&) noexcept;

    void set_particles(std::vector<Particle> particles);
    void add_particles(std::span<const Particle> particles);
    void clear();

    FluidMetrics step(double dt, std::size_t substeps = 1);
    FluidMetrics metrics() const;

    const FluidConfig& config() const noexcept { return config_; }
    const std::vector<Particle>& particles() const noexcept { return particles_; }
    std::vector<Particle>& mutable_particles() noexcept { return particles_; }

private:
    struct Impl;
    FluidConfig config_{};
    std::vector<Particle> particles_{};
    std::size_t initial_count_{0};
    double sim_time_{0.0};
    Impl* impl_{nullptr};

    void rebuild_colliders();
};

// -----------------------------------------------------------------------------
// Cloth-fluid coupling hook (independent of physics_cloth.hpp)
// -----------------------------------------------------------------------------

/// Lightweight non-owning view of a cloth triangle mesh for coupling.
struct ClothMeshView {
    std::span<const Vec3> positions{};
    std::span<const Vec3> velocities{};
    std::span<const double> inv_masses{};
    std::span<const std::uint32_t> indices{};
    double thickness{0.005}; // half-thickness offset (m, > 0)
};

struct ClothFluidConfig {
    double fluid_density{1000.0};     // kg/m^3 (> 0)
    double drag_coefficient{1.2};     // (>= 0)
    double buoyancy_scale{1.0};       // (>= 0)
    double coupling_radius{0.08};     // metres (> 0)
    double restitution{0.2};          // [0, 1]
    double friction{0.1};             // [0, 1]
    Vec3 gravity{0.0, -9.81, 0.0};
    bool apply_two_way_drag_reaction{true};
};

struct ClothCouplingResult {
    std::vector<Vec3> vertex_forces{};          // drag + buoyancy + contact (N)
    std::vector<Vec3> vertex_drag_forces{};     // N
    std::vector<Vec3> vertex_buoyancy_forces{}; // N
    std::vector<Vec3> vertex_contact_forces{};  // N
    std::size_t wetted_triangles{0};
    std::size_t reflected_particles{0};
    Vec3 net_cloth_drag_impulse{};
    Vec3 net_cloth_contact_impulse{};
    Vec3 net_cloth_buoyancy_impulse{};
    Vec3 net_particle_impulse{};
};

/// Couples a particle array against a cloth mesh view over timestep dt:
/// computes hydrodynamic drag/buoyancy forces on cloth vertices, reflects
/// colliding particles off cloth triangles, and exchanges momentum.
ClothCouplingResult couple_cloth_fluid(
    std::span<Particle> particles,
    const ClothMeshView& cloth,
    const ClothFluidConfig& config,
    double dt);

// -----------------------------------------------------------------------------
// Incremental fracture & secondary dust burst
// -----------------------------------------------------------------------------

struct CuttingPlane {
    Vec3 point{};
    Vec3 normal{0.0, 1.0, 0.0};
};

struct FractureConfig {
    std::uint64_t seed{1};
    std::size_t num_fragments{8};      // [2, kMaxFractureFragments]
    std::size_t max_fragments{64};     // [2, kMaxFractureFragments]
    double impulse_threshold{10.0};    // N*s (>= 0)
    double total_mass{1.0};            // kg (> 0)
    Vec3 impact_point{0.0, 0.0, 0.0};
    Vec3 impact_normal{0.0, -1.0, 0.0};
    double impact_impulse{0.0};        // N*s (>= 0)
    double impact_bias{0.5};           // [0, 1]
    double ejection_speed{1.5};        // m/s (>= 0)
    std::size_t dust_count{64};        // [0, kMaxEmitPerStep]
    double dust_radius_min{0.008};
    double dust_radius_max{0.02};
    double dust_mass{0.001};           // kg (> 0)
    double dust_lifetime_min{1.0};
    double dust_lifetime_max{2.5};
    Vec3 dust_color{0.72, 0.68, 0.62};
    double snap_tolerance{1e-7};       // metres (> 0)
};

struct FractureShard {
    Mesh mesh{};
    double volume{0.0};
    double mass{0.0};
    Vec3 centroid{};
    Vec3 initial_velocity{};
    std::size_t boundary_edges{0};
    std::size_t nonmanifold_edges{0};
    bool watertight{false};
};

struct FractureResult {
    bool fractured{false};
    double input_volume{0.0};
    double total_shard_volume{0.0};
    double volume_error_rel{0.0};
    double input_mass{0.0};
    double total_shard_mass{0.0};
    double mass_error_rel{0.0};
    std::vector<FractureShard> shards{};
    std::vector<Particle> dust_particles{};
};

/// Builds a closed outward-oriented 8-corner box mesh [min_corner, max_corner].
Mesh make_box_mesh(Vec3 min_corner, Vec3 max_corner, std::size_t material = 0);

/// Signed volume of a closed triangle mesh in m^3.
double mesh_signed_volume(const Mesh& mesh);

/// True iff mesh is a non-empty closed oriented manifold with positive volume
/// and zero boundary/nonmanifold/degenerate faces.
bool is_mesh_watertight(const Mesh& mesh, double tolerance = 1e-8);

/// Splits a closed oriented triangle mesh by a plane into (negative, positive)
/// capped watertight half-space meshes.
std::pair<Mesh, Mesh> split_mesh_by_plane(
    const Mesh& mesh,
    Vec3 plane_point,
    Vec3 plane_normal,
    double tolerance = 1e-7);

/// Deterministic Voronoi fracture of a closed box/mesh into capped watertight
/// shards plus a seeded secondary dust burst when impact_impulse > threshold.
FractureResult fracture_voronoi(const Mesh& closed_mesh, const FractureConfig& config);

/// Deterministic cutting-plane fracture along an explicit plane sequence.
FractureResult fracture_by_planes(
    const Mesh& closed_mesh,
    std::span<const CuttingPlane> planes,
    const FractureConfig& config);

/// Stateful multi-hit incremental fracture body with fragment cap and optional
/// dust emission into a ParticleSystem.
class FractureBody {
public:
    FractureBody(
        const Mesh& closed_mesh,
        double total_mass,
        double impulse_threshold,
        std::size_t max_total_fragments = 64,
        std::uint64_t seed = 1);

    FractureResult apply_impact(
        std::size_t shard_index,
        Vec3 impact_point,
        Vec3 impact_normal,
        double impact_impulse,
        std::size_t split_count,
        std::size_t dust_count,
        ParticleSystem* dust_sink = nullptr,
        double snap_tolerance = 1e-7);

    const std::vector<FractureShard>& shards() const noexcept { return shards_; }
    double total_mass() const noexcept { return total_mass_; }
    double initial_volume() const noexcept { return initial_volume_; }
    double impulse_threshold() const noexcept { return impulse_threshold_; }
    std::size_t max_total_fragments() const noexcept { return max_total_fragments_; }

private:
    std::vector<FractureShard> shards_{};
    double total_mass_{1.0};
    double initial_volume_{0.0};
    double impulse_threshold_{10.0};
    std::size_t max_total_fragments_{64};
    std::uint64_t seed_{1};
    std::uint64_t impact_counter_{0};
};

// -----------------------------------------------------------------------------
// Scene export for CPU / CUDA rendering
// -----------------------------------------------------------------------------

enum class ProxyShape {
    Octahedron,
    Icosahedron
};

struct SceneExportOptions {
    ProxyShape proxy_shape{ProxyShape::Icosahedron};
    double particle_roughness{0.35};
    double particle_metallic{0.0};
    Vec3 shard_color{0.68, 0.66, 0.62};
    double shard_roughness{0.75};
    double shard_metallic{0.0};
    double shard_explode_offset{0.0}; // metres outward offset along centroid direction
    bool include_ground_plane{false};
    double ground_y{0.0};
    double ground_half_extent{4.0};
    Vec3 ground_color{0.35, 0.37, 0.40};
    bool auto_frame_camera{true};
    std::size_t max_triangles{kMaxSceneTriangles};
    std::size_t max_materials{8192};
};

/// Builds a unit-radius proxy geometry (octahedron or icosahedron).
Mesh make_proxy_mesh(ProxyShape shape, double unit_radius = 1.0, std::size_t material = 0);

/// Exports active particles as proxy geometry nodes with material colors.
Scene build_particle_scene(
    std::span<const Particle> particles,
    const SceneExportOptions& options = {});

/// Exports fracture shards and dust burst particles as a validated Scene.
Scene build_fracture_scene(
    const FractureResult& fracture,
    const SceneExportOptions& options = {});

/// Combined scene builder for active particles and fracture shards.
Scene build_simulation_scene(
    std::span<const Particle> particles,
    std::span<const FractureShard> shards,
    const SceneExportOptions& options = {});

} // namespace meshyni::physics::particles
