#pragma once

#include "meshyni/core.hpp"
#include "meshyni/physics_cloth.hpp"
#include "meshyni/physics_cuda.hpp"
#include "meshyni/physics_particles.hpp"
#include "meshyni/physics_rigid.hpp"
#include "meshyni/rig.hpp"
#include "meshyni/scene.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace meshyni::physics {

// Unified Phase 4 physics facade over rigid bodies, XPBD cloth/soft bodies,
// particles/PBF fluids, cloth-fluid coupling, watertight fracture/dust, and
// optional native Clang NVPTX CUDA acceleration.
// All coordinate conventions match Meshyni: RH +Y up, metres, seconds, kg.

struct DropSpec {
    double initial_y_m{2.25};
    double radius_m{0.25};
    double mass_kg{1.0};
    double restitution{0.6};
    double friction{0.5};
    Vec3 gravity{0.0, -9.81, 0.0};
    double dt_s{1.0 / 60.0};
    unsigned substeps{32};
    std::size_t steps{90};
};

struct DropSample {
    std::size_t step{};
    double time_s{};
    double y_m{};
    double vy_mps{};
    double max_penetration_m{};
    double kinetic_energy_j{};
    double potential_energy_j{};
};

struct DropResult {
    DropSpec spec{};
    double final_y_m{};
    double final_vy_mps{};
    double max_penetration_m{};
    std::optional<std::size_t> impact_step{};
    double max_bounce_y_m{};
    double bounce_height_above_contact_m{};
    double kinetic_energy_j{};
    double potential_energy_j{};
    std::size_t active_contacts{};
    std::vector<DropSample> trajectory{};
    Scene scene{};
};

enum class CollideMode {
    Stack,
    Impact,
    Ramp
};

struct CollideSpec {
    CollideMode mode{CollideMode::Stack};
    std::size_t box_count{4};
    double box_half_extent_m{0.4};
    double box_mass_kg{2.0};
    double restitution{0.05};
    double friction{0.7};
    Vec3 gravity{0.0, -9.81, 0.0};
    double dt_s{1.0 / 60.0};
    unsigned substeps{6};
    std::size_t steps{150};
};

struct CollideBodySummary {
    std::size_t id{};
    std::string name{};
    Vec3 position{};
    Vec4 orientation{0.0, 0.0, 0.0, 1.0};
    Vec3 linear_velocity{};
    Vec3 angular_velocity{};
};

struct CollideResult {
    CollideSpec spec{};
    double max_penetration_m{};
    double final_penetration_m{};
    std::size_t active_contacts{};
    std::size_t broadphase_pairs{};
    double kinetic_energy_j{};
    double potential_energy_j{};
    double max_linear_speed_mps{};
    double max_lateral_drift_m{};
    std::vector<CollideBodySummary> bodies{};
    Scene scene{};
};

enum class ClothMode {
    SphereDrape,
    SoftBodyDrop,
    RigDrape
};

struct ClothSimSpec {
    ClothMode mode{ClothMode::SphereDrape};
    double dt_s{1.0 / 60.0};
    unsigned substeps{32};
    std::size_t steps{90};
    Vec3 gravity{0.0, -9.81, 0.0};
    // Optional posed/static scene collider for ClothMode::RigDrape
    const Scene* posed_scene{nullptr};
};

struct ClothSimResult {
    ClothMode mode{ClothMode::SphereDrape};
    double dt_s{};
    unsigned substeps{};
    std::size_t steps{};
    cloth::ClothDiagnostics diagnostics{};
    double collider_sphere_radius_m{0.0};
    Vec3 collider_sphere_center{};
    bool has_rig_bounds{false};
    Bounds rig_bounds{};
    Scene scene{};
};

struct ParticleSimSpec {
    particles::EmitterType emitter_type{particles::EmitterType::Disk};
    std::uint64_t seed{42};
    std::size_t emit_count{200};
    double dt_s{1.0 / 60.0};
    std::size_t steps{45};
    unsigned substeps{2};
    Vec3 gravity{0.0, -9.81, 0.0};
};

struct ParticleSimResult {
    ParticleSimSpec spec{};
    particles::ParticleStats stats{};
    bool conserved{true};
    bool has_bounds{false};
    Bounds bounds{};
    std::vector<particles::Particle> active_particles{};
    Scene scene{};
};

enum class FluidMode {
    DamBreak,
    ClothCoupled
};

struct FluidSimSpec {
    FluidMode mode{FluidMode::DamBreak};
    double dt_s{1.0 / 60.0};
    unsigned substeps{2};
    std::size_t steps{60};
    Vec3 gravity{0.0, -9.81, 0.0};
};

struct FluidSimResult {
    FluidSimSpec spec{};
    particles::FluidMetrics metrics{};
    Vec3 container_min{};
    Vec3 container_max{};
    Vec3 min_particle_pos{};
    Vec3 max_particle_pos{};
    bool contained{true};
    std::size_t wetted_triangles{0};
    std::size_t reflected_particles{0};
    Vec3 net_cloth_drag_impulse{};
    Vec3 net_cloth_contact_impulse{};
    Scene scene{};
};

struct FractureSimSpec {
    double impulse{25.0};
    double impulse_threshold{10.0};
    std::size_t max_fragments{8};
    std::uint64_t seed{42};
    std::size_t steps{24};
    double dt_s{1.0 / 60.0};
    double box_half_extent_m{0.5};
    double total_mass_kg{10.0};
    std::size_t dust_count{64};
};

struct FractureSimResult {
    FractureSimSpec spec{};
    bool fractured{false};
    std::size_t fragment_count{0};
    bool all_watertight{true};
    double initial_volume_m3{};
    double total_shard_volume_m3{};
    double volume_error_rel{};
    double initial_mass_kg{};
    double total_shard_mass_kg{};
    double mass_error_rel{};
    std::size_t dust_count{0};
    std::vector<std::size_t> shard_mesh_indices{};
    Scene scene{};
};

enum class CudaBackendMode {
    Cpu,
    Cuda,
    Parity
};

struct CudaParitySpec {
    CudaBackendMode mode{CudaBackendMode::Parity};
    std::size_t particle_count{1024};
    int steps{20};
    float dt_s{1.0f / 60.0f};
    int substeps{4};
    int solver_iterations{16};
};

struct CudaParityResult {
    CudaBackendMode mode{CudaBackendMode::Parity};
    std::string diagnostic{};
    std::size_t particle_count{};
    std::size_t constraint_count{};
    int steps{};
    float dt_s{};
    int substeps{};
    int solver_iterations{};
    bool cpu_ran{false};
    bool cuda_ran{false};
    std::string backend_cpu{};
    std::string backend_cuda{};
    double cpu_compute_seconds{};
    double cuda_compute_seconds{};
    double pos_max_abs_error{};
    double pos_rel_l2{};
    double vel_max_abs_error{};
    double vel_rel_l2{};
    std::size_t gpu_alloc_bytes{};
    std::size_t vram_free_before_bytes{};
    std::size_t vram_free_after_bytes{};
    std::size_t vram_total_bytes{};
};

struct SequenceFrame {
    std::size_t step{};
    double time_s{};
    Scene scene{};
};

struct SequenceExportSpec {
    std::filesystem::path directory{};
    unsigned fps{24};
    unsigned width{480};
    unsigned height{480};
    bool export_json_frames{false};
    bool render_ppm_frames{true};
};

struct SequenceExportResult {
    std::size_t frame_count{};
    std::filesystem::path manifest_path{};
};

// High-level simulation runners (optionally capturing per-step Scene snapshots).
DropResult run_rigid_drop(const DropSpec& spec = {},
                          std::vector<SequenceFrame>* out_frames = nullptr,
                          std::size_t frame_stride = 1);

CollideResult run_rigid_collide(const CollideSpec& spec = {},
                                std::vector<SequenceFrame>* out_frames = nullptr,
                                std::size_t frame_stride = 1);

ClothSimResult run_cloth_sim(const ClothSimSpec& spec = {},
                             std::vector<SequenceFrame>* out_frames = nullptr,
                             std::size_t frame_stride = 1);

ParticleSimResult run_particle_sim(const ParticleSimSpec& spec = {},
                                   std::vector<SequenceFrame>* out_frames = nullptr,
                                   std::size_t frame_stride = 1);

FluidSimResult run_fluid_sim(const FluidSimSpec& spec = {},
                             std::vector<SequenceFrame>* out_frames = nullptr,
                             std::size_t frame_stride = 1);

FractureSimResult run_fracture_sim(const FractureSimSpec& spec = {},
                                   std::vector<SequenceFrame>* out_frames = nullptr,
                                   std::size_t frame_stride = 1);

CudaParityResult run_cuda_parity(const CudaParitySpec& spec = {});

// Deterministic scene/PPM sequence exporter into a fresh directory.
SequenceExportResult export_simulation_sequence(const std::vector<SequenceFrame>& frames,
                                                const SequenceExportSpec& spec);

} // namespace meshyni::physics
