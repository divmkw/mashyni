#pragma once

#include "meshyni/core.hpp"
#include "meshyni/rig.hpp"
#include "meshyni/scene.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace meshyni::physics::rigid {

// All physics conventions match Meshyni: RH coordinates, +Y up, metres, seconds,
// kilograms, radians, column-major matrices, and xyzw quaternions.
// Validation strictly enforces finite numbers, positive dynamic masses, valid
// collider dimensions, valid indices, and resource budgets, throwing
// std::invalid_argument on invalid inputs.

inline constexpr std::size_t kMaxBodies = 10000;
inline constexpr std::size_t kMaxStaticTriangles = 250000;
inline constexpr std::size_t kMaxConstraints = 20000;
inline constexpr unsigned kMaxSubsteps = 64;
inline constexpr unsigned kMaxVelocityIterations = 128;
inline constexpr unsigned kMaxPositionIterations = 64;
inline constexpr std::size_t kMaxContacts = 65536;
inline constexpr std::size_t kMaxBroadphasePairs = 262144;
inline constexpr double kMinDynamicMassKg = 1e-6;
inline constexpr double kMaxDynamicMassKg = 1e9;
inline constexpr double kMinExtentM = 1e-4;
inline constexpr double kMaxExtentM = 1e5;
inline constexpr double kMaxDtSeconds = 1.0;

// Column-major 3x3 matrix: element (row, col) is at m[3 * col + row].
struct Mat3 {
    std::array<double, 9> m{1, 0, 0, 0, 1, 0, 0, 0, 1};
};

Mat3 quat_to_mat3(Vec4 q);
Vec3 mul(const Mat3& a, Vec3 v);
Mat3 mul(const Mat3& a, const Mat3& b);
Mat3 transpose(const Mat3& a);

// Analytic body-space principal inertia diagonal (kg*m^2) around the body COM.
// Capsule axis is local +Y with hemisphere radius r and cylinder half-height h.
Vec3 compute_box_inertia(double mass, Vec3 half_extents);
Vec3 compute_sphere_inertia(double mass, double radius);
Vec3 compute_capsule_inertia(double mass, double radius, double half_height);

enum class ShapeType {
    Box,
    Sphere,
    Capsule,
    StaticPlane,
    StaticTriangleMesh
};

enum class MotionType {
    Dynamic,
    Static,
    Kinematic
};

struct TriangleMeshData {
    std::vector<Vec3> vertices;
    std::vector<std::uint32_t> indices; // multiple of 3, outward CCW winding
    bool double_sided{false};
};

struct Collider {
    ShapeType type{ShapeType::Box};
    Vec3 half_extents{0.5, 0.5, 0.5};   // Box half-extents (m)
    double radius{0.5};                 // Sphere / Capsule radius (m)
    double half_height{0.5};            // Capsule cylinder half-height along local +Y (m)
    Vec3 plane_normal{0.0, 1.0, 0.0};   // StaticPlane local normal
    double plane_offset{0.0};           // StaticPlane equation: dot(unit_normal, p_local) = plane_offset
    TriangleMeshData triangle_mesh{};   // StaticTriangleMesh in local space

    static Collider box(Vec3 half_extents);
    static Collider sphere(double radius);
    static Collider capsule(double radius, double half_height);
    static Collider static_plane(Vec3 normal = {0.0, 1.0, 0.0}, double offset = 0.0);
    static Collider static_triangle_mesh(std::vector<Vec3> vertices,
                                         std::vector<std::uint32_t> indices,
                                         bool double_sided = false);
    static Collider static_triangle_mesh(const Mesh& mesh, bool double_sided = false);
};

struct RigidBody {
    Collider collider{};
    MotionType motion{MotionType::Dynamic};
    double mass{1.0};
    double inv_mass{1.0};
    Vec3 inertia_body{1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0};
    Vec3 inv_inertia_body{6.0, 6.0, 6.0};

    Vec3 position{0.0, 0.0, 0.0};
    Vec4 orientation{0.0, 0.0, 0.0, 1.0}; // xyzw unit quaternion
    Vec3 linear_velocity{0.0, 0.0, 0.0};
    Vec3 angular_velocity{0.0, 0.0, 0.0};
    Vec3 force{0.0, 0.0, 0.0};
    Vec3 torque{0.0, 0.0, 0.0};

    // Material & damping: contact restitution combines via max(eA, eB),
    // friction combines via sqrt(muA * muB).
    double restitution{0.0};     // [0, 1]
    double friction{0.5};        // [0, 10]
    double linear_damping{0.0};  // >= 0 (1/s)
    double angular_damping{0.0}; // >= 0 (1/s)

    // Scene metadata
    Vec3 color{0.72, 0.72, 0.75}; // [0, 1] linear albedo for export_scene
    std::optional<std::size_t> scene_node{};
    std::string name{};

    // Recomputes inv_mass, inertia_body, and inv_inertia_body from collider & mass.
    // Throws std::invalid_argument on invalid body properties.
    void recompute_mass_properties();

    // Returns world-space inverse inertia tensor R * diag(inv_inertia_body) * R^T.
    Mat3 world_inverse_inertia() const;

    // Convenience builders with validated mass properties.
    static RigidBody make_box(Vec3 half_extents, double mass = 1.0, Vec3 pos = {},
                              MotionType motion = MotionType::Dynamic);
    static RigidBody make_sphere(double radius, double mass = 1.0, Vec3 pos = {},
                                 MotionType motion = MotionType::Dynamic);
    static RigidBody make_capsule(double radius, double half_height, double mass = 1.0,
                                  Vec3 pos = {}, MotionType motion = MotionType::Dynamic);
    static RigidBody make_static_plane(Vec3 normal = {0.0, 1.0, 0.0}, double offset = 0.0,
                                       Vec3 pos = {});
    static RigidBody make_static_mesh(TriangleMeshData mesh, Vec3 pos = {},
                                      Vec4 orientation = {0.0, 0.0, 0.0, 1.0});
};

struct BroadphasePair {
    std::size_t body_a{};
    std::size_t body_b{};
};

// Contact normal always points from body_a toward body_b.
struct ContactPoint {
    Vec3 point{};
    Vec3 normal{};
    double penetration{0.0};
    std::uint64_t feature_id{0};
};

struct ContactManifold {
    std::size_t body_a{};
    std::size_t body_b{};
    std::vector<ContactPoint> points;
};

struct DistanceConstraint {
    std::size_t body_a{0};
    std::optional<std::size_t> body_b{}; // nullopt pins local_anchor_b as a world-space point
    Vec3 local_anchor_a{};
    Vec3 local_anchor_b{};
    double rest_length{1.0};
    double compliance{0.0}; // >= 0 (m/N); 0 = rigid
    bool collide_connected{false};
};

struct BallSocketConstraint {
    std::size_t body_a{0};
    std::optional<std::size_t> body_b{}; // nullopt pins local_anchor_b as a world-space point
    Vec3 local_anchor_a{};
    Vec3 local_anchor_b{};
    bool collide_connected{false};
};

struct HingeConstraint {
    std::size_t body_a{0};
    std::optional<std::size_t> body_b{}; // nullopt pins local_anchor_b/axis_b in world space
    Vec3 local_anchor_a{};
    Vec3 local_anchor_b{};
    Vec3 local_axis_a{0.0, 0.0, 1.0};
    Vec3 local_axis_b{0.0, 0.0, 1.0};
    bool enable_limits{false};
    double lower_angle_rad{-3.14159265358979323846};
    double upper_angle_rad{3.14159265358979323846};
    bool enable_motor{false};
    double target_angular_velocity{0.0};
    double max_motor_torque{0.0};
    bool collide_connected{false};
};

struct WorldConfig {
    Vec3 gravity{0.0, -9.81, 0.0};
    unsigned substeps{4};
    unsigned velocity_iterations{20};
    unsigned position_iterations{6};
    double baumgarte_factor{0.4};
    double joint_stabilization_factor{0.35};
    double penetration_slop_m{1e-4};
    double restitution_velocity_threshold{0.15};
    bool warm_starting{true};
    double warm_start_factor{1.0};
    bool use_split_impulse{true};
};

struct StepMetrics {
    double simulation_time_s{0.0};
    std::size_t step_count{0};
    double max_penetration_m{0.0};
    double kinetic_energy_j{0.0};
    double potential_energy_j{0.0};
    std::size_t active_contacts{0};
    std::size_t broadphase_pairs{0};
};

struct SceneExportOptions {
    double plane_visual_half_extent{12.0};
    unsigned sphere_subdivisions{2};
    unsigned capsule_segments{16};
    bool include_static_bodies{true};
    Camera camera{};
    Light light{};
};

void validate_config(const WorldConfig& config);
void validate_body(const RigidBody& body);
Bounds compute_body_aabb(const RigidBody& body);

// Narrowphase test entry point (note: builds temporary triangle data if either body
// is a StaticTriangleMesh; RigidWorld caches mesh BVHs across steps).
bool collide_bodies(const RigidBody& a, const RigidBody& b, std::vector<ContactPoint>& out_points);

// Generates a valid outward-CCW meshyni::Mesh approximating the given collider in body-local space.
Mesh build_collider_mesh(const Collider& collider,
                         std::size_t material_index = 0,
                         const SceneExportOptions& options = {});

namespace detail { struct MeshCache; }

class RigidWorld {
public:
    explicit RigidWorld(const WorldConfig& config = {});
    ~RigidWorld();

    RigidWorld(const RigidWorld&);
    RigidWorld& operator=(const RigidWorld&);
    RigidWorld(RigidWorld&&) noexcept;
    RigidWorld& operator=(RigidWorld&&) noexcept;

    const WorldConfig& config() const noexcept { return config_; }
    void set_config(const WorldConfig& config);

    std::size_t add_body(RigidBody body);
    std::size_t add_distance_constraint(DistanceConstraint constraint);
    std::size_t add_ball_socket_constraint(BallSocketConstraint constraint);
    std::size_t add_hinge_constraint(HingeConstraint constraint);

    void apply_force(std::size_t body_id, Vec3 force_n);
    void apply_torque(std::size_t body_id, Vec3 torque_nm);
    void apply_impulse(std::size_t body_id, Vec3 impulse_ns, Vec3 world_point);
    void set_body_transform(std::size_t body_id, Vec3 position, Vec4 orientation);
    void set_body_velocity(std::size_t body_id, Vec3 linear_velocity, Vec3 angular_velocity);

    void step(double dt);
    void step_n(double dt, std::size_t steps);

    const std::vector<RigidBody>& bodies() const noexcept { return bodies_; }
    const RigidBody& body(std::size_t id) const;
    RigidBody& mutable_body(std::size_t id);

    const std::vector<DistanceConstraint>& distance_constraints() const noexcept { return distance_constraints_; }
    const std::vector<BallSocketConstraint>& ball_socket_constraints() const noexcept { return ball_socket_constraints_; }
    const std::vector<HingeConstraint>& hinge_constraints() const noexcept { return hinge_constraints_; }

    const std::vector<ContactManifold>& last_contacts() const noexcept { return last_contacts_; }
    const std::vector<BroadphasePair>& last_broadphase_pairs() const noexcept { return last_broadphase_pairs_; }

    StepMetrics metrics() const;

    // Applies body world transforms (position, orientation) into existing scene.nodes
    // for every body with scene_node set. Throws std::invalid_argument if out of range.
    void sync_scene(Scene& scene, bool preserve_scale = false) const;

    // Applies body transforms using explicit body_id -> node_id mapping.
    void sync_scene_nodes(Scene& scene,
                          const std::vector<std::size_t>& body_to_node,
                          bool preserve_scale = false) const;

    // Builds a complete validated meshyni::Scene with primitive/mesh geometry for bodies.
    // If out_body_to_node is non-null, populates mapping (SIZE_MAX if body skipped).
    Scene export_scene(const SceneExportOptions& options = {},
                       std::vector<std::size_t>* out_body_to_node = nullptr) const;

private:
    struct WarmImpulse {
        std::size_t body_a{};
        std::size_t body_b{};
        Vec3 point{};
        Vec3 normal{};
        Vec3 t1{};
        Vec3 t2{};
        double lambda_n{0.0};
        double lambda_t1{0.0};
        double lambda_t2{0.0};
    };
    std::vector<RigidBody> bodies_;
    std::vector<DistanceConstraint> distance_constraints_;
    std::vector<BallSocketConstraint> ball_socket_constraints_;
    std::vector<HingeConstraint> hinge_constraints_;
    std::vector<ContactManifold> last_contacts_;
    std::vector<BroadphasePair> last_broadphase_pairs_;
    std::vector<WarmImpulse> warm_impulses_;
    WorldConfig config_{};
    StepMetrics last_metrics_{};
    std::size_t total_static_triangles_{0};
    std::vector<std::shared_ptr<const detail::MeshCache>> mesh_caches_; // indexed by body id

    void validate_all_state();
    void rebuild_mesh_cache_if_needed(std::size_t id);
    void step_substep(double sub_dt, bool is_last_substep);
};

} // namespace meshyni::physics::rigid
