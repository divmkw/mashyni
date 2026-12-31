#include "meshyni/physics.hpp"
#include "meshyni/render.hpp"
#include "meshyni/scene_io.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace meshyni::physics {
namespace {

namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string& msg) {
    throw std::invalid_argument("physics: " + msg);
}

bool finite_scalar(double v) {
    return std::isfinite(v);
}

bool finite_vec(Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

void validate_step_budget(double dt_s, unsigned substeps, std::size_t steps,
                          std::size_t max_steps, std::size_t max_substeps) {
    if (!finite_scalar(dt_s) || dt_s <= 0.0 || dt_s > 0.5) {
        fail("dt must be finite and in (0, 0.5] seconds");
    }
    if (substeps == 0 || substeps > max_substeps) {
        fail("substeps out of supported range");
    }
    if (steps == 0 || steps > max_steps) {
        fail("steps out of supported range");
    }
    if (steps * static_cast<std::size_t>(substeps) > 16384u) {
        fail("steps * substeps exceeds simulation work budget (16384)");
    }
}

void frame_camera_for_dynamic_bodies(Scene& scene,
                                     const std::vector<rigid::RigidBody>& bodies,
                                     Vec3 fallback_target = {0.0, 0.5, 0.0}) {
    Bounds b{{1e9, 1e9, 1e9}, {-1e9, -1e9, -1e9}};
    bool has_dyn = false;
    for (const auto& body : bodies) {
        if (body.motion == rigid::MotionType::Static) continue;
        has_dyn = true;
        const Bounds ab = rigid::compute_body_aabb(body);
        b.min.x = std::min(b.min.x, ab.min.x);
        b.min.y = std::min(b.min.y, ab.min.y);
        b.min.z = std::min(b.min.z, ab.min.z);
        b.max.x = std::max(b.max.x, ab.max.x);
        b.max.y = std::max(b.max.y, ab.max.y);
        b.max.z = std::max(b.max.z, ab.max.z);
    }
    if (!has_dyn) {
        b.min = fallback_target - Vec3{1.0, 0.5, 1.0};
        b.max = fallback_target + Vec3{1.0, 1.5, 1.0};
    }
    const Vec3 center = (b.min + b.max) * 0.5;
    const Vec3 ext = b.max - b.min;
    const double radius = std::max(0.5 * std::hypot(ext.x, ext.y, ext.z), 0.35);
    Vec3 dir{2.6, 1.5, 3.4};
    const double len = std::hypot(dir.x, dir.y, dir.z);
    dir = dir * (1.0 / len);
    scene.camera.target = center;
    scene.camera.position = center + dir * (radius / std::tan(45.0 * std::numbers::pi / 360.0) * 1.45 + radius);
    scene.camera.up = {0.0, 1.0, 0.0};
    scene.camera.fov_y_degrees = 45.0;
    scene.light.direction = {-0.55, -1.0, -0.45};
    scene.light.color = {1.0, 1.0, 1.0};
    scene.light.intensity = 2.6;
    scene.light.angular_radius_degrees = 1.5;
}

rigid::SceneExportOptions rigid_export_opts() {
    rigid::SceneExportOptions opts;
    opts.plane_visual_half_extent = 4.5;
    opts.sphere_subdivisions = 2;
    opts.capsule_segments = 16;
    opts.include_static_bodies = true;
    return opts;
}

void maybe_capture(std::vector<SequenceFrame>* out_frames,
                   std::size_t step,
                   double time_s,
                   std::size_t stride,
                   std::size_t total_steps,
                   const Scene& scene) {
    if (!out_frames) return;
    if (stride == 0) stride = 1;
    if (step == 0 || step == total_steps || (step % stride) == 0) {
        out_frames->push_back({step, time_s, scene});
    }
}

rigid::TriangleMeshData make_wedge_ramp(double len_x, double height_y, double width_z) {
    const double hz = 0.5 * width_z;
    std::vector<Vec3> verts{
        {0.0, 0.0, -hz},
        {len_x, 0.0, -hz},
        {0.0, height_y, -hz},
        {0.0, 0.0, +hz},
        {len_x, 0.0, +hz},
        {0.0, height_y, +hz}
    };
    std::vector<std::uint32_t> idx{
        2, 5, 4, 2, 4, 1,
        0, 1, 4, 0, 4, 3,
        0, 3, 5, 0, 5, 2,
        0, 2, 1,
        3, 4, 5
    };
    return {std::move(verts), std::move(idx), false};
}

} // namespace

DropResult run_rigid_drop(const DropSpec& spec,
                          std::vector<SequenceFrame>* out_frames,
                          std::size_t frame_stride) {
    validate_step_budget(spec.dt_s, spec.substeps, spec.steps, 1200, rigid::kMaxSubsteps);
    if (!finite_scalar(spec.radius_m) || spec.radius_m < 1e-3 || spec.radius_m > 100.0) {
        fail("drop sphere radius must be in [1e-3, 100] m");
    }
    if (!finite_scalar(spec.initial_y_m) || spec.initial_y_m < spec.radius_m || spec.initial_y_m > 1000.0) {
        fail("initial_y must be >= sphere radius (0.25 m) and <= 1000 m");
    }
    if (!finite_scalar(spec.mass_kg) || spec.mass_kg < rigid::kMinDynamicMassKg || spec.mass_kg > 1e6) {
        fail("invalid drop mass");
    }
    if (!finite_scalar(spec.restitution) || spec.restitution < 0.0 || spec.restitution > 1.0) {
        fail("restitution must be in [0, 1]");
    }
    if (!finite_scalar(spec.friction) || spec.friction < 0.0 || spec.friction > 10.0) {
        fail("friction must be in [0, 10]");
    }
    if (!finite_vec(spec.gravity) || std::hypot(spec.gravity.x, spec.gravity.y, spec.gravity.z) > 1e4) {
        fail("invalid gravity");
    }

    rigid::WorldConfig wcfg;
    wcfg.gravity = spec.gravity;
    wcfg.substeps = spec.substeps;
    wcfg.velocity_iterations = 20;
    wcfg.position_iterations = 6;
    wcfg.restitution_velocity_threshold = 0.05;
    wcfg.use_split_impulse = true;

    rigid::RigidWorld world(wcfg);
    auto floor = rigid::RigidBody::make_static_plane({0.0, 1.0, 0.0}, 0.0);
    floor.name = "ground_plane";
    floor.restitution = spec.restitution;
    floor.friction = spec.friction;
    floor.color = {0.32, 0.35, 0.40};
    world.add_body(floor);

    auto ball = rigid::RigidBody::make_sphere(spec.radius_m, spec.mass_kg, {0.0, spec.initial_y_m, 0.0});
    ball.name = "drop_sphere";
    ball.restitution = spec.restitution;
    ball.friction = spec.friction;
    ball.color = {0.88, 0.34, 0.20};
    const std::size_t ball_id = world.add_body(ball);

    DropResult result;
    result.spec = spec;
    result.trajectory.reserve(spec.steps + 1);

    const auto m0 = world.metrics();
    result.trajectory.push_back({0, 0.0, spec.initial_y_m, 0.0, 0.0, m0.kinetic_energy_j, m0.potential_energy_j});

    const auto ropts = rigid_export_opts();
    auto snapshot_scene = [&]() {
        Scene s = world.export_scene(ropts);
        frame_camera_for_dynamic_bodies(s, world.bodies(), {0.0, spec.initial_y_m * 0.5, 0.0});
        return s;
    };
    if (out_frames) {
        out_frames->clear();
        maybe_capture(out_frames, 0, 0.0, frame_stride, spec.steps, snapshot_scene());
    }

    double max_pen = 0.0;
    bool saw_upward_after_impact = false;
    double max_bounce_y = spec.radius_m;
    double post_impact_max_y = spec.radius_m;

    for (std::size_t step = 1; step <= spec.steps; ++step) {
        const double prev_vy = world.body(ball_id).linear_velocity.y;
        world.step(spec.dt_s);
        const auto m = world.metrics();
        const auto& b = world.body(ball_id);
        const double post_pen = std::max(0.0, spec.radius_m - b.position.y);
        max_pen = std::max(max_pen, post_pen);

        if (!result.impact_step.has_value() && (!world.last_contacts().empty() || b.linear_velocity.y > prev_vy + 0.05)) {
            result.impact_step = step;
            post_impact_max_y = b.position.y;
        }
        if (result.impact_step.has_value()) {
            post_impact_max_y = std::max(post_impact_max_y, b.position.y);
            if (b.linear_velocity.y > 0.05) {
                saw_upward_after_impact = true;
            }
            if (saw_upward_after_impact) {
                max_bounce_y = std::max(max_bounce_y, b.position.y);
            }
        }

        result.trajectory.push_back({
            step,
            m.simulation_time_s,
            b.position.y,
            b.linear_velocity.y,
            post_pen,
            m.kinetic_energy_j,
            m.potential_energy_j
        });

        if (out_frames) {
            maybe_capture(out_frames, step, m.simulation_time_s, frame_stride, spec.steps, snapshot_scene());
        }
    }

    const auto final_m = world.metrics();
    const auto& final_b = world.body(ball_id);
    result.final_y_m = final_b.position.y;
    result.final_vy_mps = final_b.linear_velocity.y;
    result.max_penetration_m = max_pen;
    result.max_bounce_y_m = result.impact_step.has_value()
                                ? (saw_upward_after_impact ? max_bounce_y : post_impact_max_y)
                                : final_b.position.y;
    result.bounce_height_above_contact_m = result.impact_step.has_value()
                                               ? std::max(0.0, result.max_bounce_y_m - spec.radius_m)
                                               : 0.0;
    result.kinetic_energy_j = final_m.kinetic_energy_j;
    result.potential_energy_j = final_m.potential_energy_j;
    result.active_contacts = final_m.active_contacts;
    result.scene = snapshot_scene();
    return result;
}

CollideResult run_rigid_collide(const CollideSpec& spec,
                                std::vector<SequenceFrame>* out_frames,
                                std::size_t frame_stride) {
    validate_step_budget(spec.dt_s, spec.substeps, spec.steps, 1200, rigid::kMaxSubsteps);
    if (spec.box_count == 0 || spec.box_count > 32) {
        fail("box_count must be in [1, 32]");
    }
    if (!finite_scalar(spec.box_half_extent_m) || spec.box_half_extent_m < 0.05 || spec.box_half_extent_m > 10.0) {
        fail("invalid box_half_extent_m");
    }
    if (!finite_scalar(spec.box_mass_kg) || spec.box_mass_kg < rigid::kMinDynamicMassKg || spec.box_mass_kg > 1e6) {
        fail("invalid box_mass_kg");
    }
    if (!finite_scalar(spec.restitution) || spec.restitution < 0.0 || spec.restitution > 1.0) {
        fail("invalid restitution");
    }
    if (!finite_scalar(spec.friction) || spec.friction < 0.0 || spec.friction > 10.0) {
        fail("invalid friction");
    }

    rigid::WorldConfig wcfg;
    wcfg.gravity = spec.gravity;
    wcfg.substeps = spec.substeps;
    wcfg.velocity_iterations = 24;
    wcfg.position_iterations = 8;
    wcfg.use_split_impulse = true;

    rigid::RigidWorld world(wcfg);
    auto floor = rigid::RigidBody::make_static_plane({0.0, 1.0, 0.0}, 0.0);
    floor.name = "ground_plane";
    floor.friction = spec.friction;
    floor.restitution = spec.restitution;
    floor.color = {0.32, 0.35, 0.39};
    world.add_body(floor);

    const double h = spec.box_half_extent_m;
    std::vector<Vec3> initial_positions;

    if (spec.mode == CollideMode::Ramp) {
        auto ramp = rigid::RigidBody::make_static_mesh(make_wedge_ramp(3.6, 1.8, 3.0), {-1.8, 0.0, 0.0});
        ramp.name = "ramp_wedge";
        ramp.friction = 0.12;
        ramp.color = {0.46, 0.49, 0.54};
        world.add_body(ramp);

        for (std::size_t i = 0; i < spec.box_count; ++i) {
            const double z = (static_cast<double>(i) - 0.5 * (spec.box_count - 1)) * (1.8 * h + 0.15);
            if (i % 2 == 0) {
                auto b = rigid::RigidBody::make_box({h * 0.6, h * 0.6, h * 0.6}, spec.box_mass_kg, {-1.0, 2.0, z});
                b.name = "ramp_box_" + std::to_string(i);
                b.friction = 0.12;
                b.restitution = spec.restitution;
                b.color = {0.26, 0.58, 0.85};
                initial_positions.push_back(b.position);
                world.add_body(b);
            } else {
                auto s = rigid::RigidBody::make_sphere(h * 0.6, spec.box_mass_kg, {-1.0, 2.0, z});
                s.name = "ramp_sphere_" + std::to_string(i);
                s.friction = 0.12;
                s.restitution = spec.restitution;
                s.color = {0.86, 0.48, 0.22};
                initial_positions.push_back(s.position);
                world.add_body(s);
            }
        }
    } else {
        const std::size_t stack_n = (spec.mode == CollideMode::Impact && spec.box_count > 1)
                                        ? (spec.box_count - 1)
                                        : spec.box_count;
        const std::array<Vec3, 4> palette{{
            {0.82, 0.34, 0.24},
            {0.26, 0.58, 0.82},
            {0.34, 0.72, 0.42},
            {0.86, 0.68, 0.24}
        }};
        for (std::size_t i = 0; i < stack_n; ++i) {
            const double y = h + 2.0 * h * static_cast<double>(i);
            auto b = rigid::RigidBody::make_box({h, h, h}, spec.box_mass_kg, {0.0, y, 0.0});
            b.name = "stack_box_" + std::to_string(i);
            b.friction = spec.friction;
            b.restitution = (spec.mode == CollideMode::Stack) ? 0.0 : spec.restitution;
            if (i % 2 == 1) {
                b.orientation = quat_axis_angle({0.0, 1.0, 0.0}, std::numbers::pi / 12.0);
            }
            b.color = palette[i % palette.size()];
            initial_positions.push_back(b.position);
            world.add_body(b);
        }
        if (spec.mode == CollideMode::Impact) {
            auto proj = rigid::RigidBody::make_box({h * 0.8, h * 0.8, h * 0.8}, spec.box_mass_kg * 1.5,
                                                   {-2.2, h * 1.8, 0.0});
            proj.name = "impact_projectile";
            proj.linear_velocity = {5.5, 0.0, 0.0};
            proj.friction = spec.friction;
            proj.restitution = spec.restitution;
            proj.color = {0.92, 0.26, 0.22};
            initial_positions.push_back(proj.position);
            world.add_body(proj);
        }
    }

    const auto ropts = rigid_export_opts();
    auto snapshot_scene = [&]() {
        Scene s = world.export_scene(ropts);
        frame_camera_for_dynamic_bodies(s, world.bodies(), {0.0, h * static_cast<double>(spec.box_count), 0.0});
        return s;
    };
    if (out_frames) {
        out_frames->clear();
        maybe_capture(out_frames, 0, 0.0, frame_stride, spec.steps, snapshot_scene());
    }

    double worst_pen = 0.0;
    for (std::size_t step = 1; step <= spec.steps; ++step) {
        world.step(spec.dt_s);
        const auto m = world.metrics();
        worst_pen = std::max(worst_pen, m.max_penetration_m);
        if (out_frames) {
            maybe_capture(out_frames, step, m.simulation_time_s, frame_stride, spec.steps, snapshot_scene());
        }
    }

    const auto final_m = world.metrics();
    CollideResult res;
    res.spec = spec;
    res.max_penetration_m = worst_pen;
    res.final_penetration_m = final_m.max_penetration_m;
    res.active_contacts = final_m.active_contacts;
    res.broadphase_pairs = final_m.broadphase_pairs;
    res.kinetic_energy_j = final_m.kinetic_energy_j;
    res.potential_energy_j = final_m.potential_energy_j;

    std::size_t dyn_idx = 0;
    for (std::size_t i = 0; i < world.bodies().size(); ++i) {
        const auto& b = world.bodies()[i];
        if (b.motion == rigid::MotionType::Static) continue;
        res.bodies.push_back({i, b.name, b.position, b.orientation, b.linear_velocity, b.angular_velocity});
        const double spd = std::hypot(b.linear_velocity.x, b.linear_velocity.y, b.linear_velocity.z);
        res.max_linear_speed_mps = std::max(res.max_linear_speed_mps, spd);
        if (dyn_idx < initial_positions.size()) {
            const Vec3 d = b.position - initial_positions[dyn_idx];
            res.max_lateral_drift_m = std::max(res.max_lateral_drift_m, std::hypot(d.x, d.z));
        }
        ++dyn_idx;
    }
    res.scene = snapshot_scene();
    return res;
}

ClothSimResult run_cloth_sim(const ClothSimSpec& spec,
                             std::vector<SequenceFrame>* out_frames,
                             std::size_t frame_stride) {
    validate_step_budget(spec.dt_s, spec.substeps, spec.steps, 1200, cloth::kMaxSubsteps);
    if (!finite_vec(spec.gravity) || std::hypot(spec.gravity.x, spec.gravity.y, spec.gravity.z) > 1e4) {
        fail("invalid gravity");
    }

    cloth::CollisionWorld world;
    cloth::ClothState state;
    ClothSimResult out;
    out.mode = spec.mode;
    out.dt_s = spec.dt_s;
    out.substeps = spec.substeps;
    out.steps = spec.steps;

    cloth::SolverConfig cfg;
    cfg.dt = spec.dt_s;
    cfg.substeps = spec.substeps;
    cfg.constraint_iterations = 3;
    cfg.gravity = spec.gravity;

    if (spec.mode == ClothMode::SphereDrape) {
        cloth::ClothParams params;
        params.stretch_compliance = 1e-7;
        params.shear_compliance = 5e-4;
        params.bend_compliance = 200.0;
        params.thickness_m = 0.008;
        params.enable_strain_limiting = true;
        params.max_edge_stretch = 1.06;
        params.strain_iterations = 6;
        params.damping = 0.03;

        const std::size_t nx = 14, ny = 14;
        state = cloth::make_cloth_grid(nx, ny, 1.4, 1.4, {0.0, 0.86, 0.0}, params, true);
        state.pin_vertex(0);
        state.pin_vertex(ny * (nx + 1) + nx);

        out.collider_sphere_center = {0.0, 0.50, 0.0};
        out.collider_sphere_radius_m = 0.35;
        world.add_sphere(cloth::SphereCollider{out.collider_sphere_center, out.collider_sphere_radius_m, 0.6});
        world.add_plane(cloth::PlaneCollider{{0.0, -0.5, 0.0}, {0.0, 1.0, 0.0}, 0.6});
    } else if (spec.mode == ClothMode::SoftBodyDrop) {
        cloth::ClothParams params;
        params.stretch_compliance = 2e-4;
        params.volume_compliance = 0.0;
        params.thickness_m = 0.005;
        params.damping = 0.03;
        params.enable_strain_limiting = false;

        cfg.constraint_iterations = 4;
        state = cloth::make_soft_box({-0.2, 0.5, -0.2}, {0.2, 0.9, 0.2}, 3, 3, 3, params);
        world.add_plane(cloth::PlaneCollider{{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.7});
    } else {
        if (!spec.posed_scene) {
            fail("ClothMode::RigDrape requires a valid posed_scene");
        }
        validate_scene(*spec.posed_scene);
        const Bounds rb = scene_bounds(*spec.posed_scene);
        out.has_rig_bounds = true;
        out.rig_bounds = rb;

        world.add_scene(*spec.posed_scene, 0.55);
        world.add_plane(cloth::PlaneCollider{{0.0, rb.min.y - 0.01, 0.0}, {0.0, 1.0, 0.0}, 0.6});

        const Vec3 center{(rb.min.x + rb.max.x) * 0.5, rb.max.y + 0.04, (rb.min.z + rb.max.z) * 0.5};
        const Vec3 ext = rb.max - rb.min;
        const double span_x = std::clamp(std::max(ext.x, ext.z) * 0.95, 0.6, 4.0);
        const double span_z = std::clamp(std::max(ext.x, ext.z) * 0.95, 0.6, 4.0);

        cloth::ClothParams params;
        params.stretch_compliance = 1e-7;
        params.shear_compliance = 0.2;
        params.bend_compliance = 180.0;
        params.thickness_m = 0.012;
        params.enable_strain_limiting = true;
        params.max_edge_stretch = 1.08;
        params.min_edge_compress = 0.25;
        params.strain_iterations = 6;
        params.enable_edge_collision = true;
        params.damping = 0.04;

        const std::size_t nx = 14, ny = 14;
        state = cloth::make_cloth_grid(nx, ny, span_x, span_z, center, params, true);
        // Pin two opposite corners near the top of the cape/drape so it wraps the posed character cleanly.
        state.pin_vertex(0);
        state.pin_vertex(nx);
    }

    Material cloth_mat = cloth::default_cloth_material();
    cloth_mat.base_color = (spec.mode == ClothMode::SoftBodyDrop) ? Vec3{0.25, 0.62, 0.78} : Vec3{0.76, 0.28, 0.22};
    cloth_mat.roughness = 0.65;

    Material col_mat = cloth::default_collider_material();
    col_mat.base_color = {0.42, 0.45, 0.50};

    Light light;
    light.direction = {-0.55, -1.0, -0.45};
    light.color = {1.0, 1.0, 1.0};
    light.intensity = 2.6;
    light.angular_radius_degrees = 1.5;

    if (out_frames) {
        out_frames->clear();
        maybe_capture(out_frames, 0, 0.0, frame_stride, spec.steps,
                      cloth::export_scene_with_colliders(state, world, cloth_mat, col_mat, nullptr, &light));
    }

    cloth::ClothDiagnostics diag = cloth::compute_diagnostics(state, world);
    for (std::size_t step = 1; step <= spec.steps; ++step) {
        diag = cloth::step(state, world, cfg);
        if (out_frames) {
            maybe_capture(out_frames, step, static_cast<double>(step) * spec.dt_s,
                          frame_stride, spec.steps,
                          cloth::export_scene_with_colliders(state, world, cloth_mat, col_mat, nullptr, &light));
        }
    }

    out.diagnostics = diag;
    out.scene = cloth::export_scene_with_colliders(state, world, cloth_mat, col_mat, nullptr, &light);
    return out;
}

ParticleSimResult run_particle_sim(const ParticleSimSpec& spec,
                                   std::vector<SequenceFrame>* out_frames,
                                   std::size_t frame_stride) {
    validate_step_budget(spec.dt_s, spec.substeps, spec.steps, 1200, particles::kMaxSubsteps);
    if (spec.emit_count == 0 || spec.emit_count > 20000) {
        fail("emit_count must be in [1, 20000]");
    }
    if (!finite_vec(spec.gravity) || std::hypot(spec.gravity.x, spec.gravity.y, spec.gravity.z) > 1e4) {
        fail("invalid gravity");
    }

    particles::Emitter em;
    em.type = spec.emitter_type;
    em.seed = spec.seed;
    em.position = {0.0, 1.4, 0.0};
    em.normal = {0.0, 1.0, 0.0};
    em.disk_radius = 0.45;
    if (spec.emitter_type == particles::EmitterType::MeshSurface) {
        em.surface_mesh = particles::make_box_mesh({-0.35, 1.2, -0.35}, {0.35, 1.5, 0.35});
    }
    em.rate = 0.0;
    em.base_velocity = {0.0, 1.5, 0.0};
    em.normal_speed_min = 0.5;
    em.normal_speed_max = 1.8;
    em.cone_angle_rad = 0.45;
    em.velocity_jitter = 0.35;
    em.radius_min = 0.025;
    em.radius_max = 0.045;
    em.mass_min = 0.5;
    em.mass_max = 1.5;
    em.lifetime_min = 6.0;
    em.lifetime_max = 10.0;
    em.color_min = {0.25, 0.55, 0.18};
    em.color_max = {0.95, 0.85, 0.96};

    particles::ParticleSystemConfig pcfg;
    pcfg.max_particles = std::max<std::size_t>(4096u, spec.emit_count * 2u);
    pcfg.gravity = spec.gravity;
    pcfg.linear_drag = 0.05;
    pcfg.emitters.push_back(std::move(em));
    pcfg.vortices.push_back({{0.0, 0.8, 0.0}, {0.0, 1.0, 0.0}, 1.2, 0.4, 0.25, 2.5});
    pcfg.turbulence.push_back({spec.seed ^ 0x9E3779B97F4A7C15ULL, 0.6, 1.5, 1.0, 2});
    pcfg.planes.push_back({{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.65, 0.15});

    particles::ParticleSystem sys(pcfg);
    sys.emit_burst(0, spec.emit_count);

    particles::SceneExportOptions eopts;
    eopts.proxy_shape = particles::ProxyShape::Icosahedron;
    eopts.include_ground_plane = true;
    eopts.ground_y = 0.0;
    eopts.ground_half_extent = 3.5;

    if (out_frames) {
        out_frames->clear();
        maybe_capture(out_frames, 0, 0.0, frame_stride, spec.steps,
                      particles::build_particle_scene(sys.active_particles(), eopts));
    }

    for (std::size_t step = 1; step <= spec.steps; ++step) {
        sys.step(spec.dt_s, spec.substeps);
        if (out_frames) {
            maybe_capture(out_frames, step, sys.stats().sim_time, frame_stride, spec.steps,
                          particles::build_particle_scene(sys.active_particles(), eopts));
        }
    }

    ParticleSimResult res;
    res.spec = spec;
    res.stats = sys.stats();
    res.conserved = (res.stats.dropped_on_capacity == 0) &&
                    (res.stats.total_emitted == res.stats.active_count + res.stats.total_culled);
    res.active_particles = sys.active_particles();
    if (!res.active_particles.empty()) {
        res.has_bounds = true;
        Bounds b{res.active_particles[0].position, res.active_particles[0].position};
        for (const auto& p : res.active_particles) {
            b.min.x = std::min(b.min.x, p.position.x);
            b.min.y = std::min(b.min.y, p.position.y);
            b.min.z = std::min(b.min.z, p.position.z);
            b.max.x = std::max(b.max.x, p.position.x);
            b.max.y = std::max(b.max.y, p.position.y);
            b.max.z = std::max(b.max.z, p.position.z);
        }
        res.bounds = b;
    }
    res.scene = particles::build_particle_scene(res.active_particles, eopts);
    return res;
}

FluidSimResult run_fluid_sim(const FluidSimSpec& spec,
                             std::vector<SequenceFrame>* out_frames,
                             std::size_t frame_stride) {
    validate_step_budget(spec.dt_s, spec.substeps, spec.steps, 600, 16);
    if (!finite_vec(spec.gravity) || std::hypot(spec.gravity.x, spec.gravity.y, spec.gravity.z) > 1e4) {
        fail("invalid gravity");
    }

    const Vec3 cmin{-0.6, 0.0, -0.4};
    const Vec3 cmax{0.6, 1.2, 0.4};

    particles::FluidConfig fcfg;
    fcfg.max_particles = 4096;
    fcfg.rest_density = 1000.0;
    fcfg.smoothing_radius = 0.1;
    fcfg.particle_radius = 0.025;
    fcfg.solver_iterations = 4;
    fcfg.xsph_viscosity = 0.02;
    fcfg.gravity = spec.gravity;
    fcfg.boxes.push_back({cmin, cmax, true, 0.1, 0.05});

    particles::FluidSolver solver(fcfg);
    auto init_particles = particles::make_fluid_block(
        {-0.55, 0.04, -0.35}, {-0.05, 0.60, 0.35}, 0.05, fcfg.rest_density);
    solver.set_particles(init_particles);

    // Optional flexible cloth screen inside tank for ClothCoupled mode
    cloth::ClothState cloth_state;
    cloth::CollisionWorld cloth_world;
    cloth::SolverConfig cloth_cfg;
    if (spec.mode == FluidMode::ClothCoupled) {
        cloth::ClothParams cp;
        cp.area_density_kg_m2 = 2.0;
        cp.stretch_compliance = 1e-7;
        cp.shear_compliance = 5e-4;
        cp.bend_compliance = 120.0;
        cp.thickness_m = 0.012;
        cp.damping = 0.08;
        cp.enable_strain_limiting = true;
        cp.max_edge_stretch = 1.06;
        cp.strain_iterations = 4;
        const std::size_t nx = 8, ny = 8;
        cloth_state = cloth::make_cloth_grid(nx, ny, 0.68, 0.56, {0.02, 0.60, 0.0}, cp, false);
        // Hang flexible baffle at X=0.02 across the tank depth so dam-break wave slams into it
        for (std::size_t iy = 0; iy <= ny; ++iy) {
            for (std::size_t ix = 0; ix <= nx; ++ix) {
                const std::size_t idx = iy * (nx + 1) + ix;
                const double u = static_cast<double>(ix) / static_cast<double>(nx) - 0.5;
                const double v = static_cast<double>(iy) / static_cast<double>(ny);
                const Vec3 p{0.02, 0.60 - 0.56 * v, u * 0.68};
                cloth_state.positions[idx] = p;
                cloth_state.prev_positions[idx] = p;
                cloth_state.rest_positions[idx] = p;
            }
        }
        for (auto& dc : cloth_state.distance_constraints) {
            const Vec3 d = cloth_state.positions[dc.i] - cloth_state.positions[dc.j];
            dc.rest_length = std::hypot(d.x, d.y, d.z);
        }
        for (std::size_t ix = 0; ix <= nx; ++ix) {
            cloth_state.pin_vertex(ix);
        }
        cloth_state.pin_vertex(ny * (nx + 1));
        cloth_state.pin_vertex(ny * (nx + 1) + nx);
        cloth_world.add_plane(cloth::PlaneCollider{{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.5});
        cloth_world.add_plane(cloth::PlaneCollider{{cmax.x, 0.0, 0.0}, {-1.0, 0.0, 0.0}, 0.5});
        cloth_world.add_plane(cloth::PlaneCollider{{cmin.x, 0.0, 0.0}, {1.0, 0.0, 0.0}, 0.5});
        cloth_cfg.dt = spec.dt_s;
        cloth_cfg.substeps = 4;
        cloth_cfg.gravity = spec.gravity;
    }

    auto build_scene = [&]() {
        particles::SceneExportOptions eopts;
        eopts.proxy_shape = particles::ProxyShape::Icosahedron;
        eopts.include_ground_plane = true;
        eopts.ground_y = 0.0;
        eopts.ground_half_extent = 2.0;
        Scene s = particles::build_particle_scene(solver.particles(), eopts);
        if (spec.mode == FluidMode::ClothCoupled) {
            Material cm = cloth::default_cloth_material();
            cm.base_color = {0.86, 0.36, 0.24};
            const std::size_t mat_id = s.materials.size();
            s.materials.push_back(cm);
            Mesh cm_mesh = cloth::export_mesh(cloth_state);
            cm_mesh.material = mat_id;
            const std::size_t mesh_id = s.meshes.size();
            s.meshes.push_back(std::move(cm_mesh));
            s.nodes.push_back({"coupled_cloth", -1, Mat4{}, {mesh_id}});
            validate_scene(s);
        }
        return s;
    };

    if (out_frames) {
        out_frames->clear();
        maybe_capture(out_frames, 0, 0.0, frame_stride, spec.steps, build_scene());
    }

    FluidSimResult res;
    res.spec = spec;
    res.container_min = cmin;
    res.container_max = cmax;

    particles::FluidMetrics metrics = solver.metrics();
    for (std::size_t step = 1; step <= spec.steps; ++step) {
        if (spec.mode == FluidMode::ClothCoupled) {
            particles::ClothMeshView view{
                cloth_state.positions,
                cloth_state.velocities,
                cloth_state.inv_masses,
                cloth_state.surface_indices,
                0.012
            };
            particles::ClothFluidConfig cf_cfg;
            cf_cfg.fluid_density = fcfg.rest_density;
            cf_cfg.drag_coefficient = 1.2;
            cf_cfg.coupling_radius = 0.08;
            const auto cres = particles::couple_cloth_fluid(solver.mutable_particles(), view, cf_cfg, spec.dt_s);
            res.wetted_triangles += cres.wetted_triangles;
            res.reflected_particles += cres.reflected_particles;
            res.net_cloth_drag_impulse = res.net_cloth_drag_impulse + cres.net_cloth_drag_impulse;
            res.net_cloth_contact_impulse = res.net_cloth_contact_impulse + cres.net_cloth_contact_impulse;
            for (std::size_t vi = 0; vi < cloth_state.positions.size(); ++vi) {
                if (cloth_state.inv_masses[vi] > 0.0) {
                    const double m_v = 1.0 / cloth_state.inv_masses[vi];
                    const double m_eff = m_v + 0.35; // added-mass stabilization for explicit coupling
                    Vec3 dv = cres.vertex_forces[vi] * (spec.dt_s / m_eff);
                    const double dv_len = std::hypot(dv.x, dv.y, dv.z);
                    if (dv_len > 1.5) dv = dv * (1.5 / dv_len);
                    cloth_state.velocities[vi] = cloth_state.velocities[vi] + dv;
                }
            }
            cloth::step(cloth_state, cloth_world, cloth_cfg);
        }
        metrics = solver.step(spec.dt_s, spec.substeps);
        if (out_frames) {
            maybe_capture(out_frames, step, metrics.sim_time, frame_stride, spec.steps, build_scene());
        }
    }

    res.metrics = metrics;
    const auto& pts = solver.particles();
    if (!pts.empty()) {
        Vec3 pmin = pts[0].position;
        Vec3 pmax = pts[0].position;
        bool inside = true;
        constexpr double eps = 5e-3;
        for (const auto& p : pts) {
            pmin.x = std::min(pmin.x, p.position.x);
            pmin.y = std::min(pmin.y, p.position.y);
            pmin.z = std::min(pmin.z, p.position.z);
            pmax.x = std::max(pmax.x, p.position.x);
            pmax.y = std::max(pmax.y, p.position.y);
            pmax.z = std::max(pmax.z, p.position.z);
            if (p.position.x < cmin.x - eps || p.position.x > cmax.x + eps ||
                p.position.y < cmin.y - eps || p.position.y > cmax.y + eps ||
                p.position.z < cmin.z - eps || p.position.z > cmax.z + eps) {
                inside = false;
            }
        }
        res.min_particle_pos = pmin;
        res.max_particle_pos = pmax;
        res.contained = inside;
    }
    res.scene = build_scene();
    return res;
}

FractureSimResult run_fracture_sim(const FractureSimSpec& spec,
                                   std::vector<SequenceFrame>* out_frames,
                                   std::size_t frame_stride) {
    validate_step_budget(spec.dt_s, 1, spec.steps, 600, 1);
    if (!finite_scalar(spec.impulse) || spec.impulse < 0.0 || spec.impulse > 1e6) {
        fail("impulse must be finite and in [0, 1e6]");
    }
    if (!finite_scalar(spec.impulse_threshold) || spec.impulse_threshold < 0.0 || spec.impulse_threshold > 1e6) {
        fail("invalid impulse_threshold");
    }
    if (spec.max_fragments < 2 || spec.max_fragments > 64) {
        fail("fragments must be in [2, 64]");
    }
    if (!finite_scalar(spec.box_half_extent_m) || spec.box_half_extent_m < 0.05 || spec.box_half_extent_m > 10.0) {
        fail("invalid box_half_extent_m");
    }
    if (!finite_scalar(spec.total_mass_kg) || spec.total_mass_kg <= 0.0 || spec.total_mass_kg > 1e6) {
        fail("invalid total_mass_kg");
    }

    const double h = spec.box_half_extent_m;
    const Mesh box = particles::make_box_mesh({-h, h, -h}, {h, 3.0 * h, h}, 0);

    particles::FractureConfig fcfg;
    fcfg.seed = spec.seed;
    fcfg.num_fragments = spec.max_fragments;
    fcfg.max_fragments = spec.max_fragments;
    fcfg.impulse_threshold = spec.impulse_threshold;
    fcfg.total_mass = spec.total_mass_kg;
    fcfg.impact_point = {0.0, 2.0 * h, h};
    fcfg.impact_normal = {0.0, 0.0, -1.0};
    fcfg.impact_impulse = spec.impulse;
    fcfg.ejection_speed = 1.4;
    fcfg.dust_count = spec.dust_count;

    const particles::FractureResult f_res = particles::fracture_voronoi(box, fcfg);

    // Advance dust particles in a ParticleSystem with ground bounce, and advance shard node transforms.
    particles::ParticleSystemConfig pcfg;
    pcfg.max_particles = std::max<std::size_t>(1024, f_res.dust_particles.size() * 2 + 64);
    pcfg.gravity = {0.0, -9.81, 0.0};
    pcfg.linear_drag = 0.25;
    pcfg.planes.push_back({{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.4, 0.2});
    particles::ParticleSystem dust_sys(pcfg);
    for (const auto& dp : f_res.dust_particles) {
        dust_sys.add_particle(dp);
    }

    std::vector<Vec3> shard_offsets(f_res.shards.size(), Vec3{});
    std::vector<Vec3> shard_vels(f_res.shards.size(), Vec3{});
    std::vector<double> shard_min_ys(f_res.shards.size(), 0.0);
    for (std::size_t i = 0; i < f_res.shards.size(); ++i) {
        shard_vels[i] = f_res.fractured ? f_res.shards[i].initial_velocity : Vec3{};
        double min_y = 1e9;
        for (const auto& v : f_res.shards[i].mesh.vertices) {
            min_y = std::min(min_y, v.position.y);
        }
        shard_min_ys[i] = min_y;
    }

    auto build_step_scene = [&]() {
        particles::SceneExportOptions eopts;
        eopts.proxy_shape = particles::ProxyShape::Octahedron;
        eopts.include_ground_plane = true;
        eopts.ground_y = 0.0;
        eopts.ground_half_extent = 4.0;
        eopts.auto_frame_camera = false;
        Scene s = particles::build_simulation_scene(dust_sys.active_particles(), f_res.shards, eopts);
        std::size_t shard_i = 0;
        for (auto& node : s.nodes) {
            if (node.name.rfind("shard_node_", 0) == 0 && shard_i < shard_offsets.size()) {
                node.local = translation(shard_offsets[shard_i]);
                ++shard_i;
            }
        }
        const Bounds b = scene_bounds(s);
        const Vec3 center{(b.min.x + b.max.x) * 0.5, std::max(0.5, (b.min.y + b.max.y) * 0.5), (b.min.z + b.max.z) * 0.5};
        s.camera.target = center;
        s.camera.position = center + Vec3{2.2, 1.4, 2.8};
        s.camera.up = {0.0, 1.0, 0.0};
        s.camera.fov_y_degrees = 45.0;
        validate_scene(s);
        return s;
    };

    if (out_frames) {
        out_frames->clear();
        maybe_capture(out_frames, 0, 0.0, frame_stride, spec.steps, build_step_scene());
    }

    for (std::size_t step = 1; step <= spec.steps; ++step) {
        dust_sys.step(spec.dt_s, 1);
        if (f_res.fractured) {
            for (std::size_t i = 0; i < f_res.shards.size(); ++i) {
                shard_vels[i].y -= 9.81 * spec.dt_s;
                shard_offsets[i] = shard_offsets[i] + shard_vels[i] * spec.dt_s;
                if (shard_min_ys[i] + shard_offsets[i].y < 0.0) {
                    shard_offsets[i].y = -shard_min_ys[i];
                    if (shard_vels[i].y < 0.0) shard_vels[i].y *= -0.25;
                    shard_vels[i].x *= 0.85;
                    shard_vels[i].z *= 0.85;
                }
            }
        }
        if (out_frames) {
            maybe_capture(out_frames, step, static_cast<double>(step) * spec.dt_s,
                          frame_stride, spec.steps, build_step_scene());
        }
    }

    FractureSimResult out;
    out.spec = spec;
    out.fractured = f_res.fractured;
    out.fragment_count = f_res.shards.size();
    out.all_watertight = true;
    for (const auto& sh : f_res.shards) {
        if (!sh.watertight) out.all_watertight = false;
    }
    out.initial_volume_m3 = f_res.input_volume;
    out.total_shard_volume_m3 = f_res.total_shard_volume;
    out.volume_error_rel = f_res.volume_error_rel;
    out.initial_mass_kg = f_res.input_mass;
    out.total_shard_mass_kg = f_res.total_shard_mass;
    out.mass_error_rel = f_res.mass_error_rel;
    out.dust_count = f_res.dust_particles.size();
    out.scene = build_step_scene();
    for (std::size_t i = 0; i < out.scene.meshes.size(); ++i) {
        if (out.scene.meshes[i].name.rfind("shard_", 0) == 0) {
            out.shard_mesh_indices.push_back(i);
        }
    }
    return out;
}

CudaParityResult run_cuda_parity(const CudaParitySpec& spec) {
    if (spec.particle_count == 0 || spec.particle_count > 200000) {
        fail("particle_count must be in [1, 200000]");
    }
    if (spec.steps < 1 || spec.steps > 600) {
        fail("steps must be in [1, 600]");
    }
    if (!std::isfinite(spec.dt_s) || spec.dt_s <= 0.0f || spec.dt_s > 0.5f) {
        fail("invalid dt");
    }
    if (spec.substeps < 1 || spec.substeps > 64) {
        fail("invalid substeps");
    }
    if (spec.solver_iterations < 1 || spec.solver_iterations > 64) {
        fail("invalid solver_iterations");
    }

    cuda::ParticleBatch batch;
    const int grid_n = static_cast<int>(std::min<std::size_t>(24, std::max<std::size_t>(2, static_cast<std::size_t>(std::sqrt(spec.particle_count)))));
    const std::size_t cloth_n = static_cast<std::size_t>(grid_n) * grid_n;
    const float spacing = 0.06f;
    const float half = 0.5f * static_cast<float>(grid_n - 1) * spacing;
    batch.particles.reserve(spec.particle_count);

    for (int z = 0; z < grid_n && batch.particles.size() < spec.particle_count; ++z) {
        for (int x = 0; x < grid_n && batch.particles.size() < spec.particle_count; ++x) {
            const float px = static_cast<float>(x) * spacing - half;
            const float pz = static_cast<float>(z) * spacing - half;
            const bool pinned = (z == 0 && (x == 0 || x == grid_n - 1));
            batch.particles.push_back({{px, 1.35f, pz}, {0.0f, 0.0f, 0.0f}, pinned ? 0.0f : 20.0f, 0.015f});
        }
    }
    if (batch.particles.size() == cloth_n) {
        auto idx = [&](int x, int z) { return z * grid_n + x; };
        const float diag = spacing * std::sqrt(2.0f);
        for (int z = 0; z < grid_n; ++z) {
            for (int x = 0; x < grid_n; ++x) {
                if (x + 1 < grid_n) batch.constraints.push_back({idx(x, z), idx(x + 1, z), spacing, 0.0f});
                if (z + 1 < grid_n) batch.constraints.push_back({idx(x, z), idx(x, z + 1), spacing, 0.0f});
                if (x + 1 < grid_n && z + 1 < grid_n) {
                    batch.constraints.push_back({idx(x, z), idx(x + 1, z + 1), diag, 0.0f});
                    batch.constraints.push_back({idx(x + 1, z), idx(x, z + 1), diag, 0.0f});
                }
            }
        }
    }
    for (std::size_t i = batch.particles.size(); i < spec.particle_count; ++i) {
        const float fx = static_cast<float>(i % 32) * 0.05f - 0.8f;
        const float fz = static_cast<float>((i / 32) % 32) * 0.05f - 0.8f;
        const float fy = 1.6f + static_cast<float>(i / 1024) * 0.06f;
        batch.particles.push_back({{fx, fy, fz}, {0.1f, -0.2f, 0.0f}, 1.0f, 0.02f});
    }

    batch.planes.push_back({{0.0f, 1.0f, 0.0f}, 0.0f, 0.2f, 0.4f});
    batch.spheres.push_back({{0.0f, 0.75f, 0.0f}, 0.42f, 0.1f, 0.4f});

    cuda::StepParams params;
    params.gravity = {0.0f, -9.81f, 0.0f};
    params.dt = spec.dt_s;
    params.damping = 0.04f;
    params.substeps = spec.substeps;
    params.solver_iterations = spec.solver_iterations;
    params.constraint_relaxation = 1.0f;

    CudaParityResult out;
    out.mode = spec.mode;
    out.diagnostic = cuda::physics_cuda_diagnostic();
    out.particle_count = batch.particles.size();
    out.constraint_count = batch.constraints.size();
    out.steps = spec.steps;
    out.dt_s = spec.dt_s;
    out.substeps = spec.substeps;
    out.solver_iterations = spec.solver_iterations;

    cuda::StepResult cpu_res;
    cuda::StepResult gpu_res;

    if (spec.mode == CudaBackendMode::Cpu || spec.mode == CudaBackendMode::Parity) {
        cpu_res = cuda::step_particles_cpu(batch, params, spec.steps);
        out.cpu_ran = true;
        out.backend_cpu = cpu_res.backend;
        out.cpu_compute_seconds = cpu_res.compute_seconds;
    }
    if (spec.mode == CudaBackendMode::Cuda || spec.mode == CudaBackendMode::Parity) {
        // Never silently falls back to CPU; throws std::runtime_error if unavailable.
        gpu_res = cuda::step_particles_cuda(batch, params, spec.steps);
        out.cuda_ran = true;
        out.backend_cuda = gpu_res.backend;
        out.cuda_compute_seconds = gpu_res.compute_seconds;
        out.gpu_alloc_bytes = gpu_res.gpu_alloc_bytes;
        out.vram_free_before_bytes = gpu_res.vram_free_before_bytes;
        out.vram_free_after_bytes = gpu_res.vram_free_after_bytes;
        out.vram_total_bytes = gpu_res.vram_total_bytes;
    }

    if (out.cpu_ran && out.cuda_ran) {
        double pos_sq_err = 0.0, pos_sq_ref = 0.0;
        double vel_sq_err = 0.0, vel_sq_ref = 0.0;
        for (std::size_t i = 0; i < cpu_res.particles.size(); ++i) {
            const auto& a = cpu_res.particles[i];
            const auto& b = gpu_res.particles[i];
            for (float d : {a.position.x - b.position.x, a.position.y - b.position.y, a.position.z - b.position.z}) {
                pos_sq_err += static_cast<double>(d) * d;
                out.pos_max_abs_error = std::max(out.pos_max_abs_error, static_cast<double>(std::fabs(d)));
            }
            pos_sq_ref += static_cast<double>(a.position.x) * a.position.x +
                          static_cast<double>(a.position.y) * a.position.y +
                          static_cast<double>(a.position.z) * a.position.z;
            for (float d : {a.velocity.x - b.velocity.x, a.velocity.y - b.velocity.y, a.velocity.z - b.velocity.z}) {
                vel_sq_err += static_cast<double>(d) * d;
                out.vel_max_abs_error = std::max(out.vel_max_abs_error, static_cast<double>(std::fabs(d)));
            }
            vel_sq_ref += static_cast<double>(a.velocity.x) * a.velocity.x +
                          static_cast<double>(a.velocity.y) * a.velocity.y +
                          static_cast<double>(a.velocity.z) * a.velocity.z;
        }
        out.pos_rel_l2 = std::sqrt(pos_sq_err / std::max(1e-20, pos_sq_ref));
        out.vel_rel_l2 = std::sqrt(vel_sq_err / std::max(1e-20, vel_sq_ref));
    }

    return out;
}

SequenceExportResult export_simulation_sequence(const std::vector<SequenceFrame>& frames,
                                                const SequenceExportSpec& spec) {
    if (frames.empty() || frames.size() > 241) {
        fail("sequence frame count must be in [1, 241]");
    }
    if (spec.fps == 0 || spec.fps > 60 || spec.width == 0 || spec.width > 1024 ||
        spec.height == 0 || spec.height > 1024) {
        fail("sequence fps/dimensions exceed preview limits");
    }
    if (!spec.export_json_frames && !spec.render_ppm_frames) {
        fail("sequence export requires at least one output format");
    }
    if (spec.directory.empty()) {
        fail("sequence output directory cannot be empty");
    }
    const auto st = fs::symlink_status(spec.directory);
    if (fs::exists(st) || fs::is_symlink(st)) {
        fail("sequence output directory already exists (originals protected)");
    }
    if (!fs::create_directory(spec.directory)) {
        fail("cannot create fresh sequence output directory");
    }

    nlohmann::json manifest = nlohmann::json::array();
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto& fr = frames[i];
        validate_scene(fr.scene);
        std::ostringstream stem;
        stem << "frame_" << std::setw(4) << std::setfill('0') << i;
        nlohmann::json entry{
            {"frame", i},
            {"step", fr.step},
            {"time_seconds", fr.time_s}
        };
        if (spec.render_ppm_frames) {
            const std::string ppm_name = stem.str() + ".ppm";
            render_ppm(fr.scene, spec.directory / ppm_name, {spec.width, spec.height});
            entry["ppm"] = ppm_name;
        }
        if (spec.export_json_frames) {
            const std::string json_name = stem.str() + ".json";
            save_scene(fr.scene, spec.directory / json_name);
            entry["scene"] = json_name;
        }
        manifest.push_back(std::move(entry));
    }

    const fs::path manifest_path = spec.directory / "manifest.json";
    nlohmann::json info{
        {"fps", spec.fps},
        {"width", spec.width},
        {"height", spec.height},
        {"frames", std::move(manifest)},
        {"backend", "cpu raster preview"}
    };
    std::ofstream mf(manifest_path);
    if (!mf || !(mf << info.dump(2) << "\n")) {
        throw std::runtime_error("cannot write simulation sequence manifest");
    }
    return {frames.size(), manifest_path};
}

} // namespace meshyni::physics
