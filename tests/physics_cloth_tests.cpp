#include "meshyni/physics_cloth.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

using namespace meshyni;
using namespace meshyni::physics::cloth;

namespace {

unsigned g_checks = 0;

void expect(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(std::string("FAIL: ") + msg);
    ++g_checks;
}

template <class Fn>
void expect_invalid(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        ++g_checks;
        return;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(msg) + " (threw wrong exception: " + e.what() + ")");
    }
    throw std::runtime_error(std::string("FAIL (expected std::invalid_argument): ") + msg);
}

double vec_dist(Vec3 a, Vec3 b) {
    const Vec3 d = a - b;
    return std::hypot(d.x, d.y, d.z);
}

// Build a closed outward-wound triangulated box mesh with clean topology.
Mesh make_closed_box_mesh(Vec3 center, Vec3 half) {
    Mesh m;
    m.name = "box";
    const std::array<Vec3, 8> corners = {
        Vec3{-half.x, -half.y, -half.z}, Vec3{ half.x, -half.y, -half.z},
        Vec3{ half.x,  half.y, -half.z}, Vec3{-half.x,  half.y, -half.z},
        Vec3{-half.x, -half.y,  half.z}, Vec3{ half.x, -half.y,  half.z},
        Vec3{ half.x,  half.y,  half.z}, Vec3{-half.x,  half.y,  half.z}
    };
    for (const auto& c : corners) {
        m.vertices.push_back({center + c, {0, 1, 0}, {0, 0}, std::nullopt});
    }
    m.indices = {
        0,2,1, 0,3,2,
        4,5,6, 4,6,7,
        0,1,5, 0,5,4,
        3,7,6, 3,6,2,
        0,4,7, 0,7,3,
        1,2,6, 1,6,5
    };
    return m;
}

// Helper to append a closed subdivided sphere component into an AnimatedAsset mesh with skinning.
void append_skinned_ellipsoid(
    Mesh& mesh,
    std::vector<Influence>& influences,
    Vec3 center,
    Vec3 radii,
    unsigned joint0,
    double w0,
    unsigned joint1,
    double w1,
    int rings = 8,
    int sectors = 16) {
    const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
    const double pi = std::numbers::pi;

    auto push_v = [&](Vec3 unit_dir) {
        const Vec3 pos{
            center.x + radii.x * unit_dir.x,
            center.y + radii.y * unit_dir.y,
            center.z + radii.z * unit_dir.z
        };
        const Vec3 n{unit_dir.x / radii.x, unit_dir.y / radii.y, unit_dir.z / radii.z};
        const double len = std::hypot(n.x, n.y, n.z);
        mesh.vertices.push_back({pos, len > 0 ? n * (1.0 / len) : Vec3{0, 1, 0}, {0.5, 0.5}, std::nullopt});
        influences.push_back({{joint0, joint1, 0, 0}, {w0, w1, 0.0, 0.0}});
    };

    push_v({0.0, -1.0, 0.0});
    for (int r = 1; r < rings; ++r) {
        const double phi = -0.5 * pi + (pi * r) / rings;
        const double cp = std::cos(phi);
        const double sp = std::sin(phi);
        for (int s = 0; s < sectors; ++s) {
            const double th = (2.0 * pi * s) / sectors;
            push_v({cp * std::cos(th), sp, cp * std::sin(th)});
        }
    }
    push_v({0.0, 1.0, 0.0});
    const std::uint32_t top = static_cast<std::uint32_t>(mesh.vertices.size() - 1);

    // Bottom cap (outward normal -Y)
    for (int s = 0; s < sectors; ++s) {
        const std::uint32_t next_s = static_cast<std::uint32_t>((s + 1) % sectors);
        mesh.indices.insert(mesh.indices.end(), {base, base + 1 + s, base + 1 + next_s});
    }
    // Middle belts (outward radial)
    for (int r = 0; r < rings - 2; ++r) {
        const std::uint32_t row0 = base + 1 + static_cast<std::uint32_t>(r * sectors);
        const std::uint32_t row1 = row0 + static_cast<std::uint32_t>(sectors);
        for (int s = 0; s < sectors; ++s) {
            const std::uint32_t ns = static_cast<std::uint32_t>((s + 1) % sectors);
            mesh.indices.insert(mesh.indices.end(), {
                row0 + s, row1 + s, row1 + ns,
                row0 + s, row1 + ns, row0 + ns
            });
        }
    }
    // Top cap (outward normal +Y)
    const std::uint32_t last_row = base + 1 + static_cast<std::uint32_t>((rings - 2) * sectors);
    for (int s = 0; s < sectors; ++s) {
        const std::uint32_t next_s = static_cast<std::uint32_t>((s + 1) % sectors);
        mesh.indices.insert(mesh.indices.end(), {last_row + s, top, last_row + next_s});
    }
}

// Construct a genuine multi-joint articulated upper-body AnimatedAsset (torso, head, L/R arms)
// with an animation clip raising the right arm horizontally.
AnimatedAsset make_articulated_rig_asset() {
    AnimatedAsset asset;
    Material mat;
    mat.name = "character_armor";
    mat.base_color = {0.25, 0.45, 0.65};
    mat.metallic = 0.2;
    mat.roughness = 0.45;
    asset.scene.materials.push_back(std::move(mat));

    // Nodes: 0=CharacterMesh, 1=TorsoJoint, 2=HeadJoint, 3=ShoulderL, 4=ArmR (shoulder), 5=ForearmR
    asset.scene.nodes = {
        {"Character", -1, Mat4{}, {0}},
        {"Torso",     -1, translation({0.0, 1.0, 0.0}), {}},
        {"Head",       1, translation({0.0, 0.52, 0.0}), {}},
        {"ShoulderL",  1, translation({0.34, 0.35, 0.0}), {}},
        {"ShoulderR",  1, translation({-0.34, 0.35, 0.0}), {}},
        {"ForearmR",   4, translation({-0.32, 0.0, 0.0}), {}}
    };
    for (const auto& n : asset.scene.nodes) {
        asset.rest_trs.push_back(decompose_trs(n.local));
    }
    asset.node_morph_weights.resize(asset.scene.nodes.size());

    // Bind world positions of joints:
    // Torso: (0, 1.0, 0), Head: (0, 1.52, 0), ShoulderL: (0.34, 1.35, 0),
    // ShoulderR: (-0.34, 1.35, 0), ForearmR: (-0.66, 1.35, 0)
    asset.skins.push_back({
        "rig_skin",
        {1, 2, 3, 4, 5},
        {
            translation({0.0, -1.0, 0.0}),
            translation({0.0, -1.52, 0.0}),
            translation({-0.34, -1.35, 0.0}),
            translation({0.34, -1.35, 0.0}),
            translation({0.66, -1.35, 0.0})
        }
    });

    Mesh body;
    body.name = "rigged_torso_arms";
    body.material = 0;
    std::vector<Influence> inf;
    append_skinned_ellipsoid(body, inf, {0.0, 1.18, 0.0}, {0.30, 0.32, 0.18}, 0, 1.0, 0, 0.0, 10, 18);
    append_skinned_ellipsoid(body, inf, {0.0, 1.62, 0.0}, {0.14, 0.16, 0.14}, 1, 1.0, 0, 0.0, 8, 14);
    append_skinned_ellipsoid(body, inf, {0.42, 1.24, 0.0}, {0.11, 0.22, 0.11}, 2, 0.85, 0, 0.15, 8, 14);
    append_skinned_ellipsoid(body, inf, {-0.48, 1.35, 0.0}, {0.20, 0.09, 0.09}, 3, 0.9, 0, 0.1, 8, 14);
    append_skinned_ellipsoid(body, inf, {-0.78, 1.35, 0.0}, {0.18, 0.08, 0.08}, 4, 0.85, 3, 0.15, 8, 14);

    asset.scene.meshes.push_back(std::move(body));
    asset.bindings.push_back({0, 0, 0, std::move(inf)});

    // Clip "PoseArms": rotate right shoulder forward/up and bend forearm slightly + tilt torso
    Clip clip;
    clip.name = "PoseArms";
    clip.duration = 1.0;
    const Vec4 q_id{0, 0, 0, 1};
    const Vec4 q_torso = quat_axis_angle({1, 0, 0}, 0.12);
    const Vec4 q_sh_r = quat_axis_angle({0, 1, 0}, -0.45);
    const Vec4 q_fa_r = quat_axis_angle({0, 0, 1}, 0.55);
    const Vec4 q_sh_l = quat_axis_angle({0, 0, 1}, -0.35);
    clip.channels = {
        {1, ChannelPath::Rotation, Interpolation::Linear, 4, {0.0, 1.0},
         {q_id.x, q_id.y, q_id.z, q_id.w, q_torso.x, q_torso.y, q_torso.z, q_torso.w}},
        {3, ChannelPath::Rotation, Interpolation::Linear, 4, {0.0, 1.0},
         {q_id.x, q_id.y, q_id.z, q_id.w, q_sh_l.x, q_sh_l.y, q_sh_l.z, q_sh_l.w}},
        {4, ChannelPath::Rotation, Interpolation::Linear, 4, {0.0, 1.0},
         {q_id.x, q_id.y, q_id.z, q_id.w, q_sh_r.x, q_sh_r.y, q_sh_r.z, q_sh_r.w}},
        {5, ChannelPath::Rotation, Interpolation::Linear, 4, {0.0, 1.0},
         {q_id.x, q_id.y, q_id.z, q_id.w, q_fa_r.x, q_fa_r.y, q_fa_r.z, q_fa_r.w}}
    };
    asset.clips.push_back(std::move(clip));
    validate_asset(asset);
    return asset;
}

void test_zero_gravity_rest_invariance() {
    ClothParams params;
    params.air_drag = 0.25;
    params.thickness_m = 0.005;
    ClothState cloth = make_cloth_grid(8, 8, 1.0, 1.0, {0.0, 1.0, 0.0}, params, true);
    cloth.pin_vertex(0);
    cloth.pin_vertex(8);

    CollisionWorld world;
    world.add_plane(PlaneCollider{{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.5});

    SolverConfig cfg;
    cfg.dt = 1.0 / 60.0;
    cfg.substeps = 6;
    cfg.gravity = {0.0, 0.0, 0.0};
    cfg.wind = {0.0, 0.0, 0.0};

    const auto initial_pos = cloth.positions;
    const auto diag = simulate(cloth, world, cfg, 30);

    double max_disp = 0.0;
    for (std::size_t i = 0; i < cloth.positions.size(); ++i) {
        max_disp = std::max(max_disp, vec_dist(cloth.positions[i], initial_pos[i]));
    }
    expect(max_disp < 1e-13, "zero-gravity cloth rest invariance");
    expect(std::abs(diag.max_edge_stretch - 1.0) < 1e-12, "zero-gravity cloth rest stretch == 1");
    expect(diag.kinetic_energy_j < 1e-24, "zero-gravity cloth zero kinetic energy");

    // Also verify soft-body zero-gravity rest invariance.
    ClothState soft = make_soft_box({-0.25, 0.5, -0.25}, {0.25, 1.0, 0.25}, 2, 2, 2, params);
    const auto soft_init = soft.positions;
    const auto sdiag = simulate(soft, world, cfg, 30);
    double soft_disp = 0.0;
    for (std::size_t i = 0; i < soft.positions.size(); ++i) {
        soft_disp = std::max(soft_disp, vec_dist(soft.positions[i], soft_init[i]));
    }
    expect(soft_disp < 1e-13, "zero-gravity soft-body rest invariance");
    expect(std::abs(sdiag.volume_ratio - 1.0) < 1e-12, "zero-gravity soft-body rest volume == 1");
}

void test_cloth_drape_over_sphere() {
    ClothParams params;
    params.stretch_compliance = 1e-7;
    params.shear_compliance = 5e-4;
    params.bend_compliance = 200.0;
    params.thickness_m = 0.008;
    params.enable_strain_limiting = true;
    params.max_edge_stretch = 1.06;
    params.strain_iterations = 6;
    params.damping = 0.03;

    const std::size_t nx = 14, ny = 14;
    ClothState cloth = make_cloth_grid(nx, ny, 1.4, 1.4, {0.0, 0.86, 0.0}, params, true);
    // Pin two opposite diagonal corners in place so the cloth drapes cleanly over the sphere below.
    cloth.pin_vertex(0);
    cloth.pin_vertex(ny * (nx + 1) + nx);

    CollisionWorld world;
    world.add_sphere(SphereCollider{{0.0, 0.50, 0.0}, 0.35, 0.6});
    world.add_plane(PlaneCollider{{0.0, -0.5, 0.0}, {0.0, 1.0, 0.0}, 0.6});

    SolverConfig cfg;
    cfg.dt = 1.0 / 60.0;
    cfg.substeps = 8;
    cfg.constraint_iterations = 3;
    cfg.gravity = {0.0, -9.81, 0.0};

    const auto diag = simulate(cloth, world, cfg, 110);
    double min_y = 100.0, max_y = -100.0;
    double min_r_dist = 100.0;
    int within_2cm = 0;
    for (const auto& vp : cloth.positions) {
        min_y = std::min(min_y, vp.y);
        max_y = std::max(max_y, vp.y);
        const double d = std::hypot(vp.x, vp.y - 0.50, vp.z) - 0.35;
        min_r_dist = std::min(min_r_dist, d);
        if (d <= 0.02) ++within_2cm;
    }
    std::cout << "  sphere_drape: min_clear=" << diag.min_clearance_m
              << " max_pen=" << diag.max_penetration_m
              << " max_stretch=" << diag.max_edge_stretch
              << " v_contacts=" << diag.active_contacts
              << " e_contacts=" << diag.edge_contacts
              << " min_r=" << min_r_dist << " within_2cm=" << within_2cm
              << " y=[" << min_y << "," << max_y << "]\n";
    expect(diag.pinned_count == 2, "two corners pinned");
    expect(diag.max_penetration_m <= 1e-4, "sphere drape max_penetration_m bounded");
    expect(diag.min_clearance_m >= -1e-4, "sphere drape min_clearance_m non-penetrating");
    expect(diag.max_edge_stretch <= params.max_edge_stretch + 1e-3, "sphere drape stretch within strain limit");
    expect(diag.active_contacts + diag.edge_contacts >= 4, "cloth actually contacts sphere");

    // Verify cloth draped over sphere rests atop sphere surface while free opposite corners hang lower.
    const std::size_t center_idx = (ny / 2) * (nx + 1) + (nx / 2);
    const std::size_t free_corner_a = nx;
    const std::size_t free_corner_b = ny * (nx + 1);
    expect(cloth.positions[center_idx].y >= 0.84, "cloth center supported atop sphere");
    expect(cloth.positions[free_corner_a].y < 0.50 && cloth.positions[free_corner_b].y < 0.50,
           "free corners drape down below sphere equator");

    // Export mesh & scene and verify UV, material, and smooth normal validity.
    Mesh exported = export_mesh(cloth);
    expect(exported.vertices.size() == cloth.positions.size(), "exported vertex count matches");
    expect(exported.indices == cloth.surface_indices, "exported indices preserved");
    expect(exported.vertices.back().uv.x >= 0.99 && exported.vertices.back().uv.y >= 0.99, "UVs preserved");
    for (const auto& v : exported.vertices) {
        const double nlen = std::hypot(v.normal.x, v.normal.y, v.normal.z);
        expect(std::abs(nlen - 1.0) < 1e-9, "exported normal is unit length");
    }
    Scene sc = export_scene_with_colliders(cloth, world);
    validate_scene(sc);
}

void test_wind_bending_and_analytic_colliders() {
    // 1. Wind deflection + bending stiffness comparison
    ClothParams soft_bend;
    soft_bend.bend_compliance = 200.0;
    soft_bend.air_drag = 1.2;
    soft_bend.thickness_m = 0.005;

    ClothParams stiff_bend = soft_bend;
    stiff_bend.bend_compliance = 0.1;

    auto run_wind_strip = [](const ClothParams& p) {
        ClothState c = make_cloth_grid(6, 8, 0.4, 0.8, {0.0, 1.0, 0.0}, p, false);
        // Clamp top two rows so rotation around pin axis requires actual panel bending.
        for (std::size_t ix = 0; ix <= 13; ++ix) c.pin_vertex(ix);
        CollisionWorld empty_world;
        SolverConfig cfg;
        cfg.dt = 1.0 / 60.0;
        cfg.substeps = 6;
        cfg.gravity = {0.0, -4.0, 0.0};
        cfg.wind = {5.0, 0.0, 4.0}; // wind pushes toward +Z/+X
        simulate(c, empty_world, cfg, 45);
        // Measure average Z deflection of bottom row
        double avg_z = 0.0;
        for (std::size_t ix = 0; ix <= 6; ++ix) {
            avg_z += c.positions[8 * 7 + ix].z;
        }
        return avg_z / 7.0;
    };
    const double z_soft = run_wind_strip(soft_bend);
    const double z_stiff = run_wind_strip(stiff_bend);
    std::cout << "  wind_bend: z_soft=" << z_soft << " z_stiff=" << z_stiff << "\n";
    expect(z_soft > 0.05 && z_stiff > 0.005, "wind deflects hanging cloth strip");
    expect(z_soft > z_stiff, "higher bending compliance bends further under wind than stiff cloth");

    // 2. Capsule + rotated Box collision with edge-collision clearance
    ClothParams p;
    p.thickness_m = 0.008;
    p.enable_edge_collision = true;
    p.max_edge_stretch = 1.05;
    ClothState drape = make_cloth_grid(10, 10, 1.0, 1.0, {0.0, 0.75, 0.0}, p, true);

    CollisionWorld world;
    world.add_capsule(CapsuleCollider{{-0.4, 0.35, 0.0}, {0.4, 0.35, 0.0}, 0.12, 0.7});
    world.add_box(BoxCollider{{0.0, 0.15, 0.0}, {0.25, 0.15, 0.25}, quat_axis_angle({0, 1, 0}, 0.4), 0.7});
    world.add_plane(PlaneCollider{{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.7});

    SolverConfig cfg;
    cfg.dt = 1.0 / 60.0;
    cfg.substeps = 8;
    cfg.constraint_iterations = 3;
    const auto diag = simulate(drape, world, cfg, 90);
    expect(diag.max_penetration_m <= 1e-4, "capsule/box analytic collision bounded penetration");
    expect(diag.max_edge_stretch <= p.max_edge_stretch + 1e-3, "capsule/box drape stretch bounded");

    // 3. Friction check: cloth patch on tilted plane with high vs low friction
    auto run_slope = [](double mu) {
        ClothParams cp;
        cp.thickness_m = 0.004;
        ClothState c = make_cloth_grid(4, 4, 0.3, 0.3, {0.0, 0.0, 0.0}, cp, true);
        // Align patch directly at thickness offset above tilted plane normal (sin(20 deg), cos(20 deg), 0)
        const double ang = 0.35; // ~20 deg; tan(0.35) ~ 0.364
        const Vec3 n{std::sin(ang), std::cos(ang), 0.0};
        for (std::size_t i = 0; i < c.positions.size(); ++i) {
            const Vec3 p0 = c.rest_positions[i];
            const Vec3 rot{p0.x * std::cos(ang), -p0.x * std::sin(ang), p0.z};
            c.positions[i] = rot + n * 0.004;
            c.prev_positions[i] = c.positions[i];
            c.rest_positions[i] = c.positions[i];
        }
        CollisionWorld w;
        w.add_plane(PlaneCollider{{0.0, 0.0, 0.0}, n, mu});
        SolverConfig scfg;
        scfg.dt = 1.0 / 60.0;
        scfg.substeps = 8;
        simulate(c, w, scfg, 60);
        return c.positions[0].x;
    };
    const double slide_low = run_slope(0.05);
    const double slide_high = run_slope(0.8);
    std::cout << "  friction_slope: slide_low=" << slide_low << " slide_high=" << slide_high << "\n";
    expect(slide_low > slide_high + 0.05, "Coulomb friction arrests/slows sliding on inclined plane");
}

void test_soft_body_volume_recovery() {
    CollisionWorld world;
    world.add_plane(PlaneCollider{{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.7});

    SolverConfig cfg;
    cfg.dt = 1.0 / 60.0;
    cfg.substeps = 10;
    cfg.constraint_iterations = 4;
    cfg.gravity = {0.0, -9.81, 0.0};

    // 1. Soft-body tetrahedral box drop onto ground
    ClothParams box_params;
    box_params.stretch_compliance = 2e-4;
    box_params.volume_compliance = 0.0;
    box_params.thickness_m = 0.005;
    box_params.damping = 0.03;
    box_params.enable_strain_limiting = false; // allow natural elastic squash & recovery

    ClothState soft_box = make_soft_box({-0.2, 0.5, -0.2}, {0.2, 0.9, 0.2}, 3, 3, 3, box_params);
    expect(std::abs(soft_box.rest_surface_volume_m3 - 0.064) < 1e-9, "soft box rest volume 0.4^3 = 0.064 m^3");

    double min_y_seen = 10.0;
    double max_vol_err_during_drop = 0.0;
    for (int f = 0; f < 100; ++f) {
        const auto d = step(soft_box, world, cfg);
        max_vol_err_during_drop = std::max(max_vol_err_during_drop, std::abs(d.volume_ratio - 1.0));
        for (const auto& pos : soft_box.positions) {
            min_y_seen = std::min(min_y_seen, pos.y);
        }
    }
    const auto box_final = compute_diagnostics(soft_box, world);
    std::cout << "  soft_box: vol_ratio=" << box_final.volume_ratio
              << " peak_err=" << max_vol_err_during_drop
              << " max_pen=" << box_final.max_penetration_m << "\n";
    expect(min_y_seen >= box_params.thickness_m - 1e-4 && min_y_seen < 0.05, "soft box impacted ground cleanly");
    expect(box_final.max_penetration_m <= 1e-5, "soft box zero ground penetration");
    expect(max_vol_err_during_drop < 0.03, "soft box volume conserved within 3% even at peak impact");
    expect(std::abs(box_final.volume_ratio - 1.0) < 0.01, "soft box volume recovered within 1%");

    // 2. Soft-body tetrahedral sphere (ball) drop onto ground
    ClothParams ball_params = box_params;
    ClothState soft_ball = make_soft_sphere({0.0, 0.65, 0.0}, 0.22, 1, 2, ball_params);
    double max_ball_vol_err = 0.0;
    for (int f = 0; f < 100; ++f) {
        const auto d = step(soft_ball, world, cfg);
        max_ball_vol_err = std::max(max_ball_vol_err, std::abs(d.volume_ratio - 1.0));
    }
    const auto ball_final = compute_diagnostics(soft_ball, world);
    std::cout << "  soft_ball: vol_ratio=" << ball_final.volume_ratio
              << " peak_err=" << max_ball_vol_err
              << " max_pen=" << ball_final.max_penetration_m << "\n";
    expect(ball_final.max_penetration_m <= 1e-5, "soft ball zero ground penetration");
    expect(max_ball_vol_err < 0.03, "soft ball volume conserved within 3% during impact");
    expect(std::abs(ball_final.volume_ratio - 1.0) < 0.01, "soft ball volume recovered within 1%");

    // 3. Closed surface mesh soft body without explicit user tets
    Mesh closed_cube = make_closed_box_mesh({0.0, 0.5, 0.0}, {0.15, 0.15, 0.15});
    ClothState closed_soft = make_soft_body_from_closed_mesh(closed_cube, box_params);
    const auto closed_final = simulate(closed_soft, world, cfg, 70);
    expect(closed_final.max_penetration_m <= 1e-5, "closed mesh soft body zero penetration");
    expect(std::abs(closed_final.volume_ratio - 1.0) < 0.015, "closed mesh soft body volume recovered");
}

void test_posed_rigged_garment_collision() {
    const AnimatedAsset asset = make_articulated_rig_asset();
    const Pose posed = sample_clip(asset, 0, 1.0, false);
    const Scene baked = bake_pose(asset, posed);
    const DeformationReport def_rep = deformation_report(asset, baked);
    expect(def_rep.degenerate_triangles == 0 && def_rep.max_displacement > 0.05,
           "rigged character baked cleanly into non-trivial posed mesh");

    CollisionWorld world;
    world.add_scene(baked, 0.55);
    world.add_plane(PlaneCollider{{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.6});

    // Construct a radial poncho garment around the character's neck so it drapes cleanly
    // over the shoulders, chest, and raised right arm without intersecting the head.
    ClothParams gparams;
    gparams.stretch_compliance = 1e-7;
    gparams.shear_compliance = 0.5;
    gparams.bend_compliance = 200.0;
    gparams.thickness_m = 0.010;
    gparams.enable_strain_limiting = true;
    gparams.max_edge_stretch = 1.08;
    gparams.min_edge_compress = 0.2;
    gparams.enable_edge_collision = true;
    gparams.damping = 0.04;
    gparams.weld_seams = true;

    Mesh poncho;
    poncho.name = "poncho_garment";
    const int p_rings = 7;
    const int p_secs = 24;
    const Vec3 collar_c{0.0, 1.53, 0.06};
    const double r_in = 0.21;
    const double r_out = 0.92;
    for (int r = 0; r < p_rings; ++r) {
        const double f = static_cast<double>(r) / (p_rings - 1);
        const double rad = r_in + (r_out - r_in) * f;
        const double y = collar_c.y - 0.04 * f;
        for (int s = 0; s <= p_secs; ++s) {
            const double u = static_cast<double>(s) / p_secs;
            const double th = 2.0 * std::numbers::pi * u;
            const Vec3 pos{collar_c.x + rad * std::cos(th), y, collar_c.z + rad * std::sin(th)};
            poncho.vertices.push_back({pos, {0, 1, 0}, {u, f}, std::nullopt});
        }
    }
    for (int r = 0; r < p_rings - 1; ++r) {
        for (int s = 0; s < p_secs; ++s) {
            const std::uint32_t a = static_cast<std::uint32_t>(r * (p_secs + 1) + s);
            const std::uint32_t b = a + 1;
            const std::uint32_t c = a + static_cast<std::uint32_t>(p_secs + 1);
            const std::uint32_t d = c + 1;
            poncho.indices.insert(poncho.indices.end(), {a, c, d, a, d, b});
        }
    }
    ClothState garment = make_cloth_from_mesh(poncho, gparams);
    // Pin 4 symmetric collar points on inner neck ring
    garment.pin_vertex(0);
    garment.pin_vertex(static_cast<std::size_t>(p_secs / 4));
    garment.pin_vertex(static_cast<std::size_t>(p_secs / 2));
    garment.pin_vertex(static_cast<std::size_t>((3 * p_secs) / 4));

    SolverConfig cfg;
    cfg.dt = 1.0 / 60.0;
    cfg.substeps = 8;
    cfg.constraint_iterations = 3;
    cfg.gravity = {0.0, -9.81, 0.0};

    const auto diag = simulate(garment, world, cfg, 90);
    std::cout << "  posed_garment: min_clear=" << diag.min_clearance_m
              << " max_pen=" << diag.max_penetration_m
              << " max_stretch=" << diag.max_edge_stretch
              << " v_contacts=" << diag.active_contacts
              << " e_contacts=" << diag.edge_contacts << "\n";
    expect(diag.max_penetration_m <= 1e-3, "posed-rig garment max_penetration_m bounded (< 1 mm)");
    expect(diag.min_clearance_m >= -1e-3, "posed-rig garment min_clearance_m bounded");
    expect(diag.max_edge_stretch <= gparams.max_edge_stretch + 2e-3, "posed-rig garment stretch bounded");
    expect(diag.active_contacts + diag.edge_contacts >= 6, "garment actively contacts posed character");

    // Verify asymmetry caused by posed raised right arm (-X side) vs lowered left arm (+X side):
    double right_arm_max_y = -10.0;
    double left_edge_min_y = 10.0;
    for (const Vec3& p : garment.positions) {
        if (p.x < -0.50 && p.x > -0.90 && std::abs(p.z) < 0.35) {
            right_arm_max_y = std::max(right_arm_max_y, p.y);
        }
        if (p.x > 0.50) {
            left_edge_min_y = std::min(left_edge_min_y, p.y);
        }
    }
    std::cout << "  posed_asymmetry: right_arm_max_y=" << right_arm_max_y
              << " left_edge_min_y=" << left_edge_min_y << "\n";
    expect(right_arm_max_y > 1.30 && left_edge_min_y < 1.25,
           "garment rests atop raised posed right arm while hanging lower on left side");

    // Also test TriangleMeshCollider::from_posed_asset shortcut produces identical collider & scene export works.
    CollisionWorld shortcut_world;
    shortcut_world.add_posed_asset(asset, posed, 0.55);
    const auto sc_export = export_scene_with_colliders(garment, world);
    validate_scene(sc_export);
    expect(sc_export.meshes.size() >= 2 && sc_export.materials.size() >= 3,
           "combined garment + posed character scene exported with preserved materials");

    // Test UV-seam welding garment mesh (cylindrical skirt/tunic around waist)
    Mesh tunic;
    tunic.name = "tunic_seam";
    const int segs = 16;
    const int rows = 5;
    for (int r = 0; r < rows; ++r) {
        const double y = 1.48 - 0.12 * r;
        const double rad = 0.34 + 0.03 * r;
        for (int s = 0; s <= segs; ++s) { // duplicate seam at s == segs with u == 1.0
            const double u = static_cast<double>(s) / segs;
            const double th = 2.0 * std::numbers::pi * u;
            tunic.vertices.push_back({{rad * std::cos(th), y, rad * std::sin(th)}, {0, 1, 0}, {u, static_cast<double>(r) / (rows - 1)}, std::nullopt});
        }
    }
    for (int r = 0; r < rows - 1; ++r) {
        for (int s = 0; s < segs; ++s) {
            const std::uint32_t a = static_cast<std::uint32_t>(r * (segs + 1) + s);
            const std::uint32_t b = a + 1;
            const std::uint32_t c = a + static_cast<std::uint32_t>(segs + 1);
            const std::uint32_t d = c + 1;
            tunic.indices.insert(tunic.indices.end(), {a, c, d, a, d, b});
        }
    }
    ClothParams seam_params = gparams;
    seam_params.weld_seams = true;
    ClothState tunic_state = make_cloth_from_mesh(tunic, seam_params);
    expect(tunic_state.positions.size() == static_cast<std::size_t>(rows * segs), "seam vertices welded in particle state");
    for (int s = 0; s < segs; ++s) tunic_state.pin_vertex(static_cast<std::size_t>(s));
    const auto tdiag = simulate(tunic_state, world, cfg, 30);
    expect(tdiag.max_penetration_m <= 1e-3, "welded tunic garment collision bounded");
    Mesh tunic_out = export_mesh(tunic_state);
    expect(tunic_out.vertices.size() == tunic.vertices.size(), "seam vertices & UVs preserved on export");
    expect(std::abs(tunic_out.vertices[segs].uv.x - 1.0) < 1e-12 &&
           vec_dist(tunic_out.vertices[0].position, tunic_out.vertices[segs].position) < 1e-12,
           "welded seam vertices remain stitched after simulation");
}

void test_determinism() {
    auto run_once = []() {
        ClothParams p;
        p.thickness_m = 0.006;
        p.enable_self_collision = true;
        ClothState c = make_cloth_grid(10, 10, 1.0, 1.0, {0.0, 0.9, 0.0}, p, true);
        c.pin_vertex(0);
        c.pin_vertex(10);

        CollisionWorld w;
        w.add_sphere(SphereCollider{{0.0, 0.4, 0.0}, 0.3, 0.5});
        w.add_plane(PlaneCollider{{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.5});

        SolverConfig cfg;
        cfg.dt = 1.0 / 60.0;
        cfg.substeps = 6;
        cfg.wind = {1.5, 0.0, -0.5};
        const auto d = simulate(c, w, cfg, 40);
        return std::pair{c, d};
    };

    const auto [c1, d1] = run_once();
    const auto [c2, d2] = run_once();
    expect(c1.positions.size() == c2.positions.size(), "determinism size match");
    for (std::size_t i = 0; i < c1.positions.size(); ++i) {
        expect(c1.positions[i].x == c2.positions[i].x &&
               c1.positions[i].y == c2.positions[i].y &&
               c1.positions[i].z == c2.positions[i].z,
               "determinism bit-identical positions");
        expect(c1.velocities[i].x == c2.velocities[i].x &&
               c1.velocities[i].y == c2.velocities[i].y &&
               c1.velocities[i].z == c2.velocities[i].z,
               "determinism bit-identical velocities");
    }
    expect(d1.min_clearance_m == d2.min_clearance_m &&
           d1.max_penetration_m == d2.max_penetration_m &&
           d1.max_edge_stretch == d2.max_edge_stretch &&
           d1.kinetic_energy_j == d2.kinetic_energy_j,
           "determinism bit-identical diagnostics");
}

void test_invalid_and_budget_rejections() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    ClothState valid = make_cloth_grid(4, 4, 1.0, 1.0);
    CollisionWorld empty_world;

    // Invalid dt / substeps / iterations / external fields
    expect_invalid([&] {
        SolverConfig cfg; cfg.dt = 0.0;
        (void)step(valid, empty_world, cfg);
    }, "zero dt rejected");
    expect_invalid([&] {
        SolverConfig cfg; cfg.dt = -0.01;
        (void)step(valid, empty_world, cfg);
    }, "negative dt rejected");
    expect_invalid([&] {
        SolverConfig cfg; cfg.dt = nan;
        (void)step(valid, empty_world, cfg);
    }, "NaN dt rejected");
    expect_invalid([&] {
        SolverConfig cfg; cfg.dt = kMaxDt + 1.0;
        (void)step(valid, empty_world, cfg);
    }, "oversized dt rejected");
    expect_invalid([&] {
        SolverConfig cfg; cfg.substeps = 0;
        (void)step(valid, empty_world, cfg);
    }, "zero substeps rejected");
    expect_invalid([&] {
        SolverConfig cfg; cfg.substeps = kMaxSubsteps + 1;
        (void)step(valid, empty_world, cfg);
    }, "substep budget exceeded rejected");
    expect_invalid([&] {
        SolverConfig cfg; cfg.constraint_iterations = 0;
        (void)step(valid, empty_world, cfg);
    }, "zero constraint iterations rejected");
    expect_invalid([&] {
        SolverConfig cfg; cfg.constraint_iterations = kMaxSolverIterations + 1;
        (void)step(valid, empty_world, cfg);
    }, "solver iteration budget exceeded rejected");
    expect_invalid([&] {
        SolverConfig cfg; cfg.gravity = {0, inf, 0};
        (void)step(valid, empty_world, cfg);
    }, "infinite gravity rejected");
    expect_invalid([&] {
        SolverConfig cfg; cfg.wind = {nan, 0, 0};
        (void)step(valid, empty_world, cfg);
    }, "NaN wind rejected");

    // Invalid params & budgets
    expect_invalid([&] {
        ClothParams p; p.area_density_kg_m2 = 0.0;
        (void)make_cloth_grid(2, 2, 1.0, 1.0, {0, 1, 0}, p);
    }, "zero density rejected");
    expect_invalid([&] {
        ClothParams p; p.stretch_compliance = -1e-3;
        (void)make_cloth_grid(2, 2, 1.0, 1.0, {0, 1, 0}, p);
    }, "negative compliance rejected");
    expect_invalid([&] {
        ClothParams p; p.thickness_m = -0.01;
        (void)make_cloth_grid(2, 2, 1.0, 1.0, {0, 1, 0}, p);
    }, "negative thickness rejected");
    expect_invalid([&] {
        ClothParams p; p.max_edge_stretch = 0.9;
        (void)make_cloth_grid(2, 2, 1.0, 1.0, {0, 1, 0}, p);
    }, "max_edge_stretch < 1 rejected");
    expect_invalid([&] {
        (void)make_cloth_grid(0, 4, 1.0, 1.0);
    }, "zero grid subdivisions rejected");
    expect_invalid([&] {
        (void)make_cloth_grid(1000, 1000, 1.0, 1.0);
    }, "particle/triangle grid budget exceeded rejected");
    expect_invalid([&] {
        (void)make_soft_box({1, 1, 1}, {1, 2, 2});
    }, "degenerate soft box bounds rejected");
    expect_invalid([&] {
        (void)make_soft_sphere({0, 0, 0}, -0.5);
    }, "negative soft sphere radius rejected");

    // Invalid meshes & colliders
    expect_invalid([&] {
        Mesh empty_m;
        (void)make_cloth_from_mesh(empty_m);
    }, "empty mesh rejected");
    expect_invalid([&] {
        Mesh bad_idx;
        bad_idx.vertices = {{{0,0,0},{0,1,0},{},{}}, {{1,0,0},{0,1,0},{},{}}, {{0,0,1},{0,1,0},{},{}}};
        bad_idx.indices = {0, 1, 99};
        (void)make_cloth_from_mesh(bad_idx);
    }, "out-of-range mesh index rejected");
    expect_invalid([&] {
        Mesh nan_m;
        nan_m.vertices = {{{nan,0,0},{0,1,0},{},{}}, {{1,0,0},{0,1,0},{},{}}, {{0,0,1},{0,1,0},{},{}}};
        nan_m.indices = {0, 1, 2};
        (void)make_cloth_from_mesh(nan_m);
    }, "NaN vertex position rejected");
    expect_invalid([&] {
        Mesh open_sheet;
        open_sheet.vertices = {{{0,0,0},{0,1,0},{},{}}, {{1,0,0},{0,1,0},{},{}}, {{0,0,1},{0,1,0},{},{}}};
        open_sheet.indices = {0, 1, 2};
        (void)make_soft_body_from_closed_mesh(open_sheet);
    }, "open sheet rejected for closed soft body");
    expect_invalid([&] {
        CollisionWorld w;
        w.add_plane(PlaneCollider{{0, 0, 0}, {0, 0, 0}, 0.5});
    }, "zero plane normal rejected");
    expect_invalid([&] {
        CollisionWorld w;
        w.add_sphere(SphereCollider{{0, 0, 0}, 0.0, 0.5});
    }, "zero sphere radius rejected");
    expect_invalid([&] {
        CollisionWorld w;
        w.add_box(BoxCollider{{0, 0, 0}, {0.5, -0.1, 0.5}, {0, 0, 0, 1}, 0.5});
    }, "negative box half-extent rejected");
    expect_invalid([&] {
        CollisionWorld w;
        w.add_box(BoxCollider{{0, 0, 0}, {0.5, 0.5, 0.5}, {0, 0, 0, 0}, 0.5});
    }, "zero box quaternion rejected");
    expect_invalid([&] {
        ClothState bad = valid;
        bad.pin_vertex(99999);
    }, "out-of-range pin_vertex rejected");
    expect_invalid([&] {
        ClothState bad = valid;
        bad.unpin_vertex(0, 0.0);
    }, "zero mass unpin_vertex rejected");
    expect_invalid([&] {
        ClothState bad = valid;
        bad.positions[0].y = nan;
        (void)step(bad, empty_world);
    }, "corrupted non-finite state rejected");
    expect_invalid([&] {
        AnimatedAsset bad_asset;
        Pose bad_pose;
        (void)TriangleMeshCollider::from_posed_asset(bad_asset, bad_pose);
    }, "invalid posed asset rejected as invalid_argument");
}

} // namespace

int main() {
    try {
        test_zero_gravity_rest_invariance();
        test_cloth_drape_over_sphere();
        test_wind_bending_and_analytic_colliders();
        test_soft_body_volume_recovery();
        test_posed_rigged_garment_collision();
        test_determinism();
        test_invalid_and_budget_rejections();
        std::cout << "physics_cloth PASS: " << g_checks << " checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
