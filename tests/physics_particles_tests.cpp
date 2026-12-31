#include "meshyni/physics_particles.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace meshyni;
using namespace meshyni::physics::particles;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <typename Fn>
void expect_invalid(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("expected std::invalid_argument: ") + msg);
}

bool vec_equal(Vec3 a, Vec3 b) noexcept {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

bool particle_equal(const Particle& a, const Particle& b) noexcept {
    return vec_equal(a.position, b.position) &&
           vec_equal(a.velocity, b.velocity) &&
           a.radius == b.radius &&
           a.mass == b.mass &&
           a.age == b.age &&
           a.lifetime == b.lifetime &&
           vec_equal(a.color, b.color) &&
           a.active == b.active;
}

void verify_closed_weld_oracle(const Mesh& mesh, double weld_tol = 1e-6) {
    require(!mesh.indices.empty() && mesh.indices.size() % 3 == 0, "oracle: empty/non-tri mesh");
    std::vector<Vec3> canon;
    std::vector<int> remap(mesh.vertices.size(), -1);
    const double tol2 = weld_tol * weld_tol;
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        const Vec3 p = mesh.vertices[i].position;
        int found = -1;
        for (std::size_t cid = 0; cid < canon.size(); ++cid) {
            const Vec3 d = p - canon[cid];
            if (dot(d, d) <= tol2) {
                found = static_cast<int>(cid);
                break;
            }
        }
        if (found < 0) {
            found = static_cast<int>(canon.size());
            canon.push_back(p);
        }
        remap[i] = found;
    }

    std::map<std::pair<int, int>, int> directed;
    std::map<std::pair<int, int>, int> undirected;
    double vol = 0.0;
    for (std::size_t k = 0; k < mesh.indices.size(); k += 3) {
        const int ia = remap[mesh.indices[k + 0]];
        const int ib = remap[mesh.indices[k + 1]];
        const int ic = remap[mesh.indices[k + 2]];
        require(ia != ib && ib != ic && ic != ia, "oracle: welded degenerate vertex indices");
        const Vec3 a = canon[ia];
        const Vec3 b = canon[ib];
        const Vec3 c = canon[ic];
        const Vec3 cr = cross(b - a, c - a);
        const double area = 0.5 * std::sqrt(dot(cr, cr));
        require(area > 1e-13, "oracle: degenerate triangle area");
        vol += dot(a, cross(b, c)) / 6.0;
        const std::pair<int, int> es[3]{{ia, ib}, {ib, ic}, {ic, ia}};
        for (const auto& e : es) {
            ++directed[e];
            ++undirected[{std::min(e.first, e.second), std::max(e.first, e.second)}];
        }
    }
    require(vol > 0.0 && !undirected.empty(), "oracle: non-positive volume");
    for (const auto& [ek, count] : undirected) {
        (void)ek;
        require(count == 2, "oracle: nonmanifold or boundary undirected edge");
    }
    for (const auto& [ek, count] : directed) {
        require(count == 1 && directed[{ek.second, ek.first}] == 1,
                "oracle: winding conflict or duplicate directed edge");
    }
}

void test_emitter_determinism_and_types() {
    Emitter point_em{};
    point_em.type = EmitterType::Point;
    point_em.seed = 42;
    point_em.position = {1.0, 2.0, -0.5};
    point_em.normal = {0.0, 1.0, 0.0};
    point_em.rate = 120.0;
    point_em.normal_speed_min = 2.0;
    point_em.normal_speed_max = 4.0;
    point_em.cone_angle_rad = 0.35;
    point_em.velocity_jitter = 0.25;
    point_em.radius_min = 0.01;
    point_em.radius_max = 0.03;
    point_em.mass_min = 0.5;
    point_em.mass_max = 1.5;
    point_em.lifetime_min = 1.0;
    point_em.lifetime_max = 3.0;
    point_em.color_min = {0.2, 0.3, 0.4};
    point_em.color_max = {0.8, 0.9, 1.0};

    Emitter disk_em = point_em;
    disk_em.type = EmitterType::Disk;
    disk_em.seed = 101;
    disk_em.position = {0.0, 3.0, 0.0};
    disk_em.normal = {0.0, -1.0, 0.0};
    disk_em.disk_radius = 0.75;
    disk_em.rate = 0.0;

    Emitter mesh_em = point_em;
    mesh_em.type = EmitterType::MeshSurface;
    mesh_em.seed = 777;
    mesh_em.position = {0.0, 0.0, 0.0};
    mesh_em.surface_mesh = make_box_mesh({-0.5, 0.0, -0.5}, {0.5, 1.0, 0.5});
    mesh_em.rate = 0.0;

    ParticleSystemConfig cfg{};
    cfg.max_particles = 1024;
    cfg.emitters = {point_em, disk_em, mesh_em};

    ParticleSystem sys_a(cfg);
    ParticleSystem sys_b(cfg);
    sys_a.emit_burst(1, 64);
    sys_b.emit_burst(1, 64);
    sys_a.emit_burst(2, 64);
    sys_b.emit_burst(2, 64);

    for (int i = 0; i < 30; ++i) {
        sys_a.step(1.0 / 60.0, 2);
        sys_b.step(1.0 / 60.0, 2);
    }

    const auto act_a = sys_a.active_particles();
    const auto act_b = sys_b.active_particles();
    require(act_a.size() == act_b.size() && !act_a.empty(), "determinism active count mismatch");
    for (std::size_t i = 0; i < act_a.size(); ++i) {
        require(particle_equal(act_a[i], act_b[i]), "seeded emitter determinism failed");
    }

    // Changing seed must alter spawned attributes.
    cfg.emitters[0].seed = 9999;
    ParticleSystem sys_c(cfg);
    sys_c.emit_burst(1, 64);
    sys_c.emit_burst(2, 64);
    for (int i = 0; i < 30; ++i) {
        sys_c.step(1.0 / 60.0, 2);
    }
    bool any_diff = false;
    const auto act_c = sys_c.active_particles();
    for (std::size_t i = 0; i < std::min(act_a.size(), act_c.size()); ++i) {
        if (!vec_equal(act_a[i].velocity, act_c[i].velocity)) {
            any_diff = true;
            break;
        }
    }
    require(any_diff, "different seed should produce different velocities");

    // Verify Disk emitter positions lie strictly on disk plane within disk_radius.
    ParticleSystemConfig disk_cfg{};
    disk_cfg.max_particles = 256;
    disk_em.normal_speed_min = 0.0;
    disk_em.normal_speed_max = 0.0;
    disk_em.velocity_jitter = 0.0;
    disk_cfg.emitters = {disk_em};
    ParticleSystem disk_sys(disk_cfg);
    disk_sys.emit_burst(0, 200);
    double r_sum = 0.0;
    for (const auto& p : disk_sys.active_particles()) {
        require(std::abs(p.position.y - 3.0) < 1e-12, "disk particle off disk plane");
        const double r = std::hypot(p.position.x, p.position.z);
        require(r <= disk_em.disk_radius + 1e-12, "disk particle outside disk_radius");
        r_sum += r;
    }
    const double mean_r = r_sum / 200.0;
    require(mean_r > 0.35 && mean_r < 0.65, "disk uniform radial sampling skewed");

    // Verify MeshSurface emitter positions lie on box surface.
    ParticleSystemConfig mesh_cfg{};
    mesh_cfg.max_particles = 256;
    mesh_cfg.emitters = {mesh_em};
    ParticleSystem mesh_sys(mesh_cfg);
    mesh_sys.emit_burst(0, 150);
    for (const auto& p : mesh_sys.active_particles()) {
        const double dx = std::min(std::abs(p.position.x - (-0.5)), std::abs(p.position.x - 0.5));
        const double dy = std::min(std::abs(p.position.y - 0.0), std::abs(p.position.y - 1.0));
        const double dz = std::min(std::abs(p.position.z - (-0.5)), std::abs(p.position.z - 0.5));
        require(std::min({dx, dy, dz}) < 1e-11, "mesh surface particle not on surface");
    }
}

void test_aging_culling_fields_and_colliders() {
    // Aging, culling, and capacity cap.
    Emitter em{};
    em.type = EmitterType::Point;
    em.seed = 7;
    em.position = {0.0, 2.0, 0.0};
    em.rate = 200.0;
    em.lifetime_min = 0.25;
    em.lifetime_max = 0.25;

    ParticleSystemConfig cap_cfg{};
    cap_cfg.max_particles = 30;
    cap_cfg.emitters = {em};
    ParticleSystem sys(cap_cfg);
    for (int i = 0; i < 40; ++i) {
        sys.step(0.025, 1); // 1.0s total -> 200 particles requested, 0.25s lifetime
    }
    const auto st = sys.stats();
    require(st.active_count <= 30, "bounded capacity violated");
    require(st.total_culled > 0, "attribute aging/culling did not trigger");
    require(st.dropped_on_capacity > 0, "capacity drop counter should increment");
    for (const auto& p : sys.active_particles()) {
        require(p.age < p.lifetime, "expired particle still active");
    }

    // Plane bounce restitution + vortex + turbulence + box/sphere/mesh colliders.
    ParticleSystemConfig bounce_cfg{};
    bounce_cfg.max_particles = 16;
    bounce_cfg.gravity = {0.0, -10.0, 0.0};
    PlaneCollider floor{};
    floor.point = {0.0, 0.0, 0.0};
    floor.normal = {0.0, 1.0, 0.0};
    floor.restitution = 0.8;
    floor.friction = 0.0;
    bounce_cfg.planes = {floor};

    ParticleSystem bounce_sys(bounce_cfg);
    Particle drop{};
    drop.position = {0.0, 2.0, 0.0};
    drop.velocity = {0.0, 0.0, 0.0};
    drop.radius = 0.05;
    drop.mass = 1.0;
    drop.lifetime = 10.0;
    bounce_sys.add_particle(drop);

    double max_y_after_bounce = 0.0;
    bool hit_floor = false;
    for (int i = 0; i < 160; ++i) {
        bounce_sys.step(0.01, 2);
        const Particle cur = bounce_sys.active_particles()[0];
        require(cur.position.y >= drop.radius - 1e-12, "plane collider penetration");
        if (cur.velocity.y > 0.5) hit_floor = true;
        if (hit_floor) {
            max_y_after_bounce = std::max(max_y_after_bounce, cur.position.y);
        }
    }
    // Expected peak ~ 0.05 + 0.8^2 * (2.0 - 0.05) = 1.298 m.
    require(hit_floor && max_y_after_bounce > 1.15 && max_y_after_bounce < 1.42,
            "plane restitution bounce height out of expected physical range");

    // Vortex + turbulence + linear drag + sphere + mesh + box obstacle colliders.
    ParticleSystemConfig field_cfg{};
    field_cfg.max_particles = 64;
    field_cfg.gravity = {0.0, 0.0, 0.0};
    field_cfg.linear_drag = 0.1;
    field_cfg.vortices.push_back({{0, 0, 0}, {0, 1, 0}, 8.0, 1.0, 0.25, 2.0});
    field_cfg.turbulence.push_back({123, 2.5, 1.5, 0.5, 2});
    field_cfg.boxes.push_back({{-2, -2, -2}, {2, 2, 2}, true, 0.5, 0.1});
    field_cfg.boxes.push_back({{0.5, -0.2, -0.2}, {0.9, 0.2, 0.2}, false, 0.6, 0.1});
    field_cfg.spheres.push_back({{-0.6, 0.0, 0.0}, 0.25, false, 0.6, 0.1});
    field_cfg.meshes.push_back({make_box_mesh({-0.2, -0.8, -0.2}, {0.2, -0.4, 0.2}), 0.5, 0.1, false});

    ParticleSystem field_sys(field_cfg);
    for (int i = 0; i < 16; ++i) {
        Particle p{};
        p.position = {0.35 * std::cos(i * 0.4), 0.1, 0.35 * std::sin(i * 0.4)};
        p.radius = 0.03;
        p.mass = 1.0;
        p.lifetime = 5.0;
        field_sys.add_particle(p);
    }
    for (int s = 0; s < 60; ++s) {
        field_sys.step(1.0 / 60.0, 2);
    }
    bool swirled = false;
    for (const auto& p : field_sys.active_particles()) {
        require(p.position.x >= -2.0 + p.radius - 1e-12 && p.position.x <= 2.0 - p.radius + 1e-12 &&
                p.position.y >= -2.0 + p.radius - 1e-12 && p.position.y <= 2.0 - p.radius + 1e-12 &&
                p.position.z >= -2.0 + p.radius - 1e-12 && p.position.z <= 2.0 - p.radius + 1e-12,
                "box container bounds violated");
        const double ds = std::sqrt(dot(p.position - Vec3{-0.6, 0.0, 0.0}, p.position - Vec3{-0.6, 0.0, 0.0}));
        require(ds >= 0.25 + p.radius - 1e-9, "sphere obstacle penetration");
        if (std::hypot(p.velocity.x, p.velocity.z) > 0.2) swirled = true;
    }
    require(swirled, "vortex/turbulence did not accelerate particles");

    // Direct MeshCollider bounce & anti-tunneling check.
    ParticleSystemConfig mesh_col_cfg{};
    mesh_col_cfg.max_particles = 8;
    mesh_col_cfg.gravity = {0.0, -9.81, 0.0};
    mesh_col_cfg.meshes.push_back({make_box_mesh({-1.0, -0.5, -1.0}, {1.0, 0.0, 1.0}), 0.75, 0.05, true});
    ParticleSystem mcol_sys(mesh_col_cfg);
    Particle mp{};
    mp.position = {0.0, 0.4, 0.0};
    mp.velocity = {0.0, -3.0, 0.0};
    mp.radius = 0.04;
    mp.lifetime = 5.0;
    mcol_sys.add_particle(mp);
    bool bounced_mesh = false;
    for (int s = 0; s < 40; ++s) {
        mcol_sys.step(0.01, 2);
        const Particle cur = mcol_sys.active_particles()[0];
        require(cur.position.y >= mp.radius - 1e-9, "particle tunneled into MeshCollider");
        if (cur.velocity.y > 0.5) bounced_mesh = true;
    }
    require(bounced_mesh && mcol_sys.stats().collisions > 0, "MeshCollider bounce failed");
}

void test_pbf_fluid_dambreak_and_kernels() {
    // Verify Poly6 normalization roughly 1 over 3D sphere using Riemann sum.
    const double h = 0.1;
    const int N = 20;
    const double dx = (2.0 * h) / N;
    const double dV = dx * dx * dx;
    double integral = 0.0;
    for (int ix = 0; ix < N; ++ix) {
        const double x = -h + (ix + 0.5) * dx;
        for (int iy = 0; iy < N; ++iy) {
            const double y = -h + (iy + 0.5) * dx;
            for (int iz = 0; iz < N; ++iz) {
                const double z = -h + (iz + 0.5) * dx;
                integral += poly6_kernel(std::sqrt(x * x + y * y + z * z), h) * dV;
            }
        }
    }
    require(std::abs(integral - 1.0) < 0.02, "poly6 3D integral should equal ~1");
    require(poly6_kernel(h, h) == 0.0 && poly6_kernel(h * 1.5, h) == 0.0, "poly6 outside h");
    const Vec3 sg = spiky_kernel_gradient({0.05, 0.0, 0.0}, h);
    require(sg.x < 0.0 && sg.y == 0.0 && sg.z == 0.0, "spiky gradient sign error");

    // Dam-break PBF container test.
    FluidConfig cfg{};
    cfg.max_particles = 2000;
    cfg.rest_density = 1000.0;
    const double spacing = 0.05;
    cfg.smoothing_radius = 2.1 * spacing; // 0.105 m
    cfg.particle_radius = 0.45 * spacing; // 0.0225 m
    cfg.solver_iterations = 6;
    cfg.xsph_viscosity = 0.05;
    cfg.tensile_k = 0.0004;
    cfg.gravity = {0.0, -9.81, 0.0};
    cfg.boxes.push_back({{0.0, 0.0, 0.0}, {0.9, 1.0, 0.4}, true, 0.1, 0.05});

    auto dam_particles = make_fluid_block(
        {0.025, 0.025, 0.025}, {0.425, 0.425, 0.375}, spacing, cfg.rest_density);
    const std::size_t expected_count = dam_particles.size();
    require(expected_count >= 250, "dam block too small");

    FluidSolver solver_a(cfg);
    FluidSolver solver_b(cfg);
    solver_a.set_particles(dam_particles);
    solver_b.set_particles(dam_particles);

    FluidMetrics last_m{};
    for (int step = 0; step < 75; ++step) {
        last_m = solver_a.step(1.0 / 60.0, 2);
        (void)solver_b.step(1.0 / 60.0, 2);
    }

    require(last_m.count_conserved && last_m.particle_count == expected_count,
            "PBF particle count not conserved");
    require(last_m.max_boundary_penetration <= 1e-6,
            "PBF container boundary penetration exceeded tolerance");
    require(last_m.avg_density_error < 0.025,
            "PBF avg compression density error too high");
    require(last_m.max_density_error < 0.10,
            "PBF max compression density error too high");

    double max_x = 0.0;
    for (std::size_t i = 0; i < expected_count; ++i) {
        require(particle_equal(solver_a.particles()[i], solver_b.particles()[i]),
                "PBF solver determinism check failed");
        max_x = std::max(max_x, solver_a.particles()[i].position.x);
    }
    require(max_x > 0.65, "dam-break fluid failed to spread across container floor");

    std::cout << "  PBF dam-break (" << expected_count << " particles, 75 steps): "
              << "avg_err=" << last_m.avg_density_error
              << " max_err=" << last_m.max_density_error
              << " max_pen=" << last_m.max_boundary_penetration
              << " max_x=" << max_x << '\n';

    // Spherical container PBF check.
    FluidConfig sp_cfg{};
    sp_cfg.max_particles = 512;
    sp_cfg.smoothing_radius = 0.12;
    sp_cfg.particle_radius = 0.02;
    sp_cfg.solver_iterations = 5;
    sp_cfg.spheres.push_back({{0.0, 0.0, 0.0}, 0.45, true, 0.1, 0.05});
    auto sp_pts = make_fluid_block({-0.15, -0.1, -0.15}, {0.15, 0.2, 0.15}, 0.05, 1000.0);
    FluidSolver sp_solver(sp_cfg);
    sp_solver.set_particles(sp_pts);
    FluidMetrics sp_m{};
    for (int s = 0; s < 30; ++s) {
        sp_m = sp_solver.step(1.0 / 60.0, 2);
    }
    require(sp_m.count_conserved && sp_m.max_boundary_penetration <= 1e-6,
            "spherical fluid containment violated");
}

void test_cloth_fluid_coupling() {
    // Flat square cloth at y = 0, x in [-0.5, 0.5], z in [-0.5, 0.5].
    const std::vector<Vec3> cloth_pos{
        {-0.5, 0.0, -0.5}, {0.5, 0.0, -0.5}, {0.5, 0.0, 0.5}, {-0.5, 0.0, 0.5}
    };
    const std::vector<Vec3> cloth_vel(4, {0.0, 0.0, 0.0});
    const std::vector<double> cloth_inv_m(4, 0.2); // dynamic mass 5 kg/vertex
    const std::vector<std::uint32_t> cloth_idx{0, 1, 2, 0, 2, 3};

    ClothMeshView cloth{};
    cloth.positions = cloth_pos;
    cloth.velocities = cloth_vel;
    cloth.inv_masses = cloth_inv_m;
    cloth.indices = cloth_idx;
    cloth.thickness = 0.01;

    // 1) Falling particles colliding with cloth -> reflection + downward reaction + momentum conservation.
    require(is_mesh_watertight(make_proxy_mesh(ProxyShape::Octahedron)), "octahedron proxy not watertight");
    require(is_mesh_watertight(make_proxy_mesh(ProxyShape::Icosahedron)), "icosahedron proxy not watertight");

    std::vector<Particle> pts;
    for (int ix = -1; ix <= 1; ++ix) {
        for (int iz = -1; iz <= 1; ++iz) {
            Particle p{};
            p.position = {ix * 0.15, 0.015, iz * 0.15}; // penetrates radius 0.03 + thickness 0.01 = 0.04
            p.velocity = {0.5, -2.5, 0.0};
            p.radius = 0.03;
            p.mass = 0.25;
            p.active = true;
            pts.push_back(p);
        }
    }

    ClothFluidConfig cf_cfg{};
    cf_cfg.fluid_density = 1000.0;
    cf_cfg.drag_coefficient = 1.2;
    cf_cfg.buoyancy_scale = 1.0;
    cf_cfg.coupling_radius = 0.12;
    cf_cfg.restitution = 0.6;
    cf_cfg.friction = 0.1;
    cf_cfg.apply_two_way_drag_reaction = true;

    const double dt = 0.01;
    const auto res = couple_cloth_fluid(pts, cloth, cf_cfg, dt);
    require(res.reflected_particles == pts.size(), "all colliding particles should reflect off cloth");
    require(res.wetted_triangles == 2, "both cloth triangles should be wetted");

    Vec3 sum_drag{}, sum_buoy{}, sum_contact{};
    for (std::size_t i = 0; i < 4; ++i) {
        sum_drag = sum_drag + res.vertex_drag_forces[i];
        sum_buoy = sum_buoy + res.vertex_buoyancy_forces[i];
        sum_contact = sum_contact + res.vertex_contact_forces[i];
    }
    require(sum_buoy.y > 0.0, "buoyancy force must point upward (+Y)");
    require(sum_contact.y < 0.0, "impact reaction force on cloth must point downward (-Y)");
    require(sum_drag.x > 0.0, "fluid +X velocity must exert +X hydrodynamic drag on cloth");

    for (const auto& p : pts) {
        require(p.position.y >= cloth.thickness + p.radius - 1e-12,
                "particle not pushed out of cloth thickness");
        require(p.velocity.y > 0.0, "particle did not reflect upward off cloth");
    }

    // Two-way momentum conservation: delta_P_particles + (drag_impulse + contact_impulse) == 0.
    const Vec3 momentum_sum = res.net_particle_impulse + res.net_cloth_drag_impulse + res.net_cloth_contact_impulse;
    const double mom_err = std::sqrt(dot(momentum_sum, momentum_sum));
    require(mom_err < 1e-11, "cloth-fluid two-way momentum conservation violated");
}

void test_fracture_and_dust() {
    const Mesh box = make_box_mesh({-0.5, 0.0, -0.5}, {0.5, 1.0, 0.5});
    require(is_mesh_watertight(box), "make_box_mesh must be watertight");
    require(std::abs(mesh_signed_volume(box) - 1.0) < 1e-12, "unit box volume");

    // 1) Oblique single plane split & exact diagonal vertex-grazing split.
    const auto [neg_half, pos_half] = split_mesh_by_plane(box, {0.0, 0.5, 0.0}, {1.0, 1.0, 0.3});
    require(is_mesh_watertight(neg_half) && is_mesh_watertight(pos_half),
            "plane-split halves must be watertight");
    const double split_vol = mesh_signed_volume(neg_half) + mesh_signed_volume(pos_half);
    require(std::abs(split_vol - 1.0) < 1e-9, "plane split must conserve volume");

    const auto [diag_a, diag_b] = split_mesh_by_plane(box, {0.0, 0.5, 0.0}, {1.0, 0.0, 1.0});
    require(is_mesh_watertight(diag_a) && is_mesh_watertight(diag_b),
            "diagonal vertex-aligned split halves must be watertight");
    require(std::abs(mesh_signed_volume(diag_a) - 0.5) < 1e-9 &&
            std::abs(mesh_signed_volume(diag_b) - 0.5) < 1e-9,
            "diagonal cube split volumes must each equal 0.5");

    // 2) Non-convex L-shaped closed prism fracture & multi-component cut check.
    // L polygon in XY extruded along Z in [0, 1]:
    // (0,0)->(2,0)->(2,1)->(1,1)->(1,2)->(0,2), area = 3.0, volume = 3.0.
    Mesh l_mesh;
    l_mesh.name = "l_prism";
    const std::vector<std::array<double, 2>> poly2{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};
    for (double z : {0.0, 1.0}) {
        for (const auto& p : poly2) {
            Vertex v{};
            v.position = {p[0], p[1], z};
            l_mesh.vertices.push_back(v);
        }
    }
    // Front (+Z, idx 6..11), Back (-Z, idx 0..5), and 6 side quads.
    l_mesh.indices = {
        // Back (-Z): CW when viewed from +Z -> (0,3,2), (0,2,1), (0,5,4), (0,4,3)
        0, 3, 2,  0, 2, 1,  0, 5, 4,  0, 4, 3,
        // Front (+Z): CCW when viewed from +Z
        6, 7, 8,  6, 8, 9,  6, 9, 10,  6, 10, 11
    };
    for (std::uint32_t i = 0; i < 6; ++i) {
        const std::uint32_t j = (i + 1) % 6;
        l_mesh.indices.insert(l_mesh.indices.end(), {i, j, j + 6, i, j + 6, i + 6});
    }
    require(is_mesh_watertight(l_mesh), "L-prism test fixture must be watertight");
    require(std::abs(mesh_signed_volume(l_mesh) - 3.0) < 1e-12, "L-prism volume must equal 3.0");

    // Cut across diagonal (x + y = 2.2) splitting the concave L-shape cleanly.
    const auto [l_neg, l_pos] = split_mesh_by_plane(l_mesh, {1.1, 1.1, 0.5}, {1.0, 1.0, 0.0});
    require(is_mesh_watertight(l_neg) && is_mesh_watertight(l_pos),
            "concave L-prism split halves must be watertight");
    require(std::abs(mesh_signed_volume(l_neg) + mesh_signed_volume(l_pos) - 3.0) < 1e-8,
            "concave L-prism split must conserve volume");

    FractureConfig l_cfg{};
    l_cfg.seed = 314;
    l_cfg.num_fragments = 6;
    l_cfg.max_fragments = 16;
    l_cfg.impulse_threshold = 2.0;
    l_cfg.impact_impulse = 10.0;
    l_cfg.total_mass = 9.0;
    l_cfg.impact_point = {0.5, 0.5, 0.5};
    l_cfg.dust_count = 32;
    const auto l_frac = fracture_voronoi(l_mesh, l_cfg);
    require(l_frac.fractured && l_frac.shards.size() >= 6, "L-prism Voronoi fracture failed");
    require(l_frac.volume_error_rel < 1e-6 && l_frac.mass_error_rel < 1e-6,
            "L-prism Voronoi fracture conservation error");
    for (const auto& sh : l_frac.shards) {
        require(sh.watertight, "L-prism fracture shard not watertight");
    }

    // Also verify non-shared 24-vertex box input works via internal position welding.
    Mesh split_vert_box;
    for (std::size_t h = 0; h < box.indices.size(); ++h) {
        split_vert_box.vertices.push_back(box.vertices[box.indices[h]]);
        split_vert_box.indices.push_back(static_cast<std::uint32_t>(h));
    }
    FractureConfig sv_cfg = l_cfg;
    sv_cfg.num_fragments = 4;
    sv_cfg.total_mass = 2.0;
    const auto sv_res = fracture_voronoi(split_vert_box, sv_cfg);
    require(sv_res.fractured && sv_res.shards.size() == 4 && sv_res.volume_error_rel < 1e-7,
            "24-vertex split-normal box fracture failed");

    // 3) Below threshold: no fracture, 0 dust.
    FractureConfig fcfg{};
    fcfg.seed = 2026;
    fcfg.num_fragments = 10;
    fcfg.max_fragments = 32;
    fcfg.impulse_threshold = 15.0;
    fcfg.total_mass = 24.0;
    fcfg.impact_point = {0.1, 0.9, 0.0};
    fcfg.impact_normal = {0.0, -1.0, 0.0};
    fcfg.impact_impulse = 10.0; // <= threshold
    fcfg.dust_count = 80;

    const auto below = fracture_voronoi(box, fcfg);
    require(!below.fractured && below.shards.size() == 1 && below.dust_particles.empty(),
            "below threshold must not fracture or emit dust");
    require(std::abs(below.total_shard_mass - 24.0) < 1e-9, "intact mass conserved");

    // 4) Above threshold: Voronoi fracture + watertight shards + mass/volume conservation + dust burst.
    fcfg.impact_impulse = 40.0; // > threshold
    const auto res_a = fracture_voronoi(box, fcfg);
    const auto res_b = fracture_voronoi(box, fcfg);
    require(res_a.fractured && res_a.shards.size() == 10, "expected 10 Voronoi shards");
    require(res_a.dust_particles.size() == 80, "expected 80 secondary dust particles");
    require(res_a.volume_error_rel < 1e-7, "Voronoi fracture volume conservation error");
    require(res_a.mass_error_rel < 1e-7, "Voronoi fracture mass conservation error");

    for (std::size_t i = 0; i < res_a.shards.size(); ++i) {
        const auto& sa = res_a.shards[i];
        const auto& sb = res_b.shards[i];
        require(sa.watertight && sa.boundary_edges == 0 && sa.nonmanifold_edges == 0,
                "fracture shard not watertight");
        require(sa.volume > 0.0 && sa.mass > 0.0, "fracture shard must have positive volume and mass");
        require(sa.mesh.indices == sb.mesh.indices, "fracture not deterministic");
    }
    for (std::size_t i = 0; i < res_a.dust_particles.size(); ++i) {
        require(particle_equal(res_a.dust_particles[i], res_b.dust_particles[i]),
                "dust burst not deterministic");
        require(res_a.dust_particles[i].active, "dust particle should be active");
    }

    // 5) Cutting-plane fracture test.
    const std::vector<CuttingPlane> cuts{
        {{0.0, 0.5, 0.0}, {0.0, 1.0, 0.0}},
        {{0.1, 0.5, 0.0}, {1.0, 0.2, 0.0}}
    };
    const auto plane_frac = fracture_by_planes(box, cuts, fcfg);
    require(plane_frac.fractured && plane_frac.shards.size() == 4, "2 orthogonal planes -> 4 shards");
    require(plane_frac.volume_error_rel < 1e-7 && plane_frac.mass_error_rel < 1e-7,
            "cutting-plane fracture volume/mass conservation failed");
    for (const auto& sh : plane_frac.shards) {
        require(sh.watertight, "cutting-plane shard not watertight");
    }

    // 6) Incremental multi-hit FractureBody + ParticleSystem dust sink + fragment cap.
    ParticleSystemConfig dust_cfg{};
    dust_cfg.max_particles = 512;
    ParticleSystem dust_sys(dust_cfg);

    FractureBody body(box, 12.0, 5.0, 8, 99);
    const auto hit1 = body.apply_impact(0, {0, 0.5, 0}, {0, -1, 0}, 3.0, 4, 20, &dust_sys);
    require(!hit1.fractured && body.shards().size() == 1 && dust_sys.stats().active_count == 0,
            "incremental hit below threshold must not split");

    const auto hit2 = body.apply_impact(0, {0, 0.8, 0}, {0, -1, 0}, 12.0, 4, 30, &dust_sys);
    require(hit2.fractured && body.shards().size() == 4 && dust_sys.stats().active_count == 30,
            "first incremental fracture failed");
    require(hit2.volume_error_rel < 1e-6 && hit2.mass_error_rel < 1e-6,
            "incremental hit2 conservation error");

    const auto hit3 = body.apply_impact(0, body.shards()[0].centroid, {1, 0, 0}, 15.0, 4, 25, &dust_sys);
    require(hit3.fractured && body.shards().size() <= 8 && body.shards().size() >= 5,
            "second incremental fracture failed or violated fragment cap");
    require(dust_sys.stats().active_count == 55, "secondary dust accumulation mismatch");
    require(hit3.volume_error_rel < 1e-6 && hit3.mass_error_rel < 1e-6,
            "incremental hit3 conservation error");
    for (const auto& sh : body.shards()) {
        require(sh.watertight, "incremental shard not watertight");
        verify_closed_weld_oracle(sh.mesh, 1e-6);
    }

    // 7) Regression check for sliver/micro-edge cleanup (seeds 42, 101, and sweep) on unit box [-0.5,0.5,-0.5]..[0.5,1.5,0.5].
    const Mesh unit_box = make_box_mesh({-0.5, 0.5, -0.5}, {0.5, 1.5, 0.5});
    const std::vector<std::uint64_t> regression_seeds{
        42ULL, 101ULL, 2ULL, 8ULL, 11ULL, 18ULL, 35ULL, 47ULL, 66ULL, 77ULL, 160ULL, 182ULL,
        1ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 9ULL, 10ULL
    };
    for (const std::uint64_t s : regression_seeds) {
        FractureConfig rcfg{};
        rcfg.seed = s;
        rcfg.num_fragments = 8;
        rcfg.max_fragments = 8;
        rcfg.impulse_threshold = 10.0;
        rcfg.total_mass = 1.0;
        rcfg.impact_point = {0.0, 1.0, 0.5};
        rcfg.impact_normal = {0.0, 0.0, -1.0};
        rcfg.impact_impulse = 25.0;
        rcfg.dust_count = 16;
        const auto rres = fracture_voronoi(unit_box, rcfg);
        require(rres.fractured && rres.shards.size() >= 2 && rres.shards.size() <= 8,
                "regression seed shard count out of range");
        require(rres.volume_error_rel < 1e-7 && rres.mass_error_rel < 1e-7,
                "regression seed volume/mass conservation failed");
        for (const auto& sh : rres.shards) {
            require(sh.watertight && is_mesh_watertight(sh.mesh, 1e-7),
                    "regression shard failed watertightness");
            verify_closed_weld_oracle(sh.mesh, 1e-6);
        }
    }

    std::cout << "  Fracture: " << res_a.shards.size() << " Voronoi shards, vol_err="
              << res_a.volume_error_rel << ", mass_err=" << res_a.mass_error_rel
              << ", incremental shards=" << body.shards().size()
              << ", dust=" << dust_sys.stats().active_count << '\n';
}

void test_scene_export() {
    require(is_mesh_watertight(make_proxy_mesh(ProxyShape::Octahedron)), "octahedron proxy not watertight");
    require(is_mesh_watertight(make_proxy_mesh(ProxyShape::Icosahedron)), "icosahedron proxy not watertight");

    std::vector<Particle> pts;
    for (int i = 0; i < 10; ++i) {
        Particle p{};
        p.position = {i * 0.2, 0.5, 0.0};
        p.radius = 0.05;
        p.color = (i % 2 == 0) ? Vec3{0.2, 0.6, 0.9} : Vec3{0.9, 0.4, 0.2};
        p.active = true;
        pts.push_back(p);
    }
    Particle inactive{};
    inactive.position = {99.0, 99.0, 99.0};
    inactive.active = false;
    pts.push_back(inactive);

    SceneExportOptions oct_opts{};
    oct_opts.proxy_shape = ProxyShape::Octahedron;
    oct_opts.include_ground_plane = true;
    const Scene oct_scene = build_particle_scene(pts, oct_opts);
    validate_scene(oct_scene);
    const Bounds b = scene_bounds(oct_scene);
    require(b.max.x < 10.0, "inactive particle leaked into exported scene");
    require(oct_scene.nodes.size() == 11, "expected 10 particle nodes + 1 ground node");

    const Mesh box = make_box_mesh({-0.5, 0.0, -0.5}, {0.5, 1.0, 0.5});
    FractureConfig fcfg{};
    fcfg.num_fragments = 6;
    fcfg.impact_impulse = 30.0;
    fcfg.impulse_threshold = 5.0;
    fcfg.dust_count = 20;
    const FractureResult frac = fracture_voronoi(box, fcfg);

    SceneExportOptions ico_opts{};
    ico_opts.proxy_shape = ProxyShape::Icosahedron;
    ico_opts.shard_explode_offset = 0.05;
    ico_opts.include_ground_plane = true;
    const Scene frac_scene = build_fracture_scene(frac, ico_opts);
    validate_scene(frac_scene);
    require(frac_scene.nodes.size() == frac.shards.size() + frac.dust_particles.size() + 1,
            "fracture scene node count mismatch");

    // Empty scene export must also pass validate_scene.
    const Scene empty_scene = build_simulation_scene({}, {}, {});
    validate_scene(empty_scene);
    require(empty_scene.nodes.empty(), "empty simulation scene should have 0 nodes");
}

void test_invalid_and_budget_rejections() {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // ParticleSystem rejections.
    expect_invalid([] { ParticleSystemConfig c; c.max_particles = 0; ParticleSystem s(c); }, "zero capacity");
    expect_invalid([] { ParticleSystemConfig c; c.max_particles = kMaxParticles + 1; ParticleSystem s(c); }, "oversized capacity");
    expect_invalid([&] { ParticleSystemConfig c; c.gravity.y = nan; ParticleSystem s(c); }, "nan gravity");
    expect_invalid([] { ParticleSystemConfig c; c.linear_drag = -0.1; ParticleSystem s(c); }, "negative drag");
    expect_invalid([] {
        ParticleSystemConfig c;
        Emitter e; e.normal = {0, 0, 0};
        c.emitters = {e};
        ParticleSystem s(c);
    }, "zero emitter normal");
    expect_invalid([] {
        ParticleSystemConfig c;
        Emitter e; e.type = EmitterType::Disk; e.disk_radius = 0.0;
        c.emitters = {e};
        ParticleSystem s(c);
    }, "zero disk radius");
    expect_invalid([] {
        ParticleSystemConfig c;
        Emitter e; e.type = EmitterType::MeshSurface;
        c.emitters = {e};
        ParticleSystem s(c);
    }, "empty mesh emitter");
    expect_invalid([] { ParticleSystem s; s.step(0.0); }, "zero dt");
    expect_invalid([] { ParticleSystem s; s.step(0.01, 0); }, "zero substeps");
    expect_invalid([] { ParticleSystem s; s.step(0.01, kMaxSubsteps + 1); }, "excess substeps");
    expect_invalid([] {
        ParticleSystemConfig c; c.max_particles = 10; c.emitters.push_back(Emitter{});
        ParticleSystem s(c);
        s.emit_burst(0, 11);
    }, "emit_burst over capacity");

    // FluidSolver rejections.
    expect_invalid([] { FluidConfig c; c.max_particles = 0; FluidSolver f(c); }, "fluid zero cap");
    expect_invalid([] { FluidConfig c; c.max_particles = kMaxFluidParticles + 1; FluidSolver f(c); }, "fluid over cap");
    expect_invalid([] { FluidConfig c; c.rest_density = 0.0; FluidSolver f(c); }, "zero rest density");
    expect_invalid([] { FluidConfig c; c.particle_radius = 0.2; c.smoothing_radius = 0.1; FluidSolver f(c); }, "radius > h");
    expect_invalid([] { FluidConfig c; c.solver_iterations = 0; FluidSolver f(c); }, "zero solver iters");
    expect_invalid([] {
        FluidConfig c; c.max_particles = 4; FluidSolver f(c);
        std::vector<Particle> p(5);
        for (auto& pt : p) pt.active = true;
        f.set_particles(p);
    }, "fluid set_particles over capacity");
    expect_invalid([] { FluidSolver f; f.step(-0.01); }, "fluid negative dt");

    // Cloth-fluid coupling rejections.
    expect_invalid([] {
        std::vector<Particle> pts(1);
        pts[0].active = true;
        std::vector<Vec3> pos{{0,0,0}, {1,0,0}, {0,0,1}};
        std::vector<Vec3> vel{{0,0,0}}; // mismatched
        std::vector<double> inv_m{1,1,1};
        std::vector<std::uint32_t> idx{0,1,2};
        ClothMeshView cv{pos, vel, inv_m, idx, 0.01};
        couple_cloth_fluid(pts, cv, ClothFluidConfig{}, 0.01);
    }, "mismatched cloth velocities");
    expect_invalid([] {
        require(is_mesh_watertight(make_proxy_mesh(ProxyShape::Octahedron)), "octahedron proxy not watertight");
    require(is_mesh_watertight(make_proxy_mesh(ProxyShape::Icosahedron)), "icosahedron proxy not watertight");

    std::vector<Particle> pts;
        ClothMeshView cv{};
        couple_cloth_fluid(pts, cv, ClothFluidConfig{}, 0.0);
    }, "cloth coupling zero dt");

    // Fracture rejections.
    const Mesh valid_box = make_box_mesh({0, 0, 0}, {1, 1, 1});
    Mesh open_box = valid_box;
    open_box.indices.resize(30); // missing face
    expect_invalid([&] {
        FractureConfig fc; fc.impact_impulse = 20.0;
        fracture_voronoi(open_box, fc);
    }, "open mesh fracture");
    expect_invalid([&] {
        FractureConfig fc; fc.num_fragments = 1;
        fracture_voronoi(valid_box, fc);
    }, "num_fragments < 2");
    expect_invalid([&] {
        FractureConfig fc; fc.num_fragments = kMaxFractureFragments + 1;
        fracture_voronoi(valid_box, fc);
    }, "num_fragments over budget");
    expect_invalid([&] {
        split_mesh_by_plane(valid_box, {0,0,0}, {0,0,0});
    }, "zero plane normal");

    // Scene export budget rejection.
    expect_invalid([] {
        std::vector<Particle> pts(100);
        for (auto& p : pts) p.active = true;
        SceneExportOptions opts;
        opts.proxy_shape = ProxyShape::Icosahedron; // 20 tris * 100 = 2000
        opts.max_triangles = 500;
        build_particle_scene(pts, opts);
    }, "scene export triangle budget exceeded");
}

} // namespace

int main() {
    try {
        std::cout << "Running meshyni physics_particles tests...\n";
        test_emitter_determinism_and_types();
        test_aging_culling_fields_and_colliders();
        test_pbf_fluid_dambreak_and_kernels();
        test_cloth_fluid_coupling();
        test_fracture_and_dust();
        test_scene_export();
        test_invalid_and_budget_rejections();
        std::cout << "physics_particles PASS: emitters, aging/culling, PBF fluids, cloth-fluid coupling, watertight fracture/dust, scene export, and budget/input rejections\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
