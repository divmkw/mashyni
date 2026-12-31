#include "meshyni/physics_rigid.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace meshyni;
using namespace meshyni::physics::rigid;

namespace {

unsigned g_checks = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) throw std::runtime_error(std::string("FAIL: ") + msg);
}

bool near(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol;
}

bool near_vec(Vec3 a, Vec3 b, double tol = 1e-9) {
    return near(a.x, b.x, tol) && near(a.y, b.y, tol) && near(a.z, b.z, tol);
}

double vec_norm(Vec3 v) {
    return std::hypot(v.x, v.y, v.z);
}

template <class Fn>
void rejects_invalid(Fn&& fn, const char* msg) {
    bool caught = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    check(caught, msg);
}

bool bitwise_equal(double a, double b) {
    std::uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(double));
    std::memcpy(&ub, &b, sizeof(double));
    return ua == ub;
}

bool bitwise_equal_vec3(Vec3 a, Vec3 b) {
    return bitwise_equal(a.x, b.x) && bitwise_equal(a.y, b.y) && bitwise_equal(a.z, b.z);
}

bool bitwise_equal_vec4(Vec4 a, Vec4 b) {
    return bitwise_equal(a.x, b.x) && bitwise_equal(a.y, b.y)
        && bitwise_equal(a.z, b.z) && bitwise_equal(a.w, b.w);
}

TriangleMeshData make_ramp_wedge(double len_x, double height_y, double width_z) {
    // Wedge from x=0 (y=height_y) sloping down to x=len_x (y=0), base at y=0.
    // Outward CCW winding.
    const double hz = 0.5 * width_z;
    std::vector<Vec3> verts{
        {0.0, 0.0, -hz},       // 0: back-left-bottom
        {len_x, 0.0, -hz},     // 1: back-right-bottom
        {0.0, height_y, -hz},  // 2: back-left-top
        {0.0, 0.0, +hz},       // 3: front-left-bottom
        {len_x, 0.0, +hz},     // 4: front-right-bottom
        {0.0, height_y, +hz}   // 5: front-left-top
    };
    std::vector<std::uint32_t> idx{
        // Sloped top face (outward +Y/+X): (2, 5, 4) and (2, 4, 1)
        2, 5, 4,  2, 4, 1,
        // Bottom face (-Y): (0, 1, 4) and (0, 4, 3)
        0, 1, 4,  0, 4, 3,
        // Left vertical face (-X): (0, 3, 5) and (0, 5, 2)
        0, 3, 5,  0, 5, 2,
        // Back triangle (-Z): (0, 2, 1)
        0, 2, 1,
        // Front triangle (+Z): (3, 4, 5)
        3, 4, 5
    };
    return {std::move(verts), std::move(idx), false};
}

TriangleMeshData make_tessellated_floor(double half_size, int grid_n) {
    std::vector<Vec3> verts;
    std::vector<std::uint32_t> idx;
    const int stride = grid_n + 1;
    for (int iz = 0; iz <= grid_n; ++iz) {
        for (int ix = 0; ix <= grid_n; ++ix) {
            const double x = -half_size + (2.0 * half_size * ix) / grid_n;
            const double z = -half_size + (2.0 * half_size * iz) / grid_n;
            verts.push_back({x, 0.0, z});
        }
    }
    for (int iz = 0; iz < grid_n; ++iz) {
        for (int ix = 0; ix < grid_n; ++ix) {
            const std::uint32_t a = static_cast<std::uint32_t>(iz * stride + ix);
            const std::uint32_t b = a + 1;
            const std::uint32_t c = static_cast<std::uint32_t>((iz + 1) * stride + ix);
            const std::uint32_t d = c + 1;
            // CCW when viewed from +Y: (a, c, b) and (b, c, d)
            idx.insert(idx.end(), {a, c, b, b, c, d});
        }
    }
    return {std::move(verts), std::move(idx), false};
}

void test_inertia_and_kinematics() {
    // Analytic inertia checks
    const Vec3 ib = compute_box_inertia(12.0, {0.5, 1.0, 1.5});
    // Full extents (1, 2, 3): I_xx = (12/12)*(4+9) = 13, I_yy = 10, I_zz = 5.
    check(near_vec(ib, {13.0, 10.0, 5.0}, 1e-12), "analytic box inertia");

    const Vec3 is = compute_sphere_inertia(5.0, 2.0);
    // 2/5 * 5 * 4 = 8.
    check(near_vec(is, {8.0, 8.0, 8.0}, 1e-12), "analytic sphere inertia");

    const Vec3 ic_deg = compute_capsule_inertia(5.0, 2.0, 0.0);
    check(near_vec(ic_deg, is, 1e-12), "capsule half_height=0 inertia matches sphere");

    const Vec3 ic = compute_capsule_inertia(3.0, 0.25, 0.5);
    check(ic.y > 0.0 && ic.x > ic.y && near(ic.x, ic.z, 1e-12),
          "capsule axial < transverse inertia and symmetric X/Z");

    // World inverse inertia rotates cleanly by 90 deg around +Z (X <-> Y).
    RigidBody box = RigidBody::make_box({0.5, 1.0, 1.5}, 12.0, {});
    box.orientation = quat_axis_angle({0.0, 0.0, 1.0}, std::numbers::pi * 0.5);
    const Mat3 inv_iw = box.world_inverse_inertia();
    const Vec3 ex = mul(inv_iw, Vec3{1.0, 0.0, 0.0});
    const Vec3 ey = mul(inv_iw, Vec3{0.0, 1.0, 0.0});
    const Vec3 ez = mul(inv_iw, Vec3{0.0, 0.0, 1.0});
    check(near_vec(ex, {1.0 / 10.0, 0.0, 0.0}, 1e-12), "rotated world inverse inertia X");
    check(near_vec(ey, {0.0, 1.0 / 13.0, 0.0}, 1e-12), "rotated world inverse inertia Y");
    check(near_vec(ez, {0.0, 0.0, 1.0 / 5.0}, 1e-12), "rotated world inverse inertia Z");
}

void test_free_fall_trajectory() {
    WorldConfig cfg;
    cfg.gravity = {0.0, -9.81, 0.0};
    cfg.substeps = 4;
    RigidWorld world(cfg);

    const double y0 = 10.0;
    const double vy0 = 2.5;
    const double mass = 3.2;
    auto sphere = RigidBody::make_sphere(0.3, mass, {0.0, y0, 0.0});
    sphere.linear_velocity = {1.2, vy0, -0.5};
    const std::size_t sid = world.add_body(sphere);

    const double dt = 1.0 / 60.0;
    const double e0 = world.metrics().kinetic_energy_j + world.metrics().potential_energy_j;

    for (int step = 1; step <= 60; ++step) {
        world.step(dt);
        const double t = step * dt;
        const double y_exact = y0 + vy0 * t - 0.5 * 9.81 * t * t;
        const double vy_exact = vy0 - 9.81 * t;
        const double x_exact = 1.2 * t;
        const double z_exact = -0.5 * t;
        const RigidBody& b = world.body(sid);
        check(near(b.position.y, y_exact, 1e-11), "free-fall y(t) matches analytic trajectory");
        check(near(b.position.x, x_exact, 1e-11), "free-fall x(t) matches analytic trajectory");
        check(near(b.position.z, z_exact, 1e-11), "free-fall z(t) matches analytic trajectory");
        check(near(b.linear_velocity.y, vy_exact, 1e-11), "free-fall vy(t) matches analytic velocity");
    }
    const StepMetrics m = world.metrics();
    check(near(m.simulation_time_s, 1.0, 1e-12), "simulation time tracking");
    check(m.step_count == 60, "step count tracking");
    check(near(m.kinetic_energy_j + m.potential_energy_j, e0, 1e-9),
          "free-fall mechanical energy conservation");
}

void test_restitution_bounce() {
    // 1. Inelastic drop (e = 0.0) onto static plane at y = 0.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 8;
        RigidWorld world(cfg);
        world.add_body(RigidBody::make_static_plane({0, 1, 0}, 0.0));
        auto ball = RigidBody::make_sphere(0.25, 1.0, {0.0, 2.25, 0.0});
        ball.restitution = 0.0;
        const std::size_t bid = world.add_body(ball);

        double max_y_after_hit = 0.0;
        bool hit_seen = false;
        for (int i = 0; i < 120; ++i) {
            world.step(1.0 / 60.0);
            if (!world.last_contacts().empty()) hit_seen = true;
            if (hit_seen) max_y_after_hit = std::max(max_y_after_hit, world.body(bid).position.y);
        }
        check(hit_seen, "inelastic ball hit ground");
        check(max_y_after_hit < 0.27, "inelastic ball did not bounce");
        check(near(world.body(bid).position.y, 0.25, 1e-3), "inelastic ball rests on ground");
        check(std::abs(world.body(bid).linear_velocity.y) < 1e-2, "inelastic ball settles");
    }

    // 2. Elastic drop (e = 1.0) onto static plane at y = 0.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 8;
        RigidWorld world(cfg);
        auto floor = RigidBody::make_static_plane({0, 1, 0}, 0.0);
        floor.restitution = 1.0;
        world.add_body(floor);
        auto ball = RigidBody::make_sphere(0.25, 1.0, {0.0, 2.25, 0.0});
        ball.restitution = 1.0;
        const std::size_t bid = world.add_body(ball);

        bool bounced = false;
        double peak_y = 0.0;
        for (int i = 0; i < 90; ++i) {
            world.step(1.0 / 60.0);
            if (world.body(bid).linear_velocity.y > 0.5) bounced = true;
            if (bounced) peak_y = std::max(peak_y, world.body(bid).position.y);
        }
        check(bounced, "elastic ball bounced");
        // Drop height above contact y=0.25 is 2.0m; rebound peak should recover near 2.25m.
        check(std::abs(peak_y - 2.25) < 0.08, "elastic bounce recovers drop height within tolerance");
    }

    // 3. Partial restitution (e = 0.5): peak height above y=0.25 should be ~0.25 * 2.0 = 0.5m (y=0.75m).
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 8;
        RigidWorld world(cfg);
        world.add_body(RigidBody::make_static_plane({0, 1, 0}, 0.0));
        auto ball = RigidBody::make_sphere(0.25, 1.0, {0.0, 2.25, 0.0});
        ball.restitution = 0.5;
        const std::size_t bid = world.add_body(ball);

        bool rebounded = false;
        double peak_y = 0.0;
        for (int i = 0; i < 90; ++i) {
            world.step(1.0 / 60.0);
            if (world.body(bid).linear_velocity.y > 0.5) rebounded = true;
            if (rebounded) peak_y = std::max(peak_y, world.body(bid).position.y);
        }
        check(rebounded, "partial restitution ball rebounded");
        check(std::abs(peak_y - 0.75) < 0.06, "e=0.5 bounce height matches e^2 * h0");
    }

    // 4. Zero-G elastic sphere-sphere head-on collision: exact momentum & KE conservation.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, 0.0, 0.0};
        cfg.substeps = 8;
        cfg.restitution_velocity_threshold = 0.0;
        RigidWorld world(cfg);
        auto b0 = RigidBody::make_sphere(0.5, 2.0, {-1.0, 0.0, 0.0});
        b0.linear_velocity = {3.0, 0.0, 0.0};
        b0.restitution = 1.0;
        auto b1 = RigidBody::make_sphere(0.5, 1.0, {1.0, 0.0, 0.0});
        b1.linear_velocity = {0.0, 0.0, 0.0};
        b1.restitution = 1.0;
        const std::size_t id0 = world.add_body(b0);
        const std::size_t id1 = world.add_body(b1);

        const double p_init = 2.0 * 3.0;
        const double ke_init = 0.5 * 2.0 * 9.0;
        world.step_n(1.0 / 60.0, 30);
        // Analytic 1D elastic: v0' = (m0-m1)/(m0+m1)*v0 = 1.0, v1' = 2*m0/(m0+m1)*v0 = 4.0.
        check(near(world.body(id0).linear_velocity.x, 1.0, 1e-3), "elastic sphere collision v0");
        check(near(world.body(id1).linear_velocity.x, 4.0, 1e-3), "elastic sphere collision v1");
        const double p_end = 2.0 * world.body(id0).linear_velocity.x
                           + 1.0 * world.body(id1).linear_velocity.x;
        check(near(p_end, p_init, 1e-6), "linear momentum conserved");
        check(near(world.metrics().kinetic_energy_j, ke_init, 1e-2), "kinetic energy conserved");
    }
}

void test_multibox_stack_and_friction() {
    // 1. Aligned 5-box stack over 180 steps (3.0 s >= 120 steps) on static ground plane.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 6;
        cfg.velocity_iterations = 24;
        cfg.position_iterations = 8;
        RigidWorld world(cfg);

        auto floor = RigidBody::make_static_plane({0, 1, 0}, 0.0);
        floor.friction = 0.7;
        world.add_body(floor);

        std::vector<std::size_t> boxes;
        for (int i = 0; i < 5; ++i) {
            auto b = RigidBody::make_box({0.5, 0.5, 0.5}, 2.0, {0.0, 0.5 + 1.0 * i, 0.0});
            b.friction = 0.7;
            b.restitution = 0.0;
            boxes.push_back(world.add_body(b));
        }

        double worst_pen = 0.0;
        for (int step = 0; step < 180; ++step) {
            world.step(1.0 / 60.0);
            worst_pen = std::max(worst_pen, world.metrics().max_penetration_m);
        }

        check(worst_pen < 1e-3, "aligned 5-box stack max penetration bounded (< 1 mm)");
        for (int i = 0; i < 5; ++i) {
            const RigidBody& b = world.body(boxes[i]);
            const double expected_y = 0.5 + 1.0 * i;
            check(std::abs(b.position.y - expected_y) < 1e-3, "aligned stacked box height stays stable");
            check(std::hypot(b.position.x, b.position.z) < 2e-3, "aligned stacked box stays centered");
            check(vec_norm(b.linear_velocity) < 5e-3, "aligned stacked box settled");
        }
        check(world.metrics().broadphase_pairs >= 5, "broadphase detected stack pairs");
        check(world.metrics().active_contacts >= 16, "multi-point box stack manifolds active");
    }

    // 2. Rotated (alternating 30-deg yaw) 5-box stack over 180 steps (3.0 s).
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 6;
        cfg.velocity_iterations = 24;
        cfg.position_iterations = 8;
        RigidWorld world(cfg);

        auto floor = RigidBody::make_static_plane({0, 1, 0}, 0.0);
        floor.friction = 0.7;
        world.add_body(floor);

        std::vector<std::size_t> boxes;
        for (int i = 0; i < 5; ++i) {
            auto b = RigidBody::make_box({0.5, 0.5, 0.5}, 2.0, {0.0, 0.5 + 1.0 * i, 0.0});
            b.friction = 0.7;
            b.restitution = 0.0;
            if (i % 2 == 1) {
                b.orientation = quat_axis_angle({0.0, 1.0, 0.0}, std::numbers::pi / 6.0);
            }
            boxes.push_back(world.add_body(b));
        }

        double worst_pen = 0.0;
        for (int step = 0; step < 180; ++step) {
            world.step(1.0 / 60.0);
            worst_pen = std::max(worst_pen, world.metrics().max_penetration_m);
        }

        check(worst_pen < 1e-3, "rotated 5-box stack max penetration bounded (< 1 mm)");
        check(world.metrics().kinetic_energy_j < 1e-3, "rotated 5-box stack settled (KE < 1 mJ)");
        for (int i = 0; i < 5; ++i) {
            const RigidBody& b = world.body(boxes[i]);
            const double expected_y = 0.5 + 1.0 * i;
            check(std::abs(b.position.y - expected_y) < 2e-3, "rotated stacked box height stays stable");
            check(std::hypot(b.position.x, b.position.z) < 0.03, "rotated stacked box does not topple");
        }
        check(world.metrics().active_contacts >= 16, "rotated box stack manifolds active");
    }

    // Coulomb friction test on 20-degree inclined static plane.
    {
        const double slope = 20.0 * std::numbers::pi / 180.0;
        auto run_slope = [&](double mu) -> double {
            WorldConfig cfg;
            cfg.gravity = {0.0, -9.81, 0.0};
            cfg.substeps = 6;
            RigidWorld world(cfg);
            auto plane = RigidBody::make_static_plane({0, 1, 0}, 0.0);
            plane.orientation = quat_axis_angle({0, 0, 1}, -slope);
            plane.friction = mu;
            world.add_body(plane);

            auto box = RigidBody::make_box({0.4, 0.25, 0.4}, 1.0, {0.0, 0.25 / std::cos(slope), 0.0});
            box.orientation = quat_axis_angle({0, 0, 1}, -slope);
            box.friction = mu;
            const std::size_t bid = world.add_body(box);
            world.step_n(1.0 / 60.0, 60);
            return world.body(bid).position.x;
        };
        const double x_high_fric = run_slope(0.8); // tan(20 deg) = 0.364 < 0.8 -> stays put
        const double x_low_fric = run_slope(0.1);  // 0.1 < 0.364 -> slides down +X
        check(std::abs(x_high_fric) < 5e-3, "high friction holds box on 20 deg slope");
        check(x_low_fric > 0.5, "low friction allows box to slide down 20 deg slope");
    }
}

void test_narrowphase_all_pairs() {
    auto verify_symmetric = [](const RigidBody& a, const RigidBody& b, const char* label) {
        std::vector<ContactPoint> ab, ba;
        const bool hit_ab = collide_bodies(a, b, ab);
        const bool hit_ba = collide_bodies(b, a, ba);
        check(hit_ab && hit_ba, label);
        check(!ab.empty() && ab.size() == ba.size(), label);
        check(near_vec(ab[0].normal, ba[0].normal * (-1.0), 1e-9), "contact normal A->B vs B->A");
        check(near(ab[0].penetration, ba[0].penetration, 1e-9), "penetration symmetry");
    };

    const auto sphere_a = RigidBody::make_sphere(0.5, 1.0, {0.0, 0.8, 0.0});
    const auto sphere_b = RigidBody::make_sphere(0.5, 1.0, {0.0, 0.0, 0.0});
    const auto box_b = RigidBody::make_box({0.5, 0.5, 0.5}, 1.0, {0.0, 0.0, 0.0});
    const auto cap_a = RigidBody::make_capsule(0.3, 0.4, 1.0, {0.0, 0.9, 0.0});
    const auto cap_b = RigidBody::make_capsule(0.3, 0.4, 1.0, {0.4, 0.9, 0.0});
    const auto plane = RigidBody::make_static_plane({0, 1, 0}, 0.0);
    const auto mesh = RigidBody::make_static_mesh(make_tessellated_floor(2.0, 2));

    verify_symmetric(sphere_a, sphere_b, "sphere-sphere");
    verify_symmetric(sphere_a, box_b, "sphere-box");
    verify_symmetric(sphere_b, plane, "sphere-plane");
    verify_symmetric(sphere_a, cap_b, "sphere-capsule");
    verify_symmetric(sphere_b, mesh, "sphere-trimesh");

    auto box_above = RigidBody::make_box({0.5, 0.5, 0.5}, 1.0, {0.0, 0.45, 0.0});
    verify_symmetric(box_above, plane, "box-plane");
    verify_symmetric(box_above, box_b, "box-box");
    verify_symmetric(box_above, mesh, "box-trimesh");
    verify_symmetric(cap_a, box_b, "capsule-box");
    verify_symmetric(cap_a, cap_b, "capsule-capsule");

    auto cap_low = RigidBody::make_capsule(0.3, 0.5, 1.0, {0.0, 0.25, 0.0});
    cap_low.orientation = quat_axis_angle({0, 0, 1}, std::numbers::pi * 0.5); // horizontal
    std::vector<ContactPoint> cap_plane_pts;
    check(collide_bodies(cap_low, plane, cap_plane_pts), "capsule-plane hit");
    check(cap_plane_pts.size() == 2, "lying capsule-plane emits 2 contacts");
    verify_symmetric(cap_low, mesh, "capsule-trimesh");
}

void test_static_mesh_and_ramp_collision() {
    // 1. Seam-free sphere rolling across a 4x4 tessellated floor mesh.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 4;
        RigidWorld world(cfg);
        world.add_body(RigidBody::make_static_mesh(make_tessellated_floor(10.0, 4)));
        auto ball = RigidBody::make_sphere(0.3, 1.0, {-3.0, 0.3, -1.0});
        ball.linear_velocity = {2.5, 0.0, 0.8};
        const std::size_t bid = world.add_body(ball);

        double max_vy = 0.0;
        for (int i = 0; i < 120; ++i) {
            world.step(1.0 / 60.0);
            max_vy = std::max(max_vy, std::abs(world.body(bid).linear_velocity.y));
        }
        check(max_vy < 0.02, "rolling sphere does not snag on internal triangle seams");
        // Solid sphere starting with vx=2.5, w=0 spins up via Coulomb friction to v_f = (5/7)*2.5 ~ 1.786 m/s,
        // reaching x ~ -3.0 + 1.786*2.0 + 0.052 ~ 0.62 m after 2.0 s across multiple 5 m triangles.
        const RigidBody& rb = world.body(bid);
        check(rb.position.x > 0.5 && rb.position.x < 0.75, "rolling sphere traverses multiple triangles at 5/7 v0");
        check(near(rb.linear_velocity.x, -rb.angular_velocity.z * rb.collider.radius, 0.02),
              "sphere rolls without slipping after Coulomb friction spin-up");
    }

    // 2. Sphere, box, and capsule colliding with a StaticTriangleMesh ramp wedge.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 6;
        RigidWorld world(cfg);

        // Ramp slopes from (0, 2, 0) down to (4, 0, 0); floor at y = 0.
        world.add_body(RigidBody::make_static_plane({0, 1, 0}, 0.0));
        auto ramp = RigidBody::make_static_mesh(make_ramp_wedge(4.0, 2.0, 4.0));
        ramp.friction = 0.1;
        world.add_body(ramp);

        auto s = RigidBody::make_sphere(0.3, 1.0, {0.8, 2.5, -1.0});
        s.friction = 0.1;
        auto b = RigidBody::make_box({0.25, 0.25, 0.25}, 1.0, {0.8, 2.5, 0.0});
        b.friction = 0.1;
        auto c = RigidBody::make_capsule(0.2, 0.25, 1.0, {0.8, 2.5, 1.0});
        c.orientation = quat_axis_angle({1, 0, 0}, std::numbers::pi * 0.5);
        c.friction = 0.1;

        const std::size_t sid = world.add_body(s);
        const std::size_t bid = world.add_body(b);
        const std::size_t cid = world.add_body(c);

        double max_pen = 0.0;
        for (int i = 0; i < 150; ++i) {
            world.step(1.0 / 60.0);
            max_pen = std::max(max_pen, world.metrics().max_penetration_m);
        }
        check(max_pen < 0.02, "ramp collision penetration bounded");
        check(world.body(sid).position.x > 2.5 && world.body(sid).position.y > 0.2,
              "sphere slides down ramp without tunneling");
        check(world.body(bid).position.x > 2.0 && world.body(bid).position.y > 0.15,
              "box slides down ramp without tunneling");
        check(world.body(cid).position.x > 2.0 && world.body(cid).position.y > 0.15,
              "capsule slides down ramp without tunneling");
    }
}

void test_constraints() {
    // 1. DistanceConstraint pendulum.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 6;
        RigidWorld world(cfg);

        auto bob = RigidBody::make_sphere(0.2, 2.0, {2.0, 3.0, 0.0});
        const std::size_t bid = world.add_body(bob);

        DistanceConstraint dc;
        dc.body_a = bid;
        dc.body_b = std::nullopt; // world anchor
        dc.local_anchor_a = {0.0, 0.0, 0.0};
        dc.local_anchor_b = {0.0, 3.0, 0.0};
        dc.rest_length = 2.0;
        world.add_distance_constraint(dc);

        double max_err = 0.0;
        double min_x = 1e9;
        double min_y = 1e9;
        for (int i = 0; i < 180; ++i) {
            world.step(1.0 / 60.0);
            const Vec3 pos = world.body(bid).position;
            const double dist = vec_norm(pos - Vec3{0.0, 3.0, 0.0});
            max_err = std::max(max_err, std::abs(dist - 2.0));
            min_x = std::min(min_x, pos.x);
            min_y = std::min(min_y, pos.y);
        }
        check(max_err < 1e-3, "DistanceConstraint maintains pendulum length (< 1 mm)");
        check(min_y < 1.1 && min_x < -1.5, "pendulum swung through bottom and across to negative X");
    }

    // 2. BallSocketConstraint 2-body chain.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 6;
        RigidWorld world(cfg);

        auto link0 = RigidBody::make_box({0.5, 0.1, 0.1}, 1.0, {0.5, 4.0, 0.0});
        auto link1 = RigidBody::make_box({0.5, 0.1, 0.1}, 1.0, {1.5, 4.0, 0.0});
        const std::size_t id0 = world.add_body(link0);
        const std::size_t id1 = world.add_body(link1);

        BallSocketConstraint b0;
        b0.body_a = id0;
        b0.body_b = std::nullopt;
        b0.local_anchor_a = {-0.5, 0.0, 0.0};
        b0.local_anchor_b = {0.0, 4.0, 0.0};
        world.add_ball_socket_constraint(b0);

        BallSocketConstraint b1;
        b1.body_a = id0;
        b1.body_b = id1;
        b1.local_anchor_a = {0.5, 0.0, 0.0};
        b1.local_anchor_b = {-0.5, 0.0, 0.0};
        world.add_ball_socket_constraint(b1);

        double max_anchor_err = 0.0;
        for (int i = 0; i < 120; ++i) {
            world.step(1.0 / 60.0);
            const Mat3 r0 = quat_to_mat3(world.body(id0).orientation);
            const Mat3 r1 = quat_to_mat3(world.body(id1).orientation);
            const Vec3 p0_a = world.body(id0).position + mul(r0, Vec3{-0.5, 0.0, 0.0});
            const Vec3 p0_b = world.body(id0).position + mul(r0, Vec3{0.5, 0.0, 0.0});
            const Vec3 p1_a = world.body(id1).position + mul(r1, Vec3{-0.5, 0.0, 0.0});
            max_anchor_err = std::max(max_anchor_err, vec_norm(p0_a - Vec3{0.0, 4.0, 0.0}));
            max_anchor_err = std::max(max_anchor_err, vec_norm(p1_a - p0_b));
        }
        check(max_anchor_err < 2e-3, "BallSocketConstraint anchor separation bounded (< 2 mm)");
    }

    // 3. HingeConstraint with axis alignment + limits + motor.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 6;
        RigidWorld world(cfg);

        auto anchor = RigidBody::make_box({0.2, 0.2, 0.2}, 0.0, {-0.3, 3.0, 0.0}, MotionType::Static);
        auto arm = RigidBody::make_box({0.8, 0.1, 0.1}, 2.0, {0.8, 3.0, 0.0});
        const std::size_t aid = world.add_body(anchor);
        const std::size_t arm_id = world.add_body(arm);

        HingeConstraint hc;
        hc.body_a = aid;
        hc.body_b = arm_id;
        hc.local_anchor_a = {0.3, 0.0, 0.0};
        hc.local_anchor_b = {-0.8, 0.0, 0.0};
        hc.local_axis_a = {0.0, 0.0, 1.0};
        hc.local_axis_b = {0.0, 0.0, 1.0};
        hc.enable_limits = true;
        hc.lower_angle_rad = -0.5;
        hc.upper_angle_rad = 0.5;
        world.add_hinge_constraint(hc);

        world.step_n(1.0 / 60.0, 120);
        const Mat3 r_arm = quat_to_mat3(world.body(arm_id).orientation);
        const Vec3 z_axis = mul(r_arm, Vec3{0.0, 0.0, 1.0});
        check(near_vec(z_axis, {0.0, 0.0, 1.0}, 2e-3), "HingeConstraint maintains hinge axis");
        const Vec3 pivot = world.body(arm_id).position + mul(r_arm, Vec3{-0.8, 0.0, 0.0});
        check(vec_norm(pivot - Vec3{0.0, 3.0, 0.0}) < 2e-3, "HingeConstraint maintains pivot");
        const Vec3 x_axis = mul(r_arm, Vec3{1.0, 0.0, 0.0});
        const double angle = std::atan2(x_axis.y, x_axis.x);
        check(angle >= -0.53 && angle <= 0.53, "HingeConstraint respects lower/upper angle limits");
    }

    // 4. Hinge motor drive test.
    {
        WorldConfig cfg;
        cfg.gravity = {0.0, 0.0, 0.0};
        cfg.substeps = 4;
        RigidWorld world(cfg);
        auto rotor = RigidBody::make_box({0.5, 0.1, 0.1}, 1.0, {0.0, 0.0, 0.0});
        const std::size_t rid = world.add_body(rotor);

        HingeConstraint hc;
        hc.body_a = rid;
        hc.body_b = std::nullopt;
        hc.local_axis_a = {0.0, 1.0, 0.0};
        hc.local_axis_b = {0.0, 1.0, 0.0};
        hc.enable_motor = true;
        hc.target_angular_velocity = -4.0; // note: wB - wA = target -> wA = -target = +4.0
        hc.max_motor_torque = 20.0;
        world.add_hinge_constraint(hc);

        world.step_n(1.0 / 60.0, 30);
        check(near(world.body(rid).angular_velocity.y, 4.0, 1e-2),
              "HingeConstraint motor reaches target angular velocity");
    }
}

void test_scene_bridge_and_determinism() {
    auto build_and_run = [](std::vector<RigidBody>& out_bodies, StepMetrics& out_metrics) {
        WorldConfig cfg;
        cfg.gravity = {0.0, -9.81, 0.0};
        cfg.substeps = 4;
        RigidWorld world(cfg);

        auto plane = RigidBody::make_static_plane({0, 1, 0}, 0.0);
        plane.color = {0.4, 0.45, 0.5};
        world.add_body(plane);
        auto ramp = RigidBody::make_static_mesh(make_ramp_wedge(3.0, 1.2, 2.0), {-1.5, 0.0, 0.0});
        ramp.color = {0.6, 0.5, 0.4};
        world.add_body(ramp);

        auto box = RigidBody::make_box({0.25, 0.25, 0.25}, 1.5, {-0.8, 1.8, 0.0});
        box.color = {0.8, 0.3, 0.2};
        const std::size_t bid = world.add_body(box);
        auto sph = RigidBody::make_sphere(0.22, 1.0, {0.2, 2.2, 0.2});
        sph.restitution = 0.6;
        sph.color = {0.2, 0.7, 0.9};
        world.add_body(sph);
        auto cap = RigidBody::make_capsule(0.18, 0.3, 1.2, {1.2, 1.5, -0.3});
        cap.orientation = quat_axis_angle({0.0, 0.0, 1.0}, 0.4);
        cap.color = {0.3, 0.85, 0.4};
        world.add_body(cap);

        std::vector<std::size_t> mapping;
        Scene scene = world.export_scene({}, &mapping);
        validate_scene(scene);
        check(mapping.size() == 5 && scene.nodes.size() == 5, "export_scene generated all nodes");
        const Bounds bnds = scene_bounds(scene);
        check(bnds.max.y > bnds.min.y, "exported scene bounds valid");

        world.step_n(1.0 / 60.0, 120);
        world.sync_scene_nodes(scene, mapping);
        validate_scene(scene);
        check(near_vec(transform_point(world_transforms(scene)[bid], {}),
                       world.body(bid).position, 1e-12),
              "sync_scene_nodes updates node transform accurately");

        out_bodies = world.bodies();
        out_metrics = world.metrics();
    };

    std::vector<RigidBody> run1, run2;
    StepMetrics m1, m2;
    build_and_run(run1, m1);
    build_and_run(run2, m2);

    check(run1.size() == run2.size(), "determinism body count");
    for (std::size_t i = 0; i < run1.size(); ++i) {
        check(bitwise_equal_vec3(run1[i].position, run2[i].position), "bitwise deterministic position");
        check(bitwise_equal_vec4(run1[i].orientation, run2[i].orientation), "bitwise deterministic orientation");
        check(bitwise_equal_vec3(run1[i].linear_velocity, run2[i].linear_velocity), "bitwise deterministic vel");
        check(bitwise_equal_vec3(run1[i].angular_velocity, run2[i].angular_velocity), "bitwise deterministic ang vel");
    }
    check(bitwise_equal(m1.max_penetration_m, m2.max_penetration_m), "bitwise deterministic penetration");
    check(bitwise_equal(m1.kinetic_energy_j, m2.kinetic_energy_j), "bitwise deterministic KE");
    check(m1.active_contacts == m2.active_contacts && m1.broadphase_pairs == m2.broadphase_pairs,
          "deterministic contact and broadphase counts");
}

void test_invalid_and_budget_rejections() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Bad masses
    rejects_invalid([] { (void)RigidBody::make_box({0.5, 0.5, 0.5}, 0.0); }, "zero dynamic mass");
    rejects_invalid([] { (void)RigidBody::make_sphere(0.5, -2.0); }, "negative dynamic mass");
    rejects_invalid([&] { (void)RigidBody::make_sphere(0.5, nan); }, "NaN mass");
    rejects_invalid([&] { (void)RigidBody::make_capsule(0.2, 0.3, inf); }, "Inf mass");
    rejects_invalid([] { (void)RigidBody::make_box({0.5, 0.5, 0.5}, 1e12); }, "over-budget mass");

    // Bad shapes & motions
    rejects_invalid([] { (void)Collider::box({0.0, 0.5, 0.5}); }, "zero box extent");
    rejects_invalid([] { (void)Collider::sphere(-0.1); }, "negative sphere radius");
    rejects_invalid([] { (void)Collider::capsule(0.2, -0.1); }, "negative capsule half_height");
    rejects_invalid([] { (void)Collider::static_plane({0, 0, 0}, 0.0); }, "zero plane normal");
    rejects_invalid([] { (void)Collider::static_triangle_mesh({}, {}); }, "empty trimesh");
    rejects_invalid([] {
        (void)Collider::static_triangle_mesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {0, 1, 9});
    }, "trimesh index out of range");
    rejects_invalid([] {
        RigidBody b;
        b.collider = Collider::static_plane({0, 1, 0}, 0.0);
        b.motion = MotionType::Dynamic;
        b.recompute_mass_properties();
    }, "dynamic StaticPlane rejected");

    // Bad body state & step inputs
    {
        RigidWorld world;
        auto b = RigidBody::make_sphere(0.5, 1.0);
        b.orientation = {0, 0, 0, 0};
        rejects_invalid([&] { world.add_body(b); }, "zero quaternion");
        b.orientation = {1, 1, 1, 1};
        rejects_invalid([&] { world.add_body(b); }, "non-unit quaternion");
        b.orientation = {0, 0, 0, 1};
        b.restitution = 1.5;
        rejects_invalid([&] { world.add_body(b); }, "restitution > 1");
        b.restitution = 0.5;
        b.friction = -0.1;
        rejects_invalid([&] { world.add_body(b); }, "negative friction");
        b.friction = 0.5;
        b.linear_damping = -1.0;
        rejects_invalid([&] { world.add_body(b); }, "negative damping");

        world.add_body(RigidBody::make_sphere(0.5, 1.0));
        rejects_invalid([&] { world.step(0.0); }, "zero dt");
        rejects_invalid([&] { world.step(-0.01); }, "negative dt");
        rejects_invalid([&] { world.step(nan); }, "NaN dt");
        rejects_invalid([&] { world.step(2.0); }, "dt > max");

        world.mutable_body(0).position.x = inf;
        rejects_invalid([&] { world.step(1.0 / 60.0); }, "mutated non-finite position caught at step");
    }

    // Bad config & constraints
    rejects_invalid([] {
        WorldConfig c;
        c.substeps = 0;
        RigidWorld w(c);
    }, "zero substeps");
    rejects_invalid([] {
        WorldConfig c;
        c.substeps = kMaxSubsteps + 1;
        RigidWorld w(c);
    }, "excessive substeps");
    rejects_invalid([] {
        WorldConfig c;
        c.gravity.y = std::numeric_limits<double>::quiet_NaN();
        RigidWorld w(c);
    }, "NaN gravity");

    {
        RigidWorld w;
        w.add_body(RigidBody::make_sphere(0.5, 1.0));
        DistanceConstraint bad_d;
        bad_d.body_a = 5;
        rejects_invalid([&] { w.add_distance_constraint(bad_d); }, "constraint invalid body_a");
        bad_d.body_a = 0;
        bad_d.body_b = 0;
        rejects_invalid([&] { w.add_distance_constraint(bad_d); }, "constraint self-body");
        bad_d.body_b = std::nullopt;
        bad_d.rest_length = -0.5;
        rejects_invalid([&] { w.add_distance_constraint(bad_d); }, "negative rest_length");

        HingeConstraint bad_h;
        bad_h.body_a = 0;
        bad_h.local_axis_a = {0, 0, 0};
        rejects_invalid([&] { w.add_hinge_constraint(bad_h); }, "zero hinge axis");
        bad_h.local_axis_a = {0, 0, 1};
        bad_h.enable_limits = true;
        bad_h.lower_angle_rad = 1.0;
        bad_h.upper_angle_rad = 0.5;
        rejects_invalid([&] { w.add_hinge_constraint(bad_h); }, "inverted hinge limits");
    }

    // Budget caps
    {
        RigidWorld w;
        for (std::size_t i = 0; i < kMaxBodies; ++i) {
            w.add_body(RigidBody::make_sphere(0.5, 1.0, {static_cast<double>(i), 0.0, 0.0}));
        }
        rejects_invalid([&] { w.add_body(RigidBody::make_sphere(0.5, 1.0)); }, "kMaxBodies exceeded");
    }
    {
        RigidWorld w;
        w.add_body(RigidBody::make_sphere(0.5, 1.0));
        DistanceConstraint dc;
        dc.body_a = 0;
        for (std::size_t i = 0; i < kMaxConstraints; ++i) {
            w.add_distance_constraint(dc);
        }
        rejects_invalid([&] { w.add_distance_constraint(dc); }, "kMaxConstraints exceeded");
    }
}

} // namespace

int main() {
    try {
        test_inertia_and_kinematics();
        test_free_fall_trajectory();
        test_restitution_bounce();
        test_multibox_stack_and_friction();
        test_narrowphase_all_pairs();
        test_static_mesh_and_ramp_collision();
        test_constraints();
        test_scene_bridge_and_determinism();
        test_invalid_and_budget_rejections();
        std::cout << "physics_rigid_tests: " << g_checks << " checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
