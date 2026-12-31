#pragma once

// Plain-ABI host/device particle and XPBD distance-constraint integration
// kernel shared between the CPU reference path and freestanding Clang CUDA
// (--cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_75 -std=c++17).

#ifndef MESHYNI_FREESTANDING_CUDA
#include <cstddef>
#include <math.h>
#include <string>
#include <vector>
#endif
#include <float.h>

#ifndef MESHYNI_HD
# if defined(__CUDACC__)
#   define MESHYNI_HD __host__ __device__ inline
# else
#   define MESHYNI_HD inline
# endif
#endif

namespace meshyni::physics::cuda {

struct Float3 {
    float x;
    float y;
    float z;
};

struct Particle {
    Float3 position;
    Float3 velocity;
    float inv_mass; // 0.0f = pinned/static; > 0.0f = dynamic (1/kg)
    float radius;   // >= 0.0f collision radius in metres
};

struct DistanceConstraint {
    int a;
    int b;
    float rest_length; // >= 0.0f (metres)
    float compliance;  // >= 0.0f (XPBD compliance in m/N; 0 = rigid)
};

struct PlaneCollider {
    Float3 normal;     // unit outward normal
    float offset;      // dot(normal, x) >= offset + radius
    float restitution; // [0, 1]
    float friction;    // >= 0
};

struct SphereCollider {
    Float3 center;
    float radius;      // > 0.0f
    float restitution; // [0, 1]
    float friction;    // >= 0
};

struct StepParams {
    Float3 gravity{0.0f, -9.81f, 0.0f};
    float dt{1.0f / 60.0f};
    float damping{0.0f};
    int substeps{4};
    int solver_iterations{8};
    float constraint_relaxation{1.0f}; // (0, 1]
};

struct ConstraintRef {
    int constraint_index;
    float sign; // +1.0f for endpoint a, -1.0f for endpoint b
};

struct SimView {
    Particle* particles;
    Float3* prev_positions;
    Float3* constraint_deltas;
    float* lambdas;
    const DistanceConstraint* constraints;
    const int* particle_adj_offsets;
    const ConstraintRef* particle_adj;
    const PlaneCollider* planes;
    const SphereCollider* spheres;
    int particle_count;
    int constraint_count;
    int plane_count;
    int sphere_count;
};

MESHYNI_HD Float3 operator+(Float3 a, Float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
MESHYNI_HD Float3 operator-(Float3 a, Float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
MESHYNI_HD Float3 operator-(Float3 v) { return {-v.x, -v.y, -v.z}; }
MESHYNI_HD Float3 operator*(Float3 v, float s) { return {v.x * s, v.y * s, v.z * s}; }
MESHYNI_HD Float3 operator*(float s, Float3 v) { return v * s; }
MESHYNI_HD Float3 operator/(Float3 v, float s) { return {v.x / s, v.y / s, v.z / s}; }
MESHYNI_HD float dot(Float3 a, Float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
MESHYNI_HD Float3 cross(Float3 a, Float3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
MESHYNI_HD Float3 f3_abs(Float3 v) { return {fabsf(v.x), fabsf(v.y), fabsf(v.z)}; }
MESHYNI_HD float f3_max_comp(Float3 v) { return fmaxf(v.x, fmaxf(v.y, v.z)); }
MESHYNI_HD bool finite_f32(float x) { return x <= FLT_MAX && x >= -FLT_MAX; }
MESHYNI_HD bool finite_f3(Float3 v) { return finite_f32(v.x) && finite_f32(v.y) && finite_f32(v.z); }

MESHYNI_HD float length_f3(Float3 v) {
    const float scale = f3_max_comp(f3_abs(v));
    if (!(scale > 0.0f)) return 0.0f;
    const Float3 u = v / scale;
    return scale * sqrtf(dot(u, u));
}

MESHYNI_HD Float3 normalize_f3(Float3 v) {
    const float scale = f3_max_comp(f3_abs(v));
    if (!(scale > 0.0f) || !finite_f3(v)) return {0.0f, 0.0f, 0.0f};
    const Float3 u = v / scale;
    return u / sqrtf(dot(u, u));
}

MESHYNI_HD void step_particle_predict(SimView& view, const StepParams& params, float dt_sub, int i) {
    if (i < 0 || i >= view.particle_count) return;
    Particle p = view.particles[i];
    view.prev_positions[i] = p.position;
    if (!(p.inv_mass > 0.0f)) return;
    Float3 v = p.velocity + params.gravity * dt_sub;
    const float damp = fmaxf(0.0f, 1.0f - params.damping * dt_sub);
    v = v * damp;
    p.velocity = v;
    p.position = p.position + v * dt_sub;
    view.particles[i] = p;
}

MESHYNI_HD void step_clear_lambda(SimView& view, int e) {
    if (e < 0 || e >= view.constraint_count) return;
    view.lambdas[e] = 0.0f;
}

// Jacobi-preconditioned XPBD constraint evaluation using Gershgorin degree
// weighting (wa * deg_a + wb * deg_b + alpha_tilde) so any constraint graph
// has spectral radius <= 1 without data races or atomic non-determinism.
MESHYNI_HD void step_constraint_solve(SimView& view, float inv_dt2, float relaxation, int e) {
    if (e < 0 || e >= view.constraint_count) return;
    const DistanceConstraint c = view.constraints[e];
    const float wa = view.particles[c.a].inv_mass;
    const float wb = view.particles[c.b].inv_mass;
    const float w_sum = wa + wb;
    if (!(w_sum > 0.0f)) {
        view.constraint_deltas[e] = {0.0f, 0.0f, 0.0f};
        return;
    }
    const Float3 diff = view.particles[c.a].position - view.particles[c.b].position;
    const float dist = length_f3(diff);
    if (!(dist > 1e-12f)) {
        view.constraint_deltas[e] = {0.0f, 0.0f, 0.0f};
        return;
    }
    const Float3 n = diff / dist;
    const float err = dist - c.rest_length;
    const int deg_a = view.particle_adj_offsets[c.a + 1] - view.particle_adj_offsets[c.a];
    const int deg_b = view.particle_adj_offsets[c.b + 1] - view.particle_adj_offsets[c.b];
    const float alpha_tilde = c.compliance * inv_dt2;
    const float denom = wa * float(deg_a > 0 ? deg_a : 1)
                      + wb * float(deg_b > 0 ? deg_b : 1)
                      + alpha_tilde;
    if (!(denom > 0.0f)) {
        view.constraint_deltas[e] = {0.0f, 0.0f, 0.0f};
        return;
    }
    const float dlambda = relaxation * (-err - alpha_tilde * view.lambdas[e]) / denom;
    view.lambdas[e] = view.lambdas[e] + dlambda;
    view.constraint_deltas[e] = n * dlambda;
}

MESHYNI_HD void step_particle_apply_constraints(SimView& view, int i) {
    if (i < 0 || i >= view.particle_count) return;
    const float wi = view.particles[i].inv_mass;
    if (!(wi > 0.0f)) return;
    const int start = view.particle_adj_offsets[i];
    const int end = view.particle_adj_offsets[i + 1];
    if (end <= start) return;
    Float3 sum{0.0f, 0.0f, 0.0f};
    for (int k = start; k < end; ++k) {
        const ConstraintRef ref = view.particle_adj[k];
        sum = sum + view.constraint_deltas[ref.constraint_index] * ref.sign;
    }
    view.particles[i].position = view.particles[i].position + sum * wi;
}

MESHYNI_HD void resolve_contact_velocity(Float3 n, float restitution, float friction,
                                         float gravity_along_n, float dt_sub, Float3& vel) {
    const float vn = dot(vel, n);
    const Float3 vt = vel - n * vn;
    const float thresh = 2.0f * fabsf(gravity_along_n) * dt_sub + 1e-5f;
    float vn_new = vn;
    if (vn < -thresh && restitution > 0.0f) {
        vn_new = -restitution * vn;
    } else if (vn < 0.0f) {
        vn_new = 0.0f;
    }
    const float delta_vn = fmaxf(0.0f, vn_new - vn);
    Float3 vt_new = vt;
    const float vt_len = length_f3(vt);
    if (friction > 0.0f && vt_len > 1e-9f && delta_vn > 0.0f) {
        const float drop = friction * delta_vn;
        const float scale = fmaxf(0.0f, 1.0f - drop / vt_len);
        vt_new = vt * scale;
    }
    vel = vt_new + n * vn_new;
}

MESHYNI_HD void step_particle_collide_finalize(SimView& view, const StepParams& params, float dt_sub, int i) {
    if (i < 0 || i >= view.particle_count) return;
    Particle p = view.particles[i];
    if (!(p.inv_mass > 0.0f)) return;
    Float3 pos = p.position;
    const Float3 prev = view.prev_positions[i];
    Float3 vel = (pos - prev) / dt_sub;

    for (int k = 0; k < view.plane_count; ++k) {
        const PlaneCollider pl = view.planes[k];
        const float signed_dist = dot(pl.normal, pos) - (pl.offset + p.radius);
        if (signed_dist < 0.0f) {
            pos = pos - pl.normal * signed_dist;
            resolve_contact_velocity(pl.normal, pl.restitution, pl.friction,
                                     dot(params.gravity, pl.normal), dt_sub, vel);
        }
    }

    for (int k = 0; k < view.sphere_count; ++k) {
        const SphereCollider sp = view.spheres[k];
        const Float3 d = pos - sp.center;
        const float dist = length_f3(d);
        const float min_dist = sp.radius + p.radius;
        if (dist < min_dist) {
            const Float3 n = (dist > 1e-12f) ? (d / dist) : Float3{0.0f, 1.0f, 0.0f};
            pos = sp.center + n * min_dist;
            resolve_contact_velocity(n, sp.restitution, sp.friction,
                                     dot(params.gravity, n), dt_sub, vel);
        }
    }

    p.position = pos;
    p.velocity = vel;
    view.particles[i] = p;
}

#ifndef MESHYNI_FREESTANDING_CUDA

struct ParticleBatch {
    std::vector<Particle> particles;
    std::vector<DistanceConstraint> constraints;
    std::vector<PlaneCollider> planes;
    std::vector<SphereCollider> spheres;
};

struct StepResult {
    std::vector<Particle> particles;
    std::string backend;
    double compute_seconds{};
    std::size_t gpu_alloc_bytes{};
    std::size_t vram_free_before_bytes{};
    std::size_t vram_free_after_bytes{};
    std::size_t vram_total_bytes{};
};

// Executes `steps` steps of `params.dt` (each split into `params.substeps`).
// Both functions validate identically and throw std::runtime_error on invalid
// arguments, budget violations, or unavailable CUDA driver/PTX.
StepResult step_particles_cpu(const ParticleBatch& batch, const StepParams& params, int steps = 1);
StepResult step_particles_cuda(const ParticleBatch& batch, const StepParams& params, int steps = 1);
std::string physics_cuda_diagnostic();

#endif

} // namespace meshyni::physics::cuda
