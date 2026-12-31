#include "meshyni/physics_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace meshyni::physics::cuda;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct ParityMetrics {
    double pos_max_abs{};
    double pos_rel_l2{};
    double vel_max_abs{};
    double vel_rel_l2{};
};

ParityMetrics compare_states(const std::vector<Particle>& cpu, const std::vector<Particle>& gpu) {
    check(cpu.size() == gpu.size(), "particle count mismatch between CPU and CUDA");
    ParityMetrics m{};
    double pos_sq_err = 0.0, pos_sq_ref = 0.0;
    double vel_sq_err = 0.0, vel_sq_ref = 0.0;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        const Particle& a = cpu[i];
        const Particle& b = gpu[i];
        check(finite_f3(b.position) && finite_f3(b.velocity), "nonfinite GPU particle output");
        for (float d : {a.position.x - b.position.x, a.position.y - b.position.y, a.position.z - b.position.z}) {
            pos_sq_err += static_cast<double>(d) * d;
            m.pos_max_abs = std::max(m.pos_max_abs, static_cast<double>(std::fabs(d)));
        }
        pos_sq_ref += static_cast<double>(a.position.x) * a.position.x +
                      static_cast<double>(a.position.y) * a.position.y +
                      static_cast<double>(a.position.z) * a.position.z;

        for (float d : {a.velocity.x - b.velocity.x, a.velocity.y - b.velocity.y, a.velocity.z - b.velocity.z}) {
            vel_sq_err += static_cast<double>(d) * d;
            m.vel_max_abs = std::max(m.vel_max_abs, static_cast<double>(std::fabs(d)));
        }
        vel_sq_ref += static_cast<double>(a.velocity.x) * a.velocity.x +
                      static_cast<double>(a.velocity.y) * a.velocity.y +
                      static_cast<double>(a.velocity.z) * a.velocity.z;
    }
    m.pos_rel_l2 = std::sqrt(pos_sq_err / std::max(1e-20, pos_sq_ref));
    m.vel_rel_l2 = std::sqrt(vel_sq_err / std::max(1e-20, vel_sq_ref));
    return m;
}

ParticleBatch make_cloth_sphere_batch(int grid_n) {
    ParticleBatch b;
    const float spacing = 0.06f;
    const float half = 0.5f * static_cast<float>(grid_n - 1) * spacing;
    b.particles.reserve(static_cast<std::size_t>(grid_n) * grid_n);
    for (int z = 0; z < grid_n; ++z) {
        for (int x = 0; x < grid_n; ++x) {
            const float px = static_cast<float>(x) * spacing - half;
            const float pz = static_cast<float>(z) * spacing - half;
            const bool pinned = (z == 0 && (x == 0 || x == grid_n / 2 || x == grid_n - 1));
            b.particles.push_back({{px, 1.35f, pz}, {0.0f, 0.0f, 0.0f}, pinned ? 0.0f : 20.0f, 0.015f});
        }
    }
    auto idx = [&](int x, int z) { return z * grid_n + x; };
    const float diag = spacing * std::sqrt(2.0f);
    for (int z = 0; z < grid_n; ++z) {
        for (int x = 0; x < grid_n; ++x) {
            if (x + 1 < grid_n) {
                b.constraints.push_back({idx(x, z), idx(x + 1, z), spacing, 0.0f});
            }
            if (z + 1 < grid_n) {
                b.constraints.push_back({idx(x, z), idx(x, z + 1), spacing, 0.0f});
            }
            if (x + 1 < grid_n && z + 1 < grid_n) {
                b.constraints.push_back({idx(x, z), idx(x + 1, z + 1), diag, 0.0f});
                b.constraints.push_back({idx(x + 1, z), idx(x, z + 1), diag, 0.0f});
            }
        }
    }
    b.planes.push_back({{0.0f, 1.0f, 0.0f}, 0.0f, 0.1f, 0.5f});
    b.spheres.push_back({{0.0f, 0.75f, 0.0f}, 0.42f, 0.05f, 0.4f});
    return b;
}

ParticleBatch make_large_particle_batch(int count) {
    ParticleBatch b;
    b.particles.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const float fx = static_cast<float>((i % 256) - 128) * 0.02f;
        const float fz = static_cast<float>(((i / 256) % 256) - 128) * 0.02f;
        const float fy = 1.2f + static_cast<float>(i % 17) * 0.05f;
        b.particles.push_back({{fx, fy, fz}, {0.2f * ((i % 5) - 2), -0.5f, 0.1f * ((i % 3) - 1)}, 1.0f, 0.02f});
    }
    b.planes.push_back({{0.0f, 1.0f, 0.0f}, 0.0f, 0.65f, 0.25f});
    b.spheres.push_back({{0.0f, 0.5f, 0.0f}, 0.45f, 0.7f, 0.15f});
    return b;
}

} // namespace

int main() {
    try {
        // 1. Validate CPU rejection guards (always active even without GPU).
        {
            const ParticleBatch ok = make_cloth_sphere_batch(6);
            const StepParams good{};
            auto rejected_cpu = [&](const ParticleBatch& b, const StepParams& p, int s) {
                try {
                    (void)step_particles_cpu(b, p, s);
                } catch (const std::runtime_error&) {
                    return true;
                }
                return false;
            };
            auto bad_p = good;
            bad_p.dt = 0.0f;
            check(rejected_cpu(ok, bad_p, 1), "CPU accepted dt=0");
            bad_p = good;
            bad_p.substeps = 0;
            check(rejected_cpu(ok, bad_p, 1), "CPU accepted substeps=0");
            bad_p = good;
            bad_p.gravity = {0.0f, std::numeric_limits<float>::infinity(), 0.0f};
            check(rejected_cpu(ok, bad_p, 1), "CPU accepted nonfinite gravity");

            ParticleBatch bad_b = ok;
            bad_b.constraints.push_back({0, 0, 0.1f, 0.0f});
            check(rejected_cpu(bad_b, good, 1), "CPU accepted self-constraint");

            bad_b = ok;
            bad_b.planes[0].normal = {0.0f, 0.0f, 0.0f};
            check(rejected_cpu(bad_b, good, 1), "CPU accepted zero plane normal");
            check(rejected_cpu(ok, good, 0), "CPU accepted steps=0");
        }

        // 2. Analytic CPU sanity: free fall, restitution bounce, friction, and compliance.
        {
            ParticleBatch drop;
            drop.particles.push_back({{0.0f, 5.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 1.0f, 0.1f});
            drop.planes.push_back({{0.0f, 1.0f, 0.0f}, 0.0f, 0.8f, 0.0f});
            StepParams p;
            p.gravity = {0.0f, -9.81f, 0.0f};
            p.dt = 0.5f;
            p.substeps = 250;
            const auto res = step_particles_cpu(drop, p, 1);
            const double expected_y = 5.0 - 0.5 * 9.81 * 0.5 * 0.5;
            check(std::fabs(res.particles[0].position.y - expected_y) < 0.015,
                  "CPU free-fall deviated from analytic trajectory");

            // Step another 0.6s so it impacts floor and bounces upward.
            ParticleBatch bounce_batch = drop;
            bounce_batch.particles[0] = res.particles[0];
            p.dt = 0.6f;
            p.substeps = 240;
            const auto bounced = step_particles_cpu(bounce_batch, p, 1);
            check(bounced.particles[0].velocity.y > 0.5f && bounced.particles[0].position.y >= 0.1f - 1e-5f,
                  "Restitution bounce failed on plane impact");

            // Sliding friction check: mu=0.5 decelerates more than mu=0.0.
            auto slide_test = [](float mu) {
                ParticleBatch b;
                b.particles.push_back({{0.0f, 0.1f, 0.0f}, {3.0f, 0.0f, 0.0f}, 1.0f, 0.1f});
                b.planes.push_back({{0.0f, 1.0f, 0.0f}, 0.0f, 0.0f, mu});
                StepParams sp{{0.0f, -9.81f, 0.0f}, 0.25f, 0.0f, 50, 1, 1.0f};
                return step_particles_cpu(b, sp, 1).particles[0].velocity.x;
            };
            check(slide_test(0.0f) > 2.99f && slide_test(0.5f) < 2.0f,
                  "Coulomb plane friction failed");
        }

        // 3. Check CUDA availability and explicit throw when invalid.
        const std::string diag = physics_cuda_diagnostic();
        std::cout << diag << '\n';

        const ParticleBatch cloth = make_cloth_sphere_batch(24);
        const StepParams sim_params{{0.0f, -9.81f, 0.0f}, 1.0f / 60.0f, 0.05f, 6, 20, 1.0f};

        auto rejected_cuda = [&](const ParticleBatch& b, const StepParams& p, int s) {
            try {
                (void)step_particles_cuda(b, p, s);
            } catch (const std::runtime_error&) {
                return true;
            }
            return false;
        };

        // Guard checks on CUDA API regardless of driver availability.
        {
            StepParams bad_p = sim_params;
            bad_p.dt = -0.01f;
            check(rejected_cuda(cloth, bad_p, 1), "CUDA accepted negative dt");
            ParticleBatch over_cap;
            over_cap.particles.resize(4'000'001u, {{0.f, 1.f, 0.f}, {0.f, 0.f, 0.f}, 1.f, 0.01f});
            check(rejected_cuda(over_cap, sim_params, 1), "CUDA accepted >4M particle count");
        }

        if (diag.find("embedded physics kernel") == std::string::npos) {
            check(rejected_cuda(cloth, sim_params, 1),
                  "unavailable CUDA backend silently succeeded instead of throwing");
            std::cout << "SKIP physical CUDA physics execution (driver or PTX unavailable)\n";
            return 77;
        }

        // 4. Physical GPU vs CPU parity on constrained cloth + sphere/plane drape (60 steps).
        const int cloth_steps = 60;
        const StepResult cpu_cloth = step_particles_cpu(cloth, sim_params, cloth_steps);
        const StepResult gpu_cloth = step_particles_cuda(cloth, sim_params, cloth_steps);
        check(gpu_cloth.backend == "cuda" && gpu_cloth.compute_seconds >= 0.0, "CUDA backend metadata invalid");
        check(gpu_cloth.vram_free_after_bytes >= (512ull << 20), "GPU violated >=512 MiB desktop headroom");
        check(gpu_cloth.gpu_alloc_bytes <= (512ull << 20), "GPU violated 512 MiB alloc cap");

        const ParityMetrics cloth_parity = compare_states(cpu_cloth.particles, gpu_cloth.particles);
        std::cout << "Cloth+constraints (" << cloth.particles.size() << " particles, "
                  << cloth.constraints.size() << " constraints, " << cloth_steps
                  << " steps x " << sim_params.substeps << " substeps x "
                  << sim_params.solver_iterations << " iters):\n"
                  << "  pos max_abs=" << cloth_parity.pos_max_abs
                  << ", pos rel_L2=" << cloth_parity.pos_rel_l2
                  << ", vel max_abs=" << cloth_parity.vel_max_abs
                  << ", vel rel_L2=" << cloth_parity.vel_rel_l2 << '\n'
                  << "  CPU compute_s=" << cpu_cloth.compute_seconds
                  << ", CUDA compute_s=" << gpu_cloth.compute_seconds << '\n'
                  << "  GPU alloc_bytes=" << gpu_cloth.gpu_alloc_bytes
                  << ", VRAM total=" << (gpu_cloth.vram_total_bytes >> 20) << " MiB"
                  << ", free_before=" << (gpu_cloth.vram_free_before_bytes >> 20) << " MiB"
                  << ", free_after=" << (gpu_cloth.vram_free_after_bytes >> 20) << " MiB\n";

        check(cloth_parity.pos_max_abs <= 1e-4 && cloth_parity.pos_rel_l2 <= 1e-4,
              "Cloth CPU/CUDA position parity outside tolerance");
        check(cloth_parity.vel_max_abs <= 5e-4 && cloth_parity.vel_rel_l2 <= 5e-4,
              "Cloth CPU/CUDA velocity parity outside tolerance");

        // Verify pinned particles stayed fixed, dynamic particles stayed outside colliders,
        // and cloth actually draped over the sphere with bounded constraint stretch.
        float min_cloth_y = 10.0f;
        float max_cloth_y = -10.0f;
        for (std::size_t i = 0; i < gpu_cloth.particles.size(); ++i) {
            const Particle& g = gpu_cloth.particles[i];
            min_cloth_y = std::min(min_cloth_y, g.position.y);
            max_cloth_y = std::max(max_cloth_y, g.position.y);
            if (cloth.particles[i].inv_mass == 0.0f) {
                check(g.position.x == cloth.particles[i].position.x &&
                      g.position.y == cloth.particles[i].position.y &&
                      g.position.z == cloth.particles[i].position.z,
                      "pinned particle moved on GPU");
            } else {
                check(g.position.y >= g.radius - 1e-5f, "GPU particle penetrated floor plane");
                const Float3 d = g.position - cloth.spheres[0].center;
                check(length_f3(d) >= cloth.spheres[0].radius + g.radius - 1e-5f,
                      "GPU particle penetrated sphere collider");
            }
        }
        check(min_cloth_y < 1.10f && max_cloth_y > 1.18f,
              "Cloth did not drape over sphere");
        double max_stretch = 0.0;
        for (const DistanceConstraint& c : cloth.constraints) {
            const float len = length_f3(gpu_cloth.particles[c.a].position - gpu_cloth.particles[c.b].position);
            max_stretch = std::max(max_stretch, static_cast<double>(std::fabs(len - c.rest_length) / c.rest_length));
        }
        check(max_stretch < 0.05, "Cloth constraint stretch exceeded 5% bound");
        std::cout << "  cloth max_edge_stretch=" << max_stretch
                  << ", min_y=" << min_cloth_y << ", max_y=" << max_cloth_y << '\n';

        // Zero-gravity rest invariance + compliant spring parity on GPU.
        {
            ParticleBatch rest_cloth = make_cloth_sphere_batch(6);
            rest_cloth.planes.clear();
            rest_cloth.spheres.clear();
            const StepParams zero_g{{0.0f, 0.0f, 0.0f}, 1.0f / 60.0f, 0.0f, 4, 8, 1.0f};
            const StepResult rest_gpu = step_particles_cuda(rest_cloth, zero_g, 10);
            const ParityMetrics rest_err = compare_states(rest_cloth.particles, rest_gpu.particles);
            check(rest_err.pos_max_abs < 1e-6 && rest_err.vel_max_abs < 1e-6,
                  "Zero-gravity rest invariance violated on GPU");

            ParticleBatch spring;
            spring.particles.push_back({{0.0f, 2.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0.0f, 0.01f});
            spring.particles.push_back({{0.0f, 1.5f, 0.0f}, {0.0f, 0.0f, 0.0f}, 1.0f, 0.01f});
            spring.constraints.push_back({0, 1, 0.5f, 0.02f});
            const StepParams sp_params{{0.0f, -9.81f, 0.0f}, 1.0f / 60.0f, 0.0f, 4, 8, 1.0f};
            const StepResult sp_cpu = step_particles_cpu(spring, sp_params, 20);
            const StepResult sp_gpu = step_particles_cuda(spring, sp_params, 20);
            const ParityMetrics sp_err = compare_states(sp_cpu.particles, sp_gpu.particles);
            check(sp_err.pos_max_abs <= 1e-5 && sp_err.vel_max_abs <= 1e-4,
                  "Compliant spring CPU/CUDA parity failed");
            check(sp_gpu.particles[1].position.y < 1.48f,
                  "Compliant spring failed to extend under gravity");

            ParticleBatch empty_batch;
            const StepResult empty_gpu = step_particles_cuda(empty_batch, sp_params, 1);
            check(empty_gpu.backend == "cuda" && empty_gpu.particles.empty() &&
                  empty_gpu.vram_free_after_bytes >= (512ull << 20),
                  "Empty batch CUDA probe failed");
        }

        // Determinism check: repeat CUDA call must be bit-identical.
        const StepResult gpu_cloth_repeat = step_particles_cuda(cloth, sim_params, cloth_steps);
        for (std::size_t i = 0; i < gpu_cloth.particles.size(); ++i) {
            const Particle& a = gpu_cloth.particles[i];
            const Particle& b = gpu_cloth_repeat.particles[i];
            check(a.position.x == b.position.x && a.position.y == b.position.y && a.position.z == b.position.z &&
                  a.velocity.x == b.velocity.x && a.velocity.y == b.velocity.y && a.velocity.z == b.velocity.z,
                  "CUDA simulation not bit-deterministic across repeated runs");
        }

        // 5. Large particle batch parity + throughput benchmark (65,536 particles, 30 steps).
        const ParticleBatch swarm = make_large_particle_batch(65536);
        const StepParams swarm_params{{0.0f, -9.81f, 0.0f}, 1.0f / 60.0f, 0.02f, 4, 1, 1.0f};
        const StepResult cpu_swarm = step_particles_cpu(swarm, swarm_params, 30);
        const StepResult gpu_swarm = step_particles_cuda(swarm, swarm_params, 30);
        const ParityMetrics swarm_parity = compare_states(cpu_swarm.particles, gpu_swarm.particles);
        std::cout << "Particle swarm (65536 particles, 30 steps x 4 substeps):\n"
                  << "  pos max_abs=" << swarm_parity.pos_max_abs
                  << ", pos rel_L2=" << swarm_parity.pos_rel_l2
                  << ", vel max_abs=" << swarm_parity.vel_max_abs
                  << ", vel rel_L2=" << swarm_parity.vel_rel_l2 << '\n'
                  << "  CPU compute_s=" << cpu_swarm.compute_seconds
                  << ", CUDA compute_s=" << gpu_swarm.compute_seconds << '\n'
                  << "  GPU alloc_bytes=" << gpu_swarm.gpu_alloc_bytes
                  << ", VRAM free_after=" << (gpu_swarm.vram_free_after_bytes >> 20) << " MiB\n";

        check(swarm_parity.pos_max_abs <= 1e-4 && swarm_parity.pos_rel_l2 <= 1e-4,
              "Swarm CPU/CUDA position parity outside tolerance");
        check(swarm_parity.vel_max_abs <= 5e-4 && swarm_parity.vel_rel_l2 <= 5e-4,
              "Swarm CPU/CUDA velocity parity outside tolerance");

        // 6. Allocation cap enforcement (>512 MiB buffer rejected even with valid particle count <=4M).
        {
            ParticleBatch huge;
            // 4M particles * (32 + 12 + 4) = 192 MB; add 8M constraints * (12 + 4 + 16 + 16) = 384 MB -> 576 MB > 512 MiB cap!
            huge.particles.resize(4'000'000u, {{0.f, 1.f, 0.f}, {0.f, 0.f, 0.f}, 1.f, 0.01f});
            huge.constraints.resize(8'000'000u, {0, 1, 0.1f, 0.0f});
            check(rejected_cuda(huge, sim_params, 1), "CUDA accepted allocation exceeding 512 MiB cap");
        }

        std::cout << "CUDA physics PTX, driver JIT, parity, determinism, headroom, and guards passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
