#include "meshyni/physics.hpp"
#include "meshyni/rig.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace meshyni;
using namespace meshyni::physics;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("physics_tests FAIL: ") + msg);
}

template <class Fn>
void expect_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, msg);
}

AnimatedAsset make_test_rig() {
    AnimatedAsset asset;
    Material mat;
    mat.name = "rig_mat";
    mat.base_color = {0.35, 0.55, 0.72};
    asset.scene.materials.push_back(mat);
    asset.scene.nodes = {
        {"MeshNode", -1, Mat4{}, {0}},
        {"RootJoint", -1, translation({0.0, 0.8, 0.0}), {}},
        {"ArmJoint", 1, translation({0.35, 0.35, 0.0}), {}}
    };
    for (const auto& n : asset.scene.nodes) {
        asset.rest_trs.push_back(decompose_trs(n.local));
    }
    asset.node_morph_weights.resize(asset.scene.nodes.size());
    asset.skins.push_back({
        "skin0",
        {1, 2},
        {translation({0.0, -0.8, 0.0}), translation({-0.35, -1.15, 0.0})}
    });

    Mesh m;
    m.name = "rig_box";
    m.material = 0;
    std::vector<Influence> inf;
    auto add_box = [&](Vec3 lo, Vec3 hi, std::uint32_t j) {
        const std::uint32_t base = static_cast<std::uint32_t>(m.vertices.size());
        const Vec3 cs[8]{
            {lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z}, {lo.x, hi.y, lo.z},
            {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z}, {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}
        };
        for (const Vec3& c : cs) {
            m.vertices.push_back({c, {0, 1, 0}, {0, 0}, std::nullopt});
            inf.push_back({{j, 0, 0, 0}, {1.0, 0.0, 0.0, 0.0}});
        }
        const std::uint32_t idx[36]{
            0,2,1, 0,3,2, 4,5,6, 4,6,7,
            0,1,5, 0,5,4, 3,7,6, 3,6,2,
            0,4,7, 0,7,3, 1,2,6, 1,6,5
        };
        for (auto k : idx) m.indices.push_back(base + k);
    };
    add_box({-0.25, 0.5, -0.2}, {0.25, 1.35, 0.2}, 0);
    add_box({0.25, 1.05, -0.1}, {0.75, 1.25, 0.1}, 1);
    asset.scene.meshes.push_back(std::move(m));
    asset.bindings.push_back({0, 0, 0, std::move(inf)});

    Clip clip;
    clip.name = "Raise";
    clip.duration = 1.0;
    const Vec4 q0{0, 0, 0, 1};
    const Vec4 q1 = quat_axis_angle({0, 0, 1}, 0.5);
    clip.channels.push_back({
        2, ChannelPath::Rotation, Interpolation::Linear, 4,
        {0.0, 1.0}, {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w}
    });
    asset.clips.push_back(std::move(clip));
    validate_asset(asset);
    return asset;
}

void test_rigid_drop_and_collide() {
    // 1. Free-fall + restitution = 0.5 bounce
    DropSpec ds;
    ds.initial_y_m = 2.25;
    ds.radius_m = 0.25;
    ds.restitution = 0.5;
    ds.steps = 90;
    ds.dt_s = 1.0 / 60.0;
    ds.substeps = 8;

    std::vector<SequenceFrame> frames;
    const auto d_res = run_rigid_drop(ds, &frames, 15);
    check(d_res.impact_step.has_value(), "drop impacted floor");
    check(d_res.max_penetration_m < 2e-3, "drop penetration bounded");
    check(std::abs(d_res.bounce_height_above_contact_m - 0.5) < 0.05,
          "e=0.5 bounce height matches e^2 * 2.0");
    check(frames.size() >= 7, "sequence frames captured");

    // Pre-impact free-fall analytic accuracy
    for (const auto& s : d_res.trajectory) {
        if (s.step < *d_res.impact_step - 1) {
            const double y_exact = ds.initial_y_m - 0.5 * 9.81 * s.time_s * s.time_s;
            const double vy_exact = -9.81 * s.time_s;
            check(std::abs(s.y_m - y_exact) < 1e-6, "pre-impact free-fall y matches analytic");
            check(std::abs(s.vy_mps - vy_exact) < 1e-6, "pre-impact free-fall vy matches analytic");
        }
    }

    // 2. Inelastic drop e = 0.0
    DropSpec inel = ds;
    inel.restitution = 0.0;
    const auto inel_res = run_rigid_drop(inel);
    check(inel_res.bounce_height_above_contact_m < 5e-3, "inelastic drop does not bounce");

    // 3. Multi-body stack stability + determinism
    CollideSpec cs;
    cs.mode = CollideMode::Stack;
    cs.box_count = 4;
    cs.steps = 150;
    const auto c1 = run_rigid_collide(cs);
    const auto c2 = run_rigid_collide(cs);
    check(c1.max_penetration_m < 2e-3, "stack penetration bounded");
    check(c1.kinetic_energy_j < 1e-2, "stack settled");
    check(c1.max_lateral_drift_m < 0.05, "stack upright");
    check(c1.bodies.size() == 4 && c1.bodies.size() == c2.bodies.size(), "stack body count");
    for (std::size_t i = 0; i < c1.bodies.size(); ++i) {
        check(c1.bodies[i].position.y == c2.bodies[i].position.y, "stack deterministic");
    }

    // 4. Ramp & Impact modes
    CollideSpec impact = cs;
    impact.mode = CollideMode::Impact;
    impact.steps = 90;
    check(run_rigid_collide(impact).max_penetration_m < 5e-3, "impact collision bounded");
    CollideSpec ramp = cs;
    ramp.mode = CollideMode::Ramp;
    ramp.steps = 90;
    check(run_rigid_collide(ramp).max_penetration_m < 2e-2, "ramp collision bounded");
}

void test_cloth_softbody_and_rig() {
    ClothSimSpec sp;
    sp.mode = ClothMode::SphereDrape;
    sp.steps = 90;
    const auto sr = run_cloth_sim(sp);
    check(sr.diagnostics.max_penetration_m < 1e-3, "sphere drape bounded penetration");
    check(sr.diagnostics.max_edge_stretch <= 1.07, "sphere drape stretch bounded");
    check(sr.diagnostics.active_contacts + sr.diagnostics.edge_contacts > 0, "sphere drape contacts");

    ClothSimSpec sb;
    sb.mode = ClothMode::SoftBodyDrop;
    sb.steps = 90;
    const auto sbr = run_cloth_sim(sb);
    check(sbr.diagnostics.max_penetration_m < 1e-3, "soft body zero penetration");
    check(sbr.diagnostics.volume_ratio >= 0.97 && sbr.diagnostics.volume_ratio <= 1.03,
          "soft body volume preserved");

    const AnimatedAsset rig = make_test_rig();
    const Scene posed = bake_pose(rig, sample_clip(rig, 0, 1.0, false));
    ClothSimSpec rg;
    rg.mode = ClothMode::RigDrape;
    rg.steps = 80;
    rg.posed_scene = &posed;
    const auto rgr = run_cloth_sim(rg);
    check(rgr.diagnostics.max_penetration_m <= 1e-3, "rig drape bounded penetration");
    check(rgr.diagnostics.max_edge_stretch <= 1.09, "rig drape stretch bounded");
    check(rgr.diagnostics.active_contacts + rgr.diagnostics.edge_contacts > 0, "rig drape contacts");
}

void test_particles_fluid_fracture() {
    ParticleSimSpec ps1;
    ps1.seed = 42;
    ps1.steps = 40;
    const auto pr1 = run_particle_sim(ps1);
    const auto pr2 = run_particle_sim(ps1);
    check(pr1.conserved && pr1.stats.active_count == 200, "particle conservation");
    check(pr1.active_particles.size() == pr2.active_particles.size(), "particle determinism size");
    for (std::size_t i = 0; i < pr1.active_particles.size(); ++i) {
        check(pr1.active_particles[i].position.x == pr2.active_particles[i].position.x,
              "particle determinism pos");
    }
    ParticleSimSpec ps_other = ps1;
    ps_other.seed = 99;
    const auto pr3 = run_particle_sim(ps_other);
    check(pr3.active_particles[0].position.x != pr1.active_particles[0].position.x,
          "different seed alters particle trajectory");

    FluidSimSpec fl;
    fl.mode = FluidMode::DamBreak;
    fl.steps = 60;
    const auto fr = run_fluid_sim(fl);
    check(fr.metrics.count_conserved && fr.contained, "fluid count & containment");
    check(fr.metrics.avg_density_error < 0.05, "fluid density error < 5%");

    FluidSimSpec flc = fl;
    flc.mode = FluidMode::ClothCoupled;
    flc.steps = 50;
    const auto frc = run_fluid_sim(flc);
    check(frc.metrics.count_conserved && frc.contained, "cloth-coupled fluid contained");
    check(frc.wetted_triangles > 0 && frc.reflected_particles > 0, "cloth-fluid coupling engaged");

    FractureSimSpec fx_below;
    fx_below.impulse = 5.0;
    const auto f0 = run_fracture_sim(fx_below);
    check(!f0.fractured && f0.fragment_count == 1 && f0.dust_count == 0, "below threshold stays intact");

    FractureSimSpec fx_above;
    fx_above.impulse = 25.0;
    fx_above.max_fragments = 8;
    const auto f1 = run_fracture_sim(fx_above);
    check(f1.fractured && f1.fragment_count >= 2 && f1.all_watertight, "above threshold watertight fracture");
    check(f1.volume_error_rel < 1e-6 && f1.mass_error_rel < 1e-6, "fracture volume/mass conserved");
    check(f1.dust_count == 64 && f1.shard_mesh_indices.size() == f1.fragment_count, "dust & shard mesh map");
}

void test_cuda_parity_and_sequence_export() {
    CudaParitySpec cpu_spec;
    cpu_spec.mode = CudaBackendMode::Cpu;
    cpu_spec.particle_count = 256;
    cpu_spec.steps = 10;
    const auto cpu_only = run_cuda_parity(cpu_spec);
    check(cpu_only.cpu_ran && !cpu_only.cuda_ran && cpu_only.backend_cpu == "cpu", "CPU mode ran");

    const std::string diag = cuda::physics_cuda_diagnostic();
    if (diag.find("embedded physics kernel") != std::string::npos) {
        CudaParitySpec parity_spec = cpu_spec;
        parity_spec.mode = CudaBackendMode::Parity;
        parity_spec.particle_count = 1024;
        parity_spec.steps = 20;
        const auto pr = run_cuda_parity(parity_spec);
        check(pr.cpu_ran && pr.cuda_ran && pr.backend_cuda == "cuda", "CUDA parity ran");
        check(pr.pos_max_abs_error <= 1e-4 && pr.pos_rel_l2 <= 1e-4, "CUDA/CPU pos parity");
        check(pr.vel_max_abs_error <= 5e-4 && pr.vel_rel_l2 <= 5e-4, "CUDA/CPU vel parity");
        check(pr.vram_free_after_bytes >= (512ull << 20), "VRAM headroom maintained");
    } else {
        CudaParitySpec gpu_spec = cpu_spec;
        gpu_spec.mode = CudaBackendMode::Cuda;
        expect_throws([&] { (void)run_cuda_parity(gpu_spec); },
                      "unavailable CUDA must throw rather than fallback");
    }

    // Sequence export test in unique temp dir
    const fs::path tmp_dir = fs::temp_directory_path() / "meshyni_p4_seq_test_dir";
    fs::remove_all(tmp_dir);
    std::vector<SequenceFrame> frames;
    DropSpec ds;
    ds.steps = 20;
    (void)run_rigid_drop(ds, &frames, 5);
    SequenceExportSpec es;
    es.directory = tmp_dir;
    es.fps = 24;
    es.width = 64;
    es.height = 64;
    es.export_json_frames = true;
    es.render_ppm_frames = true;
    const auto ex = export_simulation_sequence(frames, es);
    check(ex.frame_count == frames.size() && fs::exists(ex.manifest_path), "sequence exported");
    expect_throws([&] { (void)export_simulation_sequence(frames, es); },
                  "sequence export refuses existing directory");
    fs::remove_all(tmp_dir);
}

void test_rejections() {
    DropSpec bad_drop;
    bad_drop.dt_s = 0.0;
    expect_throws([&] { (void)run_rigid_drop(bad_drop); }, "reject dt=0");
    bad_drop.dt_s = 1.0 / 60.0;
    bad_drop.substeps = 0;
    expect_throws([&] { (void)run_rigid_drop(bad_drop); }, "reject substeps=0");
    bad_drop.substeps = 4;
    bad_drop.initial_y_m = 0.1;
    expect_throws([&] { (void)run_rigid_drop(bad_drop); }, "reject initial_y < radius");

    ClothSimSpec bad_rig;
    bad_rig.mode = ClothMode::RigDrape;
    bad_rig.posed_scene = nullptr;
    expect_throws([&] { (void)run_cloth_sim(bad_rig); }, "reject RigDrape without scene");

    FractureSimSpec bad_fx;
    bad_fx.impulse = -1.0;
    expect_throws([&] { (void)run_fracture_sim(bad_fx); }, "reject negative fracture impulse");
}

} // namespace

int main() {
    try {
        test_rigid_drop_and_collide();
        test_cloth_softbody_and_rig();
        test_particles_fluid_fracture();
        test_cuda_parity_and_sequence_export();
        test_rejections();
        std::cout << "physics_tests PASS: unified rigid, cloth/softbody/rig, particles/fluid/coupling, fracture/dust, CUDA parity, sequence export & rejections\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
