#include "meshyni/physics_particles.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace meshyni::physics::particles {
namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kEps = 1e-12;

[[noreturn]] void fail(const char* msg) {
    throw std::invalid_argument(msg);
}

bool is_finite(double x) noexcept {
    return std::isfinite(x);
}

bool is_finite(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool unit_interval(double x) noexcept {
    return std::isfinite(x) && x >= 0.0 && x <= 1.0;
}

bool valid_color(Vec3 c) noexcept {
    return unit_interval(c.x) && unit_interval(c.y) && unit_interval(c.z);
}

double length_sq(Vec3 v) noexcept {
    return dot(v, v);
}

double length(Vec3 v) noexcept {
    return std::sqrt(dot(v, v));
}

Vec3 safe_normalize(Vec3 v, Vec3 fallback = {0.0, 1.0, 0.0}) noexcept {
    const double len_sq = length_sq(v);
    if (!std::isfinite(len_sq) || len_sq <= 1e-24) {
        return fallback;
    }
    return v * (1.0 / std::sqrt(len_sq));
}

Vec3 require_unit(Vec3 v, const char* msg) {
    if (!is_finite(v)) {
        fail(msg);
    }
    const double len_sq = length_sq(v);
    if (!(len_sq > 1e-24)) {
        fail(msg);
    }
    return v * (1.0 / std::sqrt(len_sq));
}

void orthonormal_basis(Vec3 n, Vec3& t, Vec3& b) noexcept {
    const Vec3 up = (std::abs(n.y) < 0.9) ? Vec3{0.0, 1.0, 0.0} : Vec3{1.0, 0.0, 0.0};
    t = safe_normalize(cross(up, n), {1.0, 0.0, 0.0});
    b = cross(n, t);
}

// -----------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64) and Curl Turbulence Noise
// -----------------------------------------------------------------------------

struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) noexcept
        : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}

    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * uniform01();
    }
};

double hash_lattice(std::int64_t ix, std::int64_t iy, std::int64_t iz,
                    std::uint64_t seed, std::uint64_t channel) noexcept {
    std::uint64_t h = seed ^ (channel * 0x9e3779b97f4a7c15ULL);
    h ^= static_cast<std::uint64_t>(ix) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
    h ^= static_cast<std::uint64_t>(iy) * 0xd6e8feb86659fd93ULL;
    h = (h ^ (h >> 27)) * 0xa5a3564e27f8862dULL;
    h ^= static_cast<std::uint64_t>(iz) * 0x517cc1b727220a95ULL;
    h ^= h >> 31;
    return static_cast<double>(h >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

double fade5(double t) noexcept {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

double smooth_noise3(Vec3 p, std::uint64_t seed, std::uint64_t channel) noexcept {
    const double fx = std::floor(p.x);
    const double fy = std::floor(p.y);
    const double fz = std::floor(p.z);
    const auto ix = static_cast<std::int64_t>(fx);
    const auto iy = static_cast<std::int64_t>(fy);
    const auto iz = static_cast<std::int64_t>(fz);
    const double ux = fade5(p.x - fx);
    const double uy = fade5(p.y - fy);
    const double uz = fade5(p.z - fz);

    auto lerp = [](double a, double b, double t) noexcept { return a + (b - a) * t; };
    const double c000 = hash_lattice(ix, iy, iz, seed, channel);
    const double c100 = hash_lattice(ix + 1, iy, iz, seed, channel);
    const double c010 = hash_lattice(ix, iy + 1, iz, seed, channel);
    const double c110 = hash_lattice(ix + 1, iy + 1, iz, seed, channel);
    const double c001 = hash_lattice(ix, iy, iz + 1, seed, channel);
    const double c101 = hash_lattice(ix + 1, iy, iz + 1, seed, channel);
    const double c011 = hash_lattice(ix, iy + 1, iz + 1, seed, channel);
    const double c111 = hash_lattice(ix + 1, iy + 1, iz + 1, seed, channel);

    const double x00 = lerp(c000, c100, ux);
    const double x10 = lerp(c010, c110, ux);
    const double x01 = lerp(c001, c101, ux);
    const double x11 = lerp(c011, c111, ux);
    const double y0 = lerp(x00, x10, uy);
    const double y1 = lerp(x01, x11, uy);
    return lerp(y0, y1, uz);
}

Vec3 potential_fbm(Vec3 p, const TurbulenceField& field, double time) noexcept {
    Vec3 sum{};
    double amp = 1.0;
    double freq = field.frequency;
    double norm = 0.0;
    for (int o = 0; o < field.octaves; ++o) {
        const Vec3 q = p * freq + Vec3{time * field.time_scale, time * field.time_scale * 0.7, -time * field.time_scale * 0.5};
        sum.x += amp * smooth_noise3(q, field.seed, static_cast<std::uint64_t>(o * 3 + 0));
        sum.y += amp * smooth_noise3(q, field.seed, static_cast<std::uint64_t>(o * 3 + 1));
        sum.z += amp * smooth_noise3(q, field.seed, static_cast<std::uint64_t>(o * 3 + 2));
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    return sum * (norm > 0.0 ? (1.0 / norm) : 1.0);
}

Vec3 eval_turbulence(const TurbulenceField& field, Vec3 p, double time) noexcept {
    if (field.strength <= 0.0) {
        return {};
    }
    const double h = 1e-3 / std::max(field.frequency, 1e-4);
    const double inv2h = 0.5 / h;
    const Vec3 px_p = potential_fbm(p + Vec3{h, 0, 0}, field, time);
    const Vec3 px_m = potential_fbm(p - Vec3{h, 0, 0}, field, time);
    const Vec3 py_p = potential_fbm(p + Vec3{0, h, 0}, field, time);
    const Vec3 py_m = potential_fbm(p - Vec3{0, h, 0}, field, time);
    const Vec3 pz_p = potential_fbm(p + Vec3{0, 0, h}, field, time);
    const Vec3 pz_m = potential_fbm(p - Vec3{0, 0, h}, field, time);

    const Vec3 curl{
        (py_p.z - py_m.z) * inv2h - (pz_p.y - pz_m.y) * inv2h,
        (pz_p.x - pz_m.x) * inv2h - (px_p.z - px_m.z) * inv2h,
        (px_p.y - px_m.y) * inv2h - (py_p.x - py_m.x) * inv2h
    };
    return curl * (field.strength / std::max(field.frequency, 1e-4));
}

Vec3 eval_vortex(const VortexField& field, Vec3 p) noexcept {
    if (field.strength == 0.0 && field.radial_pull == 0.0) {
        return {};
    }
    const Vec3 axis = safe_normalize(field.axis, {0.0, 1.0, 0.0});
    const Vec3 d = p - field.origin;
    const Vec3 d_perp = d - axis * dot(d, axis);
    const double r = length(d_perp);
    if (r <= 1e-12) {
        return {};
    }
    const Vec3 r_dir = d_perp * (1.0 / r);
    const Vec3 t_dir = cross(axis, r_dir);
    // Rankine profile: linear inside core_radius, decaying 1/r outside.
    const double profile = (r < field.core_radius) ? (r / field.core_radius) : (field.core_radius / r);
    double falloff = 1.0;
    if (field.falloff_radius > 0.0) {
        const double q = r / field.falloff_radius;
        falloff = 1.0 / (1.0 + q * q);
    }
    const double scale = profile * falloff;
    return t_dir * (field.strength * scale) - r_dir * (field.radial_pull * scale);
}

// -----------------------------------------------------------------------------
// Closest point on triangle, BVH, and shared boundary collision handling
// -----------------------------------------------------------------------------

struct ClosestTriResult {
    Vec3 point{};
    Vec3 barycentric{};
    double dist_sq{0.0};
};

ClosestTriResult closest_point_on_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) noexcept {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const double d1 = dot(ab, ap);
    const double d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return {a, {1.0, 0.0, 0.0}, length_sq(p - a)};
    }

    const Vec3 bp = p - b;
    const double d3 = dot(ab, bp);
    const double d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        return {b, {0.0, 1.0, 0.0}, length_sq(p - b)};
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double denom = d1 - d3;
        const double v = (denom > 0.0) ? (d1 / denom) : 0.0;
        const Vec3 q = a + ab * v;
        return {q, {1.0 - v, v, 0.0}, length_sq(p - q)};
    }

    const Vec3 cp = p - c;
    const double d5 = dot(ab, cp);
    const double d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        return {c, {0.0, 0.0, 1.0}, length_sq(p - c)};
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double denom = d2 - d6;
        const double w = (denom > 0.0) ? (d2 / denom) : 0.0;
        const Vec3 q = a + ac * w;
        return {q, {1.0 - w, 0.0, w}, length_sq(p - q)};
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double denom = (d4 - d3) + (d5 - d6);
        const double w = (denom > 0.0) ? ((d4 - d3) / denom) : 0.0;
        const Vec3 q = b + (c - b) * w;
        return {q, {0.0, 1.0 - w, w}, length_sq(p - q)};
    }

    const double denom = va + vb + vc;
    if (denom <= 1e-24) {
        return {a, {1.0, 0.0, 0.0}, length_sq(p - a)};
    }
    const double inv = 1.0 / denom;
    const double v = vb * inv;
    const double w = vc * inv;
    const double u = 1.0 - v - w;
    const Vec3 q = a * u + b * v + c * w;
    return {q, {u, v, w}, length_sq(p - q)};
}

struct TriBvhNode {
    Vec3 bmin{};
    Vec3 bmax{};
    std::uint32_t left{0};
    std::uint32_t right{0};
    std::uint32_t first{0};
    std::uint32_t count{0};
};

struct TriData {
    Vec3 a, b, c;
    Vec3 face_normal;
    Vec3 centroid;
    Vec3 bmin, bmax;
    std::uint32_t i0, i1, i2;
};

class TriangleBvh {
public:
    void build(std::span<const Vec3> positions, std::span<const std::uint32_t> indices) {
        tris_.clear();
        nodes_.clear();
        order_.clear();
        const std::size_t ntri = indices.size() / 3;
        tris_.reserve(ntri);
        for (std::size_t f = 0; f < ntri; ++f) {
            const std::uint32_t i0 = indices[3 * f + 0];
            const std::uint32_t i1 = indices[3 * f + 1];
            const std::uint32_t i2 = indices[3 * f + 2];
            const Vec3 p0 = positions[i0];
            const Vec3 p1 = positions[i1];
            const Vec3 p2 = positions[i2];
            TriData td{};
            td.a = p0;
            td.b = p1;
            td.c = p2;
            td.i0 = i0;
            td.i1 = i1;
            td.i2 = i2;
            td.face_normal = safe_normalize(cross(p1 - p0, p2 - p0), {0.0, 1.0, 0.0});
            td.centroid = (p0 + p1 + p2) * (1.0 / 3.0);
            td.bmin = {
                std::min({p0.x, p1.x, p2.x}),
                std::min({p0.y, p1.y, p2.y}),
                std::min({p0.z, p1.z, p2.z})
            };
            td.bmax = {
                std::max({p0.x, p1.x, p2.x}),
                std::max({p0.y, p1.y, p2.y}),
                std::max({p0.z, p1.z, p2.z})
            };
            tris_.push_back(td);
        }
        order_.resize(ntri);
        std::iota(order_.begin(), order_.end(), 0U);
        if (!tris_.empty()) {
            nodes_.reserve(2 * ntri);
            build_node(0, ntri);
        }
    }

    void build_from_mesh(const Mesh& mesh) {
        std::vector<Vec3> pos(mesh.vertices.size());
        for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
            pos[i] = mesh.vertices[i].position;
        }
        build(pos, mesh.indices);
    }

    bool empty() const noexcept { return tris_.empty(); }
    const std::vector<TriData>& triangles() const noexcept { return tris_; }

    template <typename Fn>
    void query_aabb(Vec3 qmin, Vec3 qmax, Fn&& fn) const {
        if (nodes_.empty()) {
            return;
        }
        std::array<std::uint32_t, 128> stack{};
        std::size_t sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const TriBvhNode& node = nodes_[stack[--sp]];
            if (node.bmax.x < qmin.x || node.bmin.x > qmax.x ||
                node.bmax.y < qmin.y || node.bmin.y > qmax.y ||
                node.bmax.z < qmin.z || node.bmin.z > qmax.z) {
                continue;
            }
            if (node.count > 0) {
                for (std::uint32_t k = 0; k < node.count; ++k) {
                    const std::uint32_t tri_idx = order_[node.first + k];
                    const TriData& t = tris_[tri_idx];
                    if (t.bmax.x < qmin.x || t.bmin.x > qmax.x ||
                        t.bmax.y < qmin.y || t.bmin.y > qmax.y ||
                        t.bmax.z < qmin.z || t.bmin.z > qmax.z) {
                        continue;
                    }
                    fn(tri_idx, t);
                }
            } else {
                if (sp + 2 <= stack.size()) {
                    stack[sp++] = node.left;
                    stack[sp++] = node.right;
                }
            }
        }
    }

private:
    std::vector<TriData> tris_{};
    std::vector<TriBvhNode> nodes_{};
    std::vector<std::uint32_t> order_{};

    std::uint32_t build_node(std::size_t begin, std::size_t end) {
        const auto node_idx = static_cast<std::uint32_t>(nodes_.size());
        nodes_.push_back({});
        Vec3 lo = tris_[order_[begin]].bmin;
        Vec3 hi = tris_[order_[begin]].bmax;
        Vec3 clo = tris_[order_[begin]].centroid;
        Vec3 chi = clo;
        for (std::size_t i = begin + 1; i < end; ++i) {
            const TriData& t = tris_[order_[i]];
            lo = {std::min(lo.x, t.bmin.x), std::min(lo.y, t.bmin.y), std::min(lo.z, t.bmin.z)};
            hi = {std::max(hi.x, t.bmax.x), std::max(hi.y, t.bmax.y), std::max(hi.z, t.bmax.z)};
            clo = {std::min(clo.x, t.centroid.x), std::min(clo.y, t.centroid.y), std::min(clo.z, t.centroid.z)};
            chi = {std::max(chi.x, t.centroid.x), std::max(chi.y, t.centroid.y), std::max(chi.z, t.centroid.z)};
        }
        nodes_[node_idx].bmin = lo;
        nodes_[node_idx].bmax = hi;
        const std::size_t count = end - begin;
        if (count <= 4) {
            nodes_[node_idx].first = static_cast<std::uint32_t>(begin);
            nodes_[node_idx].count = static_cast<std::uint32_t>(count);
            return node_idx;
        }
        const Vec3 ext = chi - clo;
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z >= ext.y) axis = 2;
        const auto coord = [axis](Vec3 v) noexcept {
            return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
        };
        const std::size_t mid = begin + count / 2;
        std::nth_element(order_.begin() + static_cast<std::ptrdiff_t>(begin),
                         order_.begin() + static_cast<std::ptrdiff_t>(mid),
                         order_.begin() + static_cast<std::ptrdiff_t>(end),
                         [&](std::uint32_t ia, std::uint32_t ib) {
                             return coord(tris_[ia].centroid) < coord(tris_[ib].centroid);
                         });
        const std::uint32_t left = build_node(begin, mid);
        const std::uint32_t right = build_node(mid, end);
        nodes_[node_idx].left = left;
        nodes_[node_idx].right = right;
        return node_idx;
    }
};

struct CompiledMeshCollider {
    TriangleBvh bvh{};
    double restitution{0.5};
    double friction{0.1};
    bool single_sided{false};
};

void validate_mesh_basic(const Mesh& mesh, const char* context) {
    if (mesh.indices.empty() || mesh.indices.size() % 3 != 0) {
        fail(context);
    }
    if (mesh.indices.size() / 3 > kMaxMeshTriangles) {
        fail("mesh triangle count exceeds kMaxMeshTriangles");
    }
    for (const auto& v : mesh.vertices) {
        if (!is_finite(v.position) || !is_finite(v.normal) ||
            !is_finite(v.uv.x) || !is_finite(v.uv.y)) {
            fail("mesh contains non-finite vertex attributes");
        }
    }
    for (const auto idx : mesh.indices) {
        if (idx >= mesh.vertices.size()) {
            fail("mesh index out of range");
        }
    }
}

void validate_colliders(
    const std::vector<PlaneCollider>& planes,
    const std::vector<BoxCollider>& boxes,
    const std::vector<SphereCollider>& spheres,
    const std::vector<MeshCollider>& meshes) {
    for (const auto& p : planes) {
        (void)require_unit(p.normal, "invalid plane collider normal");
        if (!is_finite(p.point) || !unit_interval(p.restitution) || !unit_interval(p.friction)) {
            fail("invalid plane collider parameters");
        }
    }
    for (const auto& b : boxes) {
        if (!is_finite(b.min) || !is_finite(b.max) ||
            !(b.max.x > b.min.x && b.max.y > b.min.y && b.max.z > b.min.z) ||
            !unit_interval(b.restitution) || !unit_interval(b.friction)) {
            fail("invalid box collider bounds or material");
        }
    }
    for (const auto& s : spheres) {
        if (!is_finite(s.center) || !is_finite(s.radius) || s.radius <= 0.0 ||
            !unit_interval(s.restitution) || !unit_interval(s.friction)) {
            fail("invalid sphere collider parameters");
        }
    }
    for (const auto& m : meshes) {
        validate_mesh_basic(m.mesh, "invalid mesh collider");
        if (!unit_interval(m.restitution) || !unit_interval(m.friction)) {
            fail("invalid mesh collider material");
        }
    }
}

void bounce_velocity(Vec3& vel, Vec3 normal, double restitution, double friction) noexcept {
    const double vn = dot(vel, normal);
    if (vn < 0.0) {
        const Vec3 v_n = normal * vn;
        const Vec3 v_t = vel - v_n;
        vel = v_t * (1.0 - std::clamp(friction, 0.0, 1.0)) - v_n * std::clamp(restitution, 0.0, 1.0);
    }
}

std::size_t resolve_colliders(
    Vec3& pos,
    Vec3& vel,
    Vec3 prev_pos,
    double radius,
    const std::vector<PlaneCollider>& planes,
    const std::vector<BoxCollider>& boxes,
    const std::vector<SphereCollider>& spheres,
    const std::vector<CompiledMeshCollider>& meshes,
    bool update_velocity) {
    std::size_t hits = 0;

    for (const auto& pl : planes) {
        const Vec3 n = safe_normalize(pl.normal);
        const double d = dot(pos - pl.point, n);
        if (d < radius) {
            pos = pos + n * (radius - d);
            if (update_velocity) {
                bounce_velocity(vel, n, pl.restitution, pl.friction);
            }
            ++hits;
        }
    }

    for (const auto& box : boxes) {
        if (box.inside_container) {
            const double lx = std::min(box.min.x + radius, 0.5 * (box.min.x + box.max.x));
            const double hx = std::max(box.max.x - radius, 0.5 * (box.min.x + box.max.x));
            const double ly = std::min(box.min.y + radius, 0.5 * (box.min.y + box.max.y));
            const double hy = std::max(box.max.y - radius, 0.5 * (box.min.y + box.max.y));
            const double lz = std::min(box.min.z + radius, 0.5 * (box.min.z + box.max.z));
            const double hz = std::max(box.max.z - radius, 0.5 * (box.min.z + box.max.z));
            auto check_axis = [&](double& coord, double lo, double hi, Vec3 n_lo, Vec3 n_hi) {
                if (coord < lo) {
                    coord = lo;
                    if (update_velocity) bounce_velocity(vel, n_lo, box.restitution, box.friction);
                    ++hits;
                } else if (coord > hi) {
                    coord = hi;
                    if (update_velocity) bounce_velocity(vel, n_hi, box.restitution, box.friction);
                    ++hits;
                }
            };
            check_axis(pos.x, lx, hx, {1, 0, 0}, {-1, 0, 0});
            check_axis(pos.y, ly, hy, {0, 1, 0}, {0, -1, 0});
            check_axis(pos.z, lz, hz, {0, 0, 1}, {0, 0, -1});
        } else {
            const Vec3 clamped{
                std::clamp(pos.x, box.min.x, box.max.x),
                std::clamp(pos.y, box.min.y, box.max.y),
                std::clamp(pos.z, box.min.z, box.max.z)
            };
            const Vec3 delta = pos - clamped;
            const double d2 = length_sq(delta);
            if (d2 == 0.0) {
                // Inside obstacle: push out through nearest face.
                const double dx0 = pos.x - box.min.x;
                const double dx1 = box.max.x - pos.x;
                const double dy0 = pos.y - box.min.y;
                const double dy1 = box.max.y - pos.y;
                const double dz0 = pos.z - box.min.z;
                const double dz1 = box.max.z - pos.z;
                double best = dx0;
                Vec3 n{-1, 0, 0};
                double push = dx0 + radius;
                if (dx1 < best) { best = dx1; n = {1, 0, 0}; push = dx1 + radius; }
                if (dy0 < best) { best = dy0; n = {0, -1, 0}; push = dy0 + radius; }
                if (dy1 < best) { best = dy1; n = {0, 1, 0}; push = dy1 + radius; }
                if (dz0 < best) { best = dz0; n = {0, 0, -1}; push = dz0 + radius; }
                if (dz1 < best) { n = {0, 0, 1}; push = dz1 + radius; }
                pos = pos + n * push;
                if (update_velocity) bounce_velocity(vel, n, box.restitution, box.friction);
                ++hits;
            } else if (d2 < radius * radius) {
                const double d = std::sqrt(d2);
                const Vec3 n = delta * (1.0 / d);
                pos = clamped + n * radius;
                if (update_velocity) bounce_velocity(vel, n, box.restitution, box.friction);
                ++hits;
            }
        }
    }

    for (const auto& sp : spheres) {
        const Vec3 delta = pos - sp.center;
        const double d = length(delta);
        if (sp.inside_container) {
            const double max_r = std::max(0.0, sp.radius - radius);
            if (d > max_r) {
                const Vec3 n = (d > 1e-12) ? (delta * (-1.0 / d)) : Vec3{0.0, -1.0, 0.0};
                pos = sp.center - n * max_r;
                if (update_velocity) bounce_velocity(vel, n, sp.restitution, sp.friction);
                ++hits;
            }
        } else {
            const double min_r = sp.radius + radius;
            if (d < min_r) {
                const Vec3 n = (d > 1e-12) ? (delta * (1.0 / d)) : Vec3{0.0, 1.0, 0.0};
                pos = sp.center + n * min_r;
                if (update_velocity) bounce_velocity(vel, n, sp.restitution, sp.friction);
                ++hits;
            }
        }
    }

    for (const auto& mc : meshes) {
        if (mc.bvh.empty()) continue;
        const Vec3 sweep_min{
            std::min(prev_pos.x, pos.x) - radius,
            std::min(prev_pos.y, pos.y) - radius,
            std::min(prev_pos.z, pos.z) - radius
        };
        const Vec3 sweep_max{
            std::max(prev_pos.x, pos.x) + radius,
            std::max(prev_pos.y, pos.y) + radius,
            std::max(prev_pos.z, pos.z) + radius
        };
        bool hit_mesh = false;
        double best_pen = 0.0;
        Vec3 best_pos = pos;
        Vec3 best_n{0.0, 1.0, 0.0};

        mc.bvh.query_aabb(sweep_min, sweep_max, [&](std::uint32_t, const TriData& t) {
            const ClosestTriResult cp = closest_point_on_triangle(pos, t.a, t.b, t.c);
            const double d = std::sqrt(cp.dist_sq);
            const double prev_side = dot(prev_pos - t.a, t.face_normal);
            const double cur_side = dot(pos - t.a, t.face_normal);
            // Detect tunneling across triangle plane between prev_pos and pos.
            const bool crossed = (prev_side >= -1e-9 && cur_side < 0.0) ||
                                 (!mc.single_sided && prev_side <= 1e-9 && cur_side > 0.0);
            if (d < radius || crossed) {
                Vec3 n{};
                if (mc.single_sided) {
                    n = (d > 1e-12 && dot(pos - cp.point, t.face_normal) >= 0.0)
                            ? ((pos - cp.point) * (1.0 / d))
                            : t.face_normal;
                } else if (crossed) {
                    n = (prev_side >= 0.0) ? t.face_normal : (t.face_normal * -1.0);
                } else if (d > 1e-12) {
                    n = (pos - cp.point) * (1.0 / d);
                    if (dot(pos - cp.point, prev_pos - cp.point) < 0.0) {
                        n = (prev_side >= 0.0) ? t.face_normal : (t.face_normal * -1.0);
                    }
                } else {
                    n = (prev_side >= 0.0) ? t.face_normal : (t.face_normal * -1.0);
                }
                const double signed_dist = dot(pos - cp.point, n);
                const double pen = radius - signed_dist;
                if (pen > best_pen) {
                    best_pen = pen;
                    best_pos = cp.point + n * radius;
                    best_n = n;
                    hit_mesh = true;
                }
            }
        });

        if (hit_mesh) {
            pos = best_pos;
            if (update_velocity) {
                bounce_velocity(vel, best_n, mc.restitution, mc.friction);
            }
            ++hits;
        }
    }

    return hits;
}

double max_collider_penetration(
    Vec3 pos,
    double radius,
    const std::vector<PlaneCollider>& planes,
    const std::vector<BoxCollider>& boxes,
    const std::vector<SphereCollider>& spheres,
    const std::vector<CompiledMeshCollider>& meshes) {
    double max_pen = 0.0;
    for (const auto& pl : planes) {
        const Vec3 n = safe_normalize(pl.normal);
        const double d = dot(pos - pl.point, n);
        max_pen = std::max(max_pen, radius - d);
    }
    for (const auto& box : boxes) {
        if (box.inside_container) {
            max_pen = std::max(max_pen, (box.min.x + radius) - pos.x);
            max_pen = std::max(max_pen, pos.x - (box.max.x - radius));
            max_pen = std::max(max_pen, (box.min.y + radius) - pos.y);
            max_pen = std::max(max_pen, pos.y - (box.max.y - radius));
            max_pen = std::max(max_pen, (box.min.z + radius) - pos.z);
            max_pen = std::max(max_pen, pos.z - (box.max.z - radius));
        } else {
            const Vec3 clamped{
                std::clamp(pos.x, box.min.x, box.max.x),
                std::clamp(pos.y, box.min.y, box.max.y),
                std::clamp(pos.z, box.min.z, box.max.z)
            };
            const double d = length(pos - clamped);
            if (d == 0.0) {
                const double dx = std::min(pos.x - box.min.x, box.max.x - pos.x);
                const double dy = std::min(pos.y - box.min.y, box.max.y - pos.y);
                const double dz = std::min(pos.z - box.min.z, box.max.z - pos.z);
                max_pen = std::max(max_pen, std::min({dx, dy, dz}) + radius);
            } else {
                max_pen = std::max(max_pen, radius - d);
            }
        }
    }
    for (const auto& sp : spheres) {
        const double d = length(pos - sp.center);
        if (sp.inside_container) {
            max_pen = std::max(max_pen, d - std::max(0.0, sp.radius - radius));
        } else {
            max_pen = std::max(max_pen, (sp.radius + radius) - d);
        }
    }
    for (const auto& mc : meshes) {
        if (mc.bvh.empty()) continue;
        const Vec3 qmin{pos.x - radius, pos.y - radius, pos.z - radius};
        const Vec3 qmax{pos.x + radius, pos.y + radius, pos.z + radius};
        mc.bvh.query_aabb(qmin, qmax, [&](std::uint32_t, const TriData& t) {
            const ClosestTriResult cp = closest_point_on_triangle(pos, t.a, t.b, t.c);
            const double d = std::sqrt(cp.dist_sq);
            max_pen = std::max(max_pen, radius - d);
        });
    }
    return max_pen;
}

// -----------------------------------------------------------------------------
// Spatial Hash Grid (O(N) linked-list buckets with exact cell match)
// -----------------------------------------------------------------------------

class SpatialHash {
public:
    void build(std::span<const Vec3> positions, double cell_size) {
        if (!(cell_size > 0.0) || !is_finite(cell_size)) {
            fail("spatial hash cell_size must be positive and finite");
        }
        cell_size_ = cell_size;
        inv_cell_ = 1.0 / cell_size;
        const std::size_t n = positions.size();
        cells_.resize(n);
        next_.assign(n, -1);

        std::size_t table_size = 64;
        while (table_size < n * 2 + 16) {
            table_size <<= 1;
        }
        mask_ = table_size - 1;
        head_.assign(table_size, -1);

        for (std::size_t i = 0; i < n; ++i) {
            const Vec3 p = positions[i];
            if (!is_finite(p)) {
                fail("spatial hash received non-finite position");
            }
            const double sx = std::floor(p.x * inv_cell_);
            const double sy = std::floor(p.y * inv_cell_);
            const double sz = std::floor(p.z * inv_cell_);
            if (std::abs(sx) > 1e9 || std::abs(sy) > 1e9 || std::abs(sz) > 1e9) {
                fail("particle position out of spatial hash grid range");
            }
            cells_[i] = {static_cast<std::int32_t>(sx),
                         static_cast<std::int32_t>(sy),
                         static_cast<std::int32_t>(sz)};
        }
        // Insert in reverse index order so bucket traversal visits ascending indices.
        for (std::size_t k = n; k > 0; --k) {
            const std::size_t i = k - 1;
            const std::size_t b = hash_cell(cells_[i][0], cells_[i][1], cells_[i][2]);
            next_[i] = head_[b];
            head_[b] = static_cast<std::int32_t>(i);
        }
    }

    template <typename Fn>
    void query_box(Vec3 qmin, Vec3 qmax, Fn&& fn) const {
        if (cells_.empty()) {
            return;
        }
        const auto x0 = static_cast<std::int32_t>(std::floor(qmin.x * inv_cell_));
        const auto y0 = static_cast<std::int32_t>(std::floor(qmin.y * inv_cell_));
        const auto z0 = static_cast<std::int32_t>(std::floor(qmin.z * inv_cell_));
        const auto x1 = static_cast<std::int32_t>(std::floor(qmax.x * inv_cell_));
        const auto y1 = static_cast<std::int32_t>(std::floor(qmax.y * inv_cell_));
        const auto z1 = static_cast<std::int32_t>(std::floor(qmax.z * inv_cell_));

        for (std::int32_t cz = z0; cz <= z1; ++cz) {
            for (std::int32_t cy = y0; cy <= y1; ++cy) {
                for (std::int32_t cx = x0; cx <= x1; ++cx) {
                    const std::size_t b = hash_cell(cx, cy, cz);
                    for (std::int32_t j = head_[b]; j >= 0; j = next_[static_cast<std::size_t>(j)]) {
                        const auto& c = cells_[static_cast<std::size_t>(j)];
                        if (c[0] == cx && c[1] == cy && c[2] == cz) {
                            fn(static_cast<std::size_t>(j));
                        }
                    }
                }
            }
        }
    }

    template <typename Fn>
    void query_particle(std::size_t i, Fn&& fn) const {
        const auto& ci = cells_[i];
        for (std::int32_t dz = -1; dz <= 1; ++dz) {
            for (std::int32_t dy = -1; dy <= 1; ++dy) {
                for (std::int32_t dx = -1; dx <= 1; ++dx) {
                    const std::int32_t cx = ci[0] + dx;
                    const std::int32_t cy = ci[1] + dy;
                    const std::int32_t cz = ci[2] + dz;
                    const std::size_t b = hash_cell(cx, cy, cz);
                    for (std::int32_t j = head_[b]; j >= 0; j = next_[static_cast<std::size_t>(j)]) {
                        const auto& cj = cells_[static_cast<std::size_t>(j)];
                        if (cj[0] == cx && cj[1] == cy && cj[2] == cz) {
                            fn(static_cast<std::size_t>(j));
                        }
                    }
                }
            }
        }
    }

private:
    double cell_size_{0.1};
    double inv_cell_{10.0};
    std::size_t mask_{0};
    std::vector<std::array<std::int32_t, 3>> cells_{};
    std::vector<std::int32_t> head_{};
    std::vector<std::int32_t> next_{};

    std::size_t hash_cell(std::int32_t x, std::int32_t y, std::int32_t z) const noexcept {
        const std::uint64_t ux = static_cast<std::uint32_t>(x);
        const std::uint64_t uy = static_cast<std::uint32_t>(y);
        const std::uint64_t uz = static_cast<std::uint32_t>(z);
        const std::uint64_t h = (ux * 73856093ULL) ^ (uy * 19349663ULL) ^ (uz * 83492791ULL);
        return static_cast<std::size_t>(h) & mask_;
    }
};

// -----------------------------------------------------------------------------
// Watertight mesh analysis, plane clipping, ear-clipping capping, and Voronoi
// -----------------------------------------------------------------------------

using EdgeKey = std::pair<std::uint32_t, std::uint32_t>;

EdgeKey undirected_edge(std::uint32_t a, std::uint32_t b) noexcept {
    return (a < b) ? EdgeKey{a, b} : EdgeKey{b, a};
}

struct MeshTopologySummary {
    bool valid_indices{false};
    std::size_t boundary_edges{0};
    std::size_t nonmanifold_edges{0};
    std::size_t winding_conflicts{0};
    std::size_t degenerate_faces{0};
    std::size_t unused_vertices{0};
    double signed_volume{0.0};
    Bounds bounds{};
    bool watertight() const noexcept {
        return valid_indices && boundary_edges == 0 && nonmanifold_edges == 0 &&
               winding_conflicts == 0 && degenerate_faces == 0 && unused_vertices == 0 &&
               signed_volume > 0.0;
    }
};

MeshTopologySummary inspect_mesh_topology(const Mesh& m, double tolerance) {
    MeshTopologySummary res{};
    if (m.vertices.empty() || m.indices.empty() || m.indices.size() % 3 != 0 ||
        m.indices.size() / 3 > kMaxMeshTriangles) {
        return res;
    }
    for (const auto& v : m.vertices) {
        if (!is_finite(v.position)) {
            return res;
        }
    }
    for (const auto idx : m.indices) {
        if (idx >= m.vertices.size()) {
            return res;
        }
    }
    res.valid_indices = true;
    res.bounds = {m.vertices[0].position, m.vertices[0].position};
    for (const auto& v : m.vertices) {
        res.bounds.min = {
            std::min(res.bounds.min.x, v.position.x),
            std::min(res.bounds.min.y, v.position.y),
            std::min(res.bounds.min.z, v.position.z)
        };
        res.bounds.max = {
            std::max(res.bounds.max.x, v.position.x),
            std::max(res.bounds.max.y, v.position.y),
            std::max(res.bounds.max.z, v.position.z)
        };
    }

    struct EdgeUse {
        std::uint32_t first_from{0};
        std::uint32_t second_from{0};
        std::size_t count{0};
    };
    std::map<EdgeKey, EdgeUse> edges;
    std::vector<bool> used_vert(m.vertices.size(), false);
    const Vec3 origin = m.vertices[m.indices[0]].position;
    long double vol6 = 0.0L;

    for (std::size_t h = 0; h < m.indices.size(); h += 3) {
        const std::uint32_t i0 = m.indices[h + 0];
        const std::uint32_t i1 = m.indices[h + 1];
        const std::uint32_t i2 = m.indices[h + 2];
        if (i0 == i1 || i1 == i2 || i2 == i0) {
            ++res.degenerate_faces;
        }
        used_vert[i0] = used_vert[i1] = used_vert[i2] = true;
        const Vec3 a = m.vertices[i0].position;
        const Vec3 b = m.vertices[i1].position;
        const Vec3 c = m.vertices[i2].position;
        const Vec3 n = cross(b - a, c - a);
        const double max_edge = std::max({length(b - a), length(c - b), length(a - c)});
        if (length(n) <= tolerance * std::max(max_edge, 1e-12)) {
            ++res.degenerate_faces;
        }
        vol6 += static_cast<long double>(dot(a - origin, n));

        const std::array<std::uint32_t, 3> tri{i0, i1, i2};
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t u = tri[k];
            const std::uint32_t v = tri[(k + 1) % 3];
            auto& eu = edges[undirected_edge(u, v)];
            if (eu.count == 0) {
                eu.first_from = u;
            } else if (eu.count == 1) {
                eu.second_from = u;
            }
            ++eu.count;
        }
    }
    res.signed_volume = static_cast<double>(vol6 / 6.0L);

    for (const auto& [key, eu] : edges) {
        (void)key;
        if (eu.count == 1) {
            ++res.boundary_edges;
        } else if (eu.count > 2) {
            ++res.nonmanifold_edges;
        } else if (eu.first_from == eu.second_from) {
            ++res.winding_conflicts;
        }
    }
    for (bool u : used_vert) {
        if (!u) {
            ++res.unused_vertices;
        }
    }
    return res;
}

Mesh compact_mesh(const Mesh& in) {
    Mesh out;
    out.name = in.name;
    out.material = in.material;
    std::vector<std::uint32_t> remap(in.vertices.size(), std::numeric_limits<std::uint32_t>::max());
    for (std::uint32_t idx : in.indices) {
        if (remap[idx] == std::numeric_limits<std::uint32_t>::max()) {
            remap[idx] = static_cast<std::uint32_t>(out.vertices.size());
            out.vertices.push_back(in.vertices[idx]);
        }
        out.indices.push_back(remap[idx]);
    }
    return out;
}

Mesh weld_mesh_positions(const Mesh& in, double tol) {
    validate_mesh_basic(in, "invalid fracture mesh");
    using Cell = std::array<std::int64_t, 3>;
    std::map<Cell, std::vector<std::uint32_t>> grid;
    std::vector<std::uint32_t> remap(in.vertices.size());
    Mesh out;
    out.name = in.name;
    out.material = in.material;
    const double cell_t = std::max(tol, 1e-12);
    for (std::size_t i = 0; i < in.vertices.size(); ++i) {
        const Vec3 p = in.vertices[i].position;
        const Cell c{
            static_cast<std::int64_t>(std::floor(p.x / cell_t)),
            static_cast<std::int64_t>(std::floor(p.y / cell_t)),
            static_cast<std::int64_t>(std::floor(p.z / cell_t))
        };
        std::uint32_t found = std::numeric_limits<std::uint32_t>::max();
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    auto it = grid.find({c[0] + dx, c[1] + dy, c[2] + dz});
                    if (it == grid.end()) continue;
                    for (std::uint32_t cand : it->second) {
                        if (length(p - out.vertices[cand].position) <= tol) {
                            found = std::min(found, cand);
                        }
                    }
                }
            }
        }
        if (found == std::numeric_limits<std::uint32_t>::max()) {
            found = static_cast<std::uint32_t>(out.vertices.size());
            Vertex v = in.vertices[i];
            v.normal = {};
            v.tangent.reset();
            out.vertices.push_back(v);
            grid[c].push_back(found);
        }
        remap[i] = found;
    }
    for (std::size_t h = 0; h < in.indices.size(); h += 3) {
        const std::uint32_t a = remap[in.indices[h + 0]];
        const std::uint32_t b = remap[in.indices[h + 1]];
        const std::uint32_t c = remap[in.indices[h + 2]];
        if (a != b && b != c && c != a) {
            out.indices.push_back(a);
            out.indices.push_back(b);
            out.indices.push_back(c);
        }
    }
    return compact_mesh(out);
}

Mesh prepare_watertight_mesh(const Mesh& in, double tol) {
    const auto raw_top = inspect_mesh_topology(in, tol);
    if (raw_top.watertight()) {
        return in;
    }
    Mesh welded = weld_mesh_positions(in, tol);
    const auto w_top = inspect_mesh_topology(welded, tol);
    if (!w_top.watertight()) {
        fail("fracture requires a closed, outward-oriented, watertight mesh");
    }
    return welded;
}

double mesh_centroid_and_volume(const Mesh& mesh, Vec3& out_centroid) {
    if (mesh.vertices.empty() || mesh.indices.empty()) {
        out_centroid = {};
        return 0.0;
    }
    const Vec3 origin = mesh.vertices[mesh.indices[0]].position;
    long double vol6 = 0.0L;
    long double cx = 0.0L, cy = 0.0L, cz = 0.0L;
    for (std::size_t h = 0; h < mesh.indices.size(); h += 3) {
        const Vec3 a = mesh.vertices[mesh.indices[h + 0]].position - origin;
        const Vec3 b = mesh.vertices[mesh.indices[h + 1]].position - origin;
        const Vec3 c = mesh.vertices[mesh.indices[h + 2]].position - origin;
        const long double tet6 = static_cast<long double>(dot(a, cross(b, c)));
        vol6 += tet6;
        cx += tet6 * static_cast<long double>(a.x + b.x + c.x);
        cy += tet6 * static_cast<long double>(a.y + b.y + c.y);
        cz += tet6 * static_cast<long double>(a.z + b.z + c.z);
    }
    const double vol = static_cast<double>(vol6 / 6.0L);
    if (std::abs(vol6) > 1e-30L) {
        const long double inv = 1.0L / (4.0L * vol6);
        out_centroid = origin + Vec3{
            static_cast<double>(cx * inv),
            static_cast<double>(cy * inv),
            static_cast<double>(cz * inv)
        };
    } else {
        out_centroid = origin;
    }
    return vol;
}

struct Pt2 {
    double x{}, y{};
    Pt2 operator+(Pt2 b) const noexcept { return {x + b.x, y + b.y}; }
    Pt2 operator-(Pt2 b) const noexcept { return {x - b.x, y - b.y}; }
};

double cross2(Pt2 a, Pt2 b) noexcept {
    return a.x * b.y - a.y * b.x;
}

double point_in_poly_wind(Pt2 p, const std::vector<Pt2>& poly) noexcept {
    int wn = 0;
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Pt2 a = poly[i];
        const Pt2 b = poly[(i + 1) % n];
        if (a.y <= p.y) {
            if (b.y > p.y && cross2(b - a, p - a) > 0.0) ++wn;
        } else {
            if (b.y <= p.y && cross2(b - a, p - a) < 0.0) --wn;
        }
    }
    return static_cast<double>(wn);
}

bool point_in_tri2(Pt2 p, Pt2 a, Pt2 b, Pt2 c, double eps) noexcept {
    const double c1 = cross2(b - a, p - a);
    const double c2 = cross2(c - b, p - b);
    const double c3 = cross2(a - c, p - c);
    return c1 >= -eps && c2 >= -eps && c3 >= -eps;
}

void triangulate_cap_loops(
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& cap_edges,
    const std::vector<Vertex>& vertices,
    Vec3 plane_origin,
    Vec3 unit_n,
    std::vector<std::uint32_t>& out_indices,
    std::vector<std::size_t>* out_cap_tri_starts) {
    if (cap_edges.empty()) {
        return;
    }
    Vec3 e1{}, e2{};
    orthonormal_basis(unit_n, e1, e2);
    // Ensure (e1, e2, unit_n) is right-handed so positive 2D CCW area corresponds to +unit_n.
    if (dot(cross(e1, e2), unit_n) < 0.0) {
        e2 = e2 * -1.0;
    }
    auto to2d = [&](std::uint32_t vid) noexcept -> Pt2 {
        const Vec3 d = vertices[vid].position - plane_origin;
        return {dot(d, e1), dot(d, e2)};
    };

    // Build adjacency of remaining directed edges.
    std::map<std::uint32_t, std::vector<std::pair<std::uint32_t, bool>>> adj;
    std::size_t total_edges = cap_edges.size();
    for (const auto& [u, v] : cap_edges) {
        adj[u].push_back({v, false});
    }

    struct Loop2 {
        std::vector<std::uint32_t> verts;
        std::vector<Pt2> pts;
        double area{};
    };
    std::vector<Loop2> loops;

    for (auto& [start_u, out_list] : adj) {
        for (std::size_t ei = 0; ei < out_list.size(); ++ei) {
            if (out_list[ei].second) continue;
            out_list[ei].second = true;
            std::vector<std::uint32_t> loop;
            loop.push_back(start_u);
            std::uint32_t prev = start_u;
            std::uint32_t curr = out_list[ei].first;
            std::size_t guard = 0;
            while (curr != start_u && guard <= total_edges + 2) {
                ++guard;
                loop.push_back(curr);
                auto it = adj.find(curr);
                if (it == adj.end()) {
                    fail("fracture cap boundary is not closed");
                }
                auto& cand = it->second;
                std::size_t pick = cand.size();
                if (cand.size() == 1 && !cand[0].second) {
                    pick = 0;
                } else {
                    // Pinch vertex: pick outgoing edge making sharpest interior left turn.
                    const Pt2 d_in = to2d(curr) - to2d(prev);
                    const double in_ang = std::atan2(d_in.y, d_in.x);
                    double best_turn = 1e9;
                    for (std::size_t k = 0; k < cand.size(); ++k) {
                        if (cand[k].second) continue;
                        const Pt2 d_out = to2d(cand[k].first) - to2d(curr);
                        double turn = std::atan2(d_out.y, d_out.x) - (in_ang + kPi);
                        while (turn <= 0.0) turn += 2.0 * kPi;
                        while (turn > 2.0 * kPi) turn -= 2.0 * kPi;
                        if (turn < best_turn) {
                            best_turn = turn;
                            pick = k;
                        }
                    }
                }
                if (pick >= cand.size()) {
                    fail("fracture cap boundary trace stalled");
                }
                cand[pick].second = true;
                prev = curr;
                curr = cand[pick].first;
            }
            if (curr != start_u || loop.size() < 3) {
                fail("fracture cap formed invalid loop");
            }
            Loop2 lp;
            lp.verts = std::move(loop);
            lp.pts.reserve(lp.verts.size());
            for (auto vid : lp.verts) {
                lp.pts.push_back(to2d(vid));
            }
            double area2 = 0.0;
            for (std::size_t k = 0; k < lp.pts.size(); ++k) {
                const Pt2 a = lp.pts[k];
                const Pt2 b = lp.pts[(k + 1) % lp.pts.size()];
                area2 += cross2(a, b);
            }
            lp.area = 0.5 * area2;
            if (std::abs(lp.area) > 1e-18) {
                loops.push_back(std::move(lp));
            }
        }
    }

    // Separate outer CCW loops (area > 0) and inner CW holes (area < 0).
    std::vector<Loop2> outers;
    std::vector<Loop2> holes;
    for (auto& lp : loops) {
        if (lp.area > 0.0) outers.push_back(std::move(lp));
        else holes.push_back(std::move(lp));
    }

    // Sort holes descending by max X so rightmost holes bridge cleanly first.
    auto max_x = [](const Loop2& lp) {
        double mx = -1e300;
        for (const auto& p : lp.pts) mx = std::max(mx, p.x);
        return mx;
    };
    std::sort(holes.begin(), holes.end(), [&](const Loop2& a, const Loop2& b) {
        return max_x(a) > max_x(b);
    });

    for (const auto& hole : holes) {
        std::size_t hole_v = 0;
        for (std::size_t i = 1; i < hole.pts.size(); ++i) {
            if (hole.pts[i].x > hole.pts[hole_v].x ||
                (hole.pts[i].x == hole.pts[hole_v].x && hole.pts[i].y > hole.pts[hole_v].y)) {
                hole_v = i;
            }
        }
        const Pt2 M = hole.pts[hole_v];
        // Find enclosing outer loop (smallest positive area outer containing M).
        std::size_t best_outer = outers.size();
        double best_outer_area = 1e300;
        for (std::size_t oi = 0; oi < outers.size(); ++oi) {
            if (outers[oi].area < best_outer_area && point_in_poly_wind(M, outers[oi].pts) != 0.0) {
                best_outer_area = outers[oi].area;
                best_outer = oi;
            }
        }
        if (best_outer >= outers.size()) {
            continue;
        }
        auto& outer = outers[best_outer];
        // Cast +X ray from M to find closest intersection with outer edges.
        double best_t = 1e300;
        std::size_t hit_edge = 0;
        Pt2 I = M;
        const std::size_t on = outer.pts.size();
        for (std::size_t i = 0; i < on; ++i) {
            const Pt2 A = outer.pts[i];
            const Pt2 B = outer.pts[(i + 1) % on];
            if ((A.y <= M.y && B.y > M.y) || (B.y <= M.y && A.y > M.y)) {
                const double s = (M.y - A.y) / (B.y - A.y);
                const double ix = A.x + s * (B.x - A.x);
                if (ix >= M.x - 1e-12 && ix - M.x < best_t) {
                    best_t = ix - M.x;
                    hit_edge = i;
                    I = {ix, M.y};
                }
            }
        }
        const Pt2 A = outer.pts[hit_edge];
        const Pt2 B = outer.pts[(hit_edge + 1) % on];
        std::size_t P_idx = (A.x >= B.x) ? hit_edge : ((hit_edge + 1) % on);
        const Pt2 P_cand = outer.pts[P_idx];
        double best_cos = -2.0;
        std::size_t reflex_pick = P_idx;
        for (std::size_t i = 0; i < on; ++i) {
            const Pt2 R = outer.pts[i];
            if (R.x < M.x - 1e-12) continue;
            if (i != P_idx && point_in_tri2(R, M, I, P_cand, 1e-12)) {
                const Pt2 d = R - M;
                const double len = std::hypot(d.x, d.y);
                if (len > 1e-15) {
                    const double c = d.x / len;
                    if (c > best_cos) {
                        best_cos = c;
                        reflex_pick = i;
                    }
                }
            }
        }
        P_idx = reflex_pick;
        // Splice hole into outer at P_idx <-> hole_v.
        std::vector<std::uint32_t> merged_v;
        std::vector<Pt2> merged_p;
        const std::size_t hn = hole.verts.size();
        merged_v.reserve(on + hn + 2);
        merged_p.reserve(on + hn + 2);
        for (std::size_t i = 0; i <= P_idx; ++i) {
            merged_v.push_back(outer.verts[i]);
            merged_p.push_back(outer.pts[i]);
        }
        for (std::size_t k = 0; k <= hn; ++k) {
            const std::size_t idx = (hole_v + k) % hn;
            merged_v.push_back(hole.verts[idx]);
            merged_p.push_back(hole.pts[idx]);
        }
        for (std::size_t i = P_idx; i < on; ++i) {
            merged_v.push_back(outer.verts[i]);
            merged_p.push_back(outer.pts[i]);
        }
        outer.verts = std::move(merged_v);
        outer.pts = std::move(merged_p);
    }

    // Ear-clip each outer simple polygon.
    for (const auto& poly : outers) {
        std::vector<std::size_t> ring(poly.verts.size());
        std::iota(ring.begin(), ring.end(), 0);
        double scale = 1.0;
        if (!poly.pts.empty()) {
            double xmin = poly.pts[0].x, xmax = xmin, ymin = poly.pts[0].y, ymax = ymin;
            for (const auto& p : poly.pts) {
                xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
                ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
            }
            scale = std::max({1e-6, xmax - xmin, ymax - ymin});
        }
        const double area_eps = 1e-13 * scale * scale;
        const double pt_eps = 1e-12 * scale * scale;

        auto emit_tri = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
            if (a != b && b != c && c != a) {
                if (out_cap_tri_starts) {
                    out_cap_tri_starts->push_back(out_indices.size());
                }
                out_indices.push_back(a);
                out_indices.push_back(b);
                out_indices.push_back(c);
            }
        };

        std::size_t guard = 0;
        const std::size_t max_steps = ring.size() * ring.size() + 16;
        while (ring.size() > 3 && guard++ < max_steps) {
            bool clipped = false;
            for (const double threshold : {area_eps, 0.0}) {
                std::size_t best_ear = ring.size();
                double best_q = -1.0;
                for (std::size_t i = 0; i < ring.size(); ++i) {
                    const std::size_t prev_i = (i + ring.size() - 1) % ring.size();
                    const std::size_t next_i = (i + 1) % ring.size();
                    const std::size_t ia = ring[prev_i];
                    const std::size_t ib = ring[i];
                    const std::size_t ic = ring[next_i];
                    const Pt2 A = poly.pts[ia];
                    const Pt2 B = poly.pts[ib];
                    const Pt2 C = poly.pts[ic];
                    const double area2 = cross2(B - A, C - B);
                    if (area2 <= threshold) {
                        continue;
                    }
                    bool contains = false;
                    for (std::size_t k = 0; k < ring.size(); ++k) {
                        if (k == prev_i || k == i || k == next_i) continue;
                        const std::size_t id = ring[k];
                        if (poly.verts[id] == poly.verts[ia] ||
                            poly.verts[id] == poly.verts[ib] ||
                            poly.verts[id] == poly.verts[ic]) {
                            continue;
                        }
                        if (point_in_tri2(poly.pts[id], A, B, C, pt_eps)) {
                            contains = true;
                            break;
                        }
                    }
                    if (!contains) {
                        const Pt2 ab = B - A, bc = C - B, ca = A - C;
                        const double den = ab.x * ab.x + ab.y * ab.y +
                                           bc.x * bc.x + bc.y * bc.y +
                                           ca.x * ca.x + ca.y * ca.y + 1e-30;
                        const double q = area2 / den;
                        if (q > best_q) {
                            best_q = q;
                            best_ear = i;
                        }
                    }
                }
                if (best_ear < ring.size()) {
                    const std::size_t prev_i = (best_ear + ring.size() - 1) % ring.size();
                    const std::size_t next_i = (best_ear + 1) % ring.size();
                    emit_tri(poly.verts[ring[prev_i]], poly.verts[ring[best_ear]], poly.verts[ring[next_i]]);
                    ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(best_ear));
                    clipped = true;
                    break;
                }
            }
            if (!clipped) {
                // Fallback for nearly-collinear numerical corners: clip largest positive ear.
                std::size_t best_i = 0;
                double best_a = -1.0;
                for (std::size_t i = 0; i < ring.size(); ++i) {
                    const std::size_t prev_i = (i + ring.size() - 1) % ring.size();
                    const std::size_t next_i = (i + 1) % ring.size();
                    const double a2 = cross2(poly.pts[ring[i]] - poly.pts[ring[prev_i]],
                                             poly.pts[ring[next_i]] - poly.pts[ring[i]]);
                    if (a2 > best_a) {
                        best_a = a2;
                        best_i = i;
                    }
                }
                const std::size_t prev_i = (best_i + ring.size() - 1) % ring.size();
                const std::size_t next_i = (best_i + 1) % ring.size();
                emit_tri(poly.verts[ring[prev_i]], poly.verts[ring[best_i]], poly.verts[ring[next_i]]);
                ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(best_i));
            }
        }
        if (ring.size() == 3) {
            emit_tri(poly.verts[ring[0]], poly.verts[ring[1]], poly.verts[ring[2]]);
        }
    }
}

struct ClipResult {
    Mesh mesh{};
    std::vector<std::uint32_t> cut_cap_tri_indices{}; // indices into mesh.indices (multiple of 3)
};

// Clips a closed watertight mesh to the negative half-space dot(x - origin, n) <= 0.
ClipResult clip_halfspace(
    const Mesh& welded_mesh,
    Vec3 plane_origin,
    Vec3 unit_n,
    double snap_tol,
    const std::vector<bool>* input_is_cap = nullptr,
    std::vector<bool>* output_is_cap = nullptr) {
    ClipResult result;
    result.mesh.name = welded_mesh.name;
    result.mesh.material = welded_mesh.material;
    if (welded_mesh.indices.empty()) {
        return result;
    }

    const std::size_t nverts = welded_mesh.vertices.size();
    std::vector<double> sd(nverts, 0.0);
    bool any_neg = false;
    bool any_pos = false;
    for (std::size_t i = 0; i < nverts; ++i) {
        double d = dot(welded_mesh.vertices[i].position - plane_origin, unit_n);
        if (std::abs(d) <= snap_tol) {
            d = 0.0;
        }
        sd[i] = d;
        if (d < 0.0) any_neg = true;
        if (d > 0.0) any_pos = true;
    }

    if (!any_neg && any_pos) {
        return result; // Entirely on positive side (or grazing outward).
    }
    if (!any_pos && any_neg) {
        result.mesh = welded_mesh;
        if (output_is_cap) {
            if (input_is_cap) {
                *output_is_cap = *input_is_cap;
            } else {
                output_is_cap->assign(welded_mesh.indices.size() / 3, false);
            }
        }
        return result; // Entirely on negative side.
    }

    Mesh work;
    work.name = welded_mesh.name;
    work.material = welded_mesh.material;
    work.vertices = welded_mesh.vertices;
    std::vector<bool> on_plane(nverts, false);
    for (std::size_t i = 0; i < nverts; ++i) {
        on_plane[i] = (sd[i] == 0.0);
    }

    std::map<EdgeKey, std::uint32_t> cut_cache;
    auto get_cut_vertex = [&](std::uint32_t u, std::uint32_t v) -> std::uint32_t {
        const EdgeKey key = undirected_edge(u, v);
        auto it = cut_cache.find(key);
        if (it != cut_cache.end()) {
            return it->second;
        }
        const std::uint32_t lo = key.first;
        const std::uint32_t hi = key.second;
        const double t = (-sd[lo]) / (sd[hi] - sd[lo]);
        const Vertex& va = welded_mesh.vertices[lo];
        const Vertex& vb = welded_mesh.vertices[hi];
        Vertex vn{};
        vn.position = va.position + (vb.position - va.position) * t;
        vn.uv = {va.uv.x + (vb.uv.x - va.uv.x) * t, va.uv.y + (vb.uv.y - va.uv.y) * t};
        const auto id = static_cast<std::uint32_t>(work.vertices.size());
        work.vertices.push_back(vn);
        on_plane.push_back(true);
        cut_cache.emplace(key, id);
        return id;
    };

    std::vector<bool> kept_is_cap;
    const std::size_t ntri = welded_mesh.indices.size() / 3;
    for (std::size_t f = 0; f < ntri; ++f) {
        const std::array<std::uint32_t, 3> tri{
            welded_mesh.indices[3 * f + 0],
            welded_mesh.indices[3 * f + 1],
            welded_mesh.indices[3 * f + 2]
        };
        const bool was_cap = (input_is_cap && f < input_is_cap->size()) ? (*input_is_cap)[f] : false;
        const double s0 = sd[tri[0]], s1 = sd[tri[1]], s2 = sd[tri[2]];
        if (s0 > 0.0 && s1 > 0.0 && s2 > 0.0) {
            continue;
        }
        if (s0 == 0.0 && s1 == 0.0 && s2 == 0.0) {
            const Vec3 fn = cross(
                welded_mesh.vertices[tri[1]].position - welded_mesh.vertices[tri[0]].position,
                welded_mesh.vertices[tri[2]].position - welded_mesh.vertices[tri[0]].position);
            if (dot(fn, unit_n) > 0.0) {
                work.indices.insert(work.indices.end(), tri.begin(), tri.end());
                kept_is_cap.push_back(was_cap);
            }
            continue;
        }
        if (s0 <= 0.0 && s1 <= 0.0 && s2 <= 0.0) {
            work.indices.insert(work.indices.end(), tri.begin(), tri.end());
            kept_is_cap.push_back(was_cap);
            continue;
        }
        if (s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0) {
            continue; // Strictly >= 0 with at least one > 0.
        }

        std::array<std::uint32_t, 4> poly{};
        std::size_t pcount = 0;
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t u = tri[k];
            const std::uint32_t v = tri[(k + 1) % 3];
            if (sd[u] <= 0.0) {
                poly[pcount++] = u;
            }
            if ((sd[u] < 0.0 && sd[v] > 0.0) || (sd[u] > 0.0 && sd[v] < 0.0)) {
                poly[pcount++] = get_cut_vertex(u, v);
            }
        }
        if (pcount >= 3) {
            for (std::size_t k = 1; k + 1 < pcount; ++k) {
                work.indices.push_back(poly[0]);
                work.indices.push_back(poly[k]);
                work.indices.push_back(poly[k + 1]);
                kept_is_cap.push_back(was_cap);
            }
        }
    }

    if (work.indices.empty()) {
        return result;
    }

    // Collect directed wall edges on the cut plane and cancel opposing pairs.
    std::map<std::pair<std::uint32_t, std::uint32_t>, int> dir_counts;
    for (std::size_t h = 0; h < work.indices.size(); h += 3) {
        const std::array<std::uint32_t, 3> t{work.indices[h], work.indices[h + 1], work.indices[h + 2]};
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t u = t[k];
            const std::uint32_t v = t[(k + 1) % 3];
            if (on_plane[u] && on_plane[v]) {
                auto rev_it = dir_counts.find({v, u});
                if (rev_it != dir_counts.end() && rev_it->second > 0) {
                    --rev_it->second;
                } else {
                    ++dir_counts[{u, v}];
                }
            }
        }
    }

    std::vector<std::pair<std::uint32_t, std::uint32_t>> cap_edges;
    for (const auto& [edge_uv, count] : dir_counts) {
        for (int c = 0; c < count; ++c) {
            // Invert wall halfedge u->v to v->u so cap winds outward along +unit_n.
            cap_edges.emplace_back(edge_uv.second, edge_uv.first);
        }
    }

    std::vector<std::size_t> cap_tri_starts;
    triangulate_cap_loops(cap_edges, work.vertices, plane_origin, unit_n, work.indices, &cap_tri_starts);
    for (std::size_t k = 0; k < cap_tri_starts.size(); ++k) {
        kept_is_cap.push_back(true);
    }

    result.mesh = compact_mesh(work);
    if (output_is_cap) {
        *output_is_cap = std::move(kept_is_cap);
    }
    return result;
}

double triangle_altitude(Vec3 a, Vec3 b, Vec3 c) noexcept {
    const double e0 = length(b - a);
    const double e1 = length(c - b);
    const double e2 = length(a - c);
    const double max_e = std::max({e0, e1, e2});
    if (max_e <= 1e-24) {
        return 0.0;
    }
    return length(cross(b - a, c - a)) / max_e;
}

// Merges coplanar triangle patches into simplified polygons (removing redundant
// collinear subdivision vertices on crease lines) and re-triangulates cleanly.
void simplify_coplanar_patches(
    Mesh& mesh,
    std::vector<bool>* face_is_cap,
    double plane_tol) {
    if (mesh.indices.empty() || mesh.indices.size() % 3 != 0) {
        return;
    }
    const auto top0 = inspect_mesh_topology(mesh, 1e-18);
    if (!top0.valid_indices || top0.boundary_edges != 0 || top0.nonmanifold_edges != 0 ||
        top0.winding_conflicts != 0 || !(top0.signed_volume > 0.0)) {
        return;
    }

    const std::size_t ntri = mesh.indices.size() / 3;
    const std::size_t nverts = mesh.vertices.size();

    // Build directed halfedge twin map.
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> dir_map;
    for (std::size_t f = 0; f < ntri; ++f) {
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t u = mesh.indices[3 * f + k];
            const std::uint32_t v = mesh.indices[3 * f + (k + 1) % 3];
            dir_map[{u, v}] = static_cast<std::uint32_t>(3 * f + k);
        }
    }
    std::vector<std::uint32_t> twin(3 * ntri, std::numeric_limits<std::uint32_t>::max());
    for (std::size_t h = 0; h < 3 * ntri; ++h) {
        const std::size_t f = h / 3;
        const int k = static_cast<int>(h % 3);
        const std::uint32_t u = mesh.indices[3 * f + k];
        const std::uint32_t v = mesh.indices[3 * f + (k + 1) % 3];
        auto it = dir_map.find({v, u});
        if (it == dir_map.end()) {
            return;
        }
        twin[h] = it->second;
    }

    std::vector<Vec3> f_norm(ntri);
    std::vector<double> f_area2(ntri, 0.0);
    for (std::size_t f = 0; f < ntri; ++f) {
        const Vec3 a = mesh.vertices[mesh.indices[3 * f + 0]].position;
        const Vec3 b = mesh.vertices[mesh.indices[3 * f + 1]].position;
        const Vec3 c = mesh.vertices[mesh.indices[3 * f + 2]].position;
        const Vec3 cr = cross(b - a, c - a);
        const double l = length(cr);
        f_area2[f] = l;
        f_norm[f] = (l > 1e-18) ? (cr * (1.0 / l)) : Vec3{};
    }

    std::vector<std::size_t> order(ntri);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return f_area2[a] > f_area2[b];
    });

    const double dist_tol = std::max(plane_tol, 1e-9);
    constexpr std::size_t kUnassigned = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> patch_id(ntri, kUnassigned);
    std::vector<Vec3> patch_origin;
    std::vector<Vec3> patch_normal;
    std::vector<bool> patch_cap;

    auto is_cap = [&](std::size_t f) noexcept {
        return (face_is_cap && f < face_is_cap->size()) ? (*face_is_cap)[f] : false;
    };

    auto fits_plane = [&](std::size_t f, Vec3 p_ref, Vec3 n_ref) noexcept {
        for (int k = 0; k < 3; ++k) {
            const Vec3 p = mesh.vertices[mesh.indices[3 * f + k]].position;
            if (std::abs(dot(p - p_ref, n_ref)) > dist_tol) {
                return false;
            }
        }
        return true;
    };

    for (std::size_t seed_f : order) {
        if (patch_id[seed_f] != kUnassigned || f_area2[seed_f] <= 1e-18) {
            continue;
        }
        const std::size_t pid = patch_origin.size();
        const Vec3 p_ref = mesh.vertices[mesh.indices[3 * seed_f]].position;
        const Vec3 n_ref = f_norm[seed_f];
        const bool cap_ref = is_cap(seed_f);
        patch_origin.push_back(p_ref);
        patch_normal.push_back(n_ref);
        patch_cap.push_back(cap_ref);

        std::queue<std::size_t> q;
        q.push(seed_f);
        patch_id[seed_f] = pid;
        while (!q.empty()) {
            const std::size_t f = q.front();
            q.pop();
            for (int k = 0; k < 3; ++k) {
                const std::size_t nf = twin[3 * f + k] / 3;
                if (patch_id[nf] != kUnassigned || is_cap(nf) != cap_ref) {
                    continue;
                }
                if (f_area2[nf] > 1e-18) {
                    if (dot(f_norm[nf], n_ref) < 1.0 - 1e-10) continue;
                    if (!fits_plane(nf, p_ref, n_ref)) continue;
                } else {
                    if (!fits_plane(nf, p_ref, n_ref)) continue;
                }
                patch_id[nf] = pid;
                q.push(nf);
            }
        }
    }

    // Assign any leftover zero-area faces to an adjacent patch whose plane contains all 3 vertices.
    bool progress = true;
    while (progress) {
        progress = false;
        for (std::size_t f = 0; f < ntri; ++f) {
            if (patch_id[f] != kUnassigned) continue;
            for (int k = 0; k < 3; ++k) {
                const std::size_t nf = twin[3 * f + k] / 3;
                const std::size_t pid = patch_id[nf];
                if (pid != kUnassigned && fits_plane(f, patch_origin[pid], patch_normal[pid])) {
                    patch_id[f] = pid;
                    progress = true;
                    break;
                }
            }
        }
    }
    for (std::size_t f = 0; f < ntri; ++f) {
        if (patch_id[f] == kUnassigned) {
            return;
        }
    }

    struct BEdge {
        std::uint32_t u{};
        std::uint32_t v{};
        std::size_t patch_l{};
        std::size_t patch_r{};
        std::size_t twin{};
        bool alive{true};
    };
    std::vector<BEdge> bedges;
    std::map<std::uint32_t, std::size_t> halfedge_to_bedge;
    for (std::size_t h = 0; h < 3 * ntri; ++h) {
        const std::size_t f = h / 3;
        const std::size_t nf = twin[h] / 3;
        if (patch_id[f] == patch_id[nf]) continue;
        const int k = static_cast<int>(h % 3);
        const std::uint32_t u = mesh.indices[3 * f + k];
        const std::uint32_t v = mesh.indices[3 * f + (k + 1) % 3];
        halfedge_to_bedge[static_cast<std::uint32_t>(h)] = bedges.size();
        bedges.push_back({u, v, patch_id[f], patch_id[nf], 0, true});
    }
    if (bedges.empty()) {
        return;
    }
    for (const auto& [h, bi] : halfedge_to_bedge) {
        bedges[bi].twin = halfedge_to_bedge.at(twin[h]);
    }

    std::vector<std::vector<std::size_t>> v_out(nverts);
    for (std::size_t bi = 0; bi < bedges.size(); ++bi) {
        v_out[bedges[bi].u].push_back(bi);
    }

    const double col_tol = std::max(1e-9, plane_tol * 0.5);
    bool spliced = true;
    while (spliced) {
        spliced = false;
        for (std::size_t vi = 0; vi < nverts; ++vi) {
            if (v_out[vi].size() != 2) continue;
            const std::size_t e1 = v_out[vi][0];
            const std::size_t e2 = v_out[vi][1];
            if (!bedges[e1].alive || !bedges[e2].alive) continue;
            const std::uint32_t w = bedges[e1].v;
            const std::uint32_t u = bedges[e2].v;
            if (u == w || u == vi || w == vi) continue;
            if (bedges[e1].patch_l != bedges[e2].patch_r ||
                bedges[e1].patch_r != bedges[e2].patch_l ||
                bedges[e1].patch_l == bedges[e1].patch_r) {
                continue;
            }
            const std::size_t e1_t = bedges[e1].twin;
            const std::size_t e2_t = bedges[e2].twin;
            if (!bedges[e1_t].alive || !bedges[e2_t].alive) continue;
            if (bedges[e1_t].u != w || bedges[e1_t].v != vi ||
                bedges[e2_t].u != u || bedges[e2_t].v != vi) {
                continue;
            }

            // Do not collapse a 3-edge boundary loop down to a 2-gon.
            bool uw_connected = false;
            for (std::size_t eo : v_out[u]) {
                if (bedges[eo].alive && bedges[eo].v == w) {
                    uw_connected = true;
                    break;
                }
            }
            if (uw_connected) continue;

            const Vec3 pu = mesh.vertices[u].position;
            const Vec3 pv = mesh.vertices[vi].position;
            const Vec3 pw = mesh.vertices[w].position;
            const Vec3 d = pw - pu;
            const double len_d = length(d);
            if (!(len_d > 1e-12)) continue;
            const double t = dot(pv - pu, d) / (len_d * len_d);
            const double perp = length((pv - pu) - d * t);
            if (!(t > 0.0 && t < 1.0 && perp <= col_tol * std::max(1.0, len_d))) {
                continue;
            }

            bedges[e2_t].v = w;
            bedges[e1_t].v = u;
            bedges[e2_t].twin = e1_t;
            bedges[e1_t].twin = e2_t;
            bedges[e1].alive = false;
            bedges[e2].alive = false;
            v_out[vi].clear();
            spliced = true;
        }
    }

    const std::size_t npatches = patch_origin.size();
    std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> patch_edges(npatches);
    for (const auto& be : bedges) {
        if (be.alive) {
            patch_edges[be.patch_l].emplace_back(be.u, be.v);
        }
    }

    Mesh candidate;
    candidate.name = mesh.name;
    candidate.material = mesh.material;
    candidate.vertices = mesh.vertices;
    std::vector<bool> cand_caps;
    try {
        for (std::size_t pid = 0; pid < npatches; ++pid) {
            if (patch_edges[pid].empty()) {
                return;
            }
            std::vector<std::size_t> starts;
            triangulate_cap_loops(
                patch_edges[pid], candidate.vertices, patch_origin[pid], patch_normal[pid],
                candidate.indices, &starts);
            for (std::size_t k = 0; k < starts.size(); ++k) {
                cand_caps.push_back(patch_cap[pid]);
            }
        }
    } catch (...) {
        return;
    }

    candidate = compact_mesh(candidate);
    const auto top1 = inspect_mesh_topology(candidate, 1e-18);
    if (!top1.valid_indices || top1.boundary_edges != 0 || top1.nonmanifold_edges != 0 ||
        top1.winding_conflicts != 0 || !(top1.signed_volume > 0.0)) {
        return;
    }
    if (std::abs(top1.signed_volume - top0.signed_volume) > 1e-6 * std::max(top0.signed_volume, 1e-12)) {
        return;
    }

    mesh = std::move(candidate);
    if (face_is_cap) {
        *face_is_cap = std::move(cand_caps);
    }
}

// Performs topology-preserving coplanar diagonal flips, shortest-edge manifold
// collapses, and crease-projection sliver repair so output shards have zero
// degenerate triangles and vertices separated strictly beyond weld tolerances.
void clean_fracture_mesh(
    Mesh& mesh,
    std::vector<bool>* face_is_cap,
    double min_edge_len,
    double min_alt_len) {
    if (mesh.indices.empty() || mesh.indices.size() % 3 != 0) {
        return;
    }
    const auto top0 = inspect_mesh_topology(mesh, 1e-18);
    if (!top0.valid_indices || top0.boundary_edges != 0 || top0.nonmanifold_edges != 0 ||
        top0.winding_conflicts != 0 || !(top0.signed_volume > 0.0)) {
        return;
    }

    std::vector<Vec3> pos(mesh.vertices.size());
    std::vector<Vertex> verts = mesh.vertices;
    for (std::size_t i = 0; i < verts.size(); ++i) {
        pos[i] = verts[i].position;
    }

    std::vector<std::array<std::uint32_t, 3>> tris(mesh.indices.size() / 3);
    std::vector<bool> alive(tris.size(), true);
    std::vector<bool> tri_cap(tris.size(), false);
    for (std::size_t f = 0; f < tris.size(); ++f) {
        tris[f] = {mesh.indices[3 * f + 0], mesh.indices[3 * f + 1], mesh.indices[3 * f + 2]};
        if (face_is_cap && f < face_is_cap->size()) {
            tri_cap[f] = (*face_is_cap)[f];
        }
    }

    auto alive_count = [&]() {
        std::size_t c = 0;
        for (bool a : alive) if (a) ++c;
        return c;
    };

    auto tri_normal = [&](const std::array<std::uint32_t, 3>& t) noexcept {
        return cross(pos[t[1]] - pos[t[0]], pos[t[2]] - pos[t[0]]);
    };

    auto flip_coplanar_slivers = [&]() {
        const std::size_t max_flips = tris.size() * 4 + 16;
        for (std::size_t iter = 0; iter < max_flips; ++iter) {
            std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::size_t>> edge_tris;
            std::set<EdgeKey> existing_edges;
            for (std::size_t f = 0; f < tris.size(); ++f) {
                if (!alive[f]) continue;
                for (int k = 0; k < 3; ++k) {
                    const std::uint32_t u = tris[f][k];
                    const std::uint32_t v = tris[f][(k + 1) % 3];
                    edge_tris[{u, v}].push_back(f);
                    existing_edges.insert(undirected_edge(u, v));
                }
            }
            bool flipped = false;
            for (const auto& [uv, f_list] : edge_tris) {
                if (f_list.size() != 1) continue;
                auto rev_it = edge_tris.find({uv.second, uv.first});
                if (rev_it == edge_tris.end() || rev_it->second.size() != 1) continue;
                const std::size_t f1 = f_list[0];
                const std::size_t f2 = rev_it->second[0];
                if (f1 >= f2) continue;
                if (tri_cap[f1] != tri_cap[f2]) continue;

                const std::uint32_t u = uv.first;
                const std::uint32_t v = uv.second;
                std::uint32_t w1 = 0, w2 = 0;
                for (std::uint32_t x : tris[f1]) if (x != u && x != v) w1 = x;
                for (std::uint32_t x : tris[f2]) if (x != u && x != v) w2 = x;
                if (w1 == w2 || existing_edges.contains(undirected_edge(w1, w2))) continue;

                const Vec3 cr1 = tri_normal(tris[f1]);
                const Vec3 cr2 = tri_normal(tris[f2]);
                const double l1 = length(cr1), l2 = length(cr2);
                if (l1 <= 1e-24 || l2 <= 1e-24) continue;
                const Vec3 n1 = cr1 * (1.0 / l1);
                const Vec3 n2 = cr2 * (1.0 / l2);
                if (dot(n1, n2) < 1.0 - 1e-10) continue;

                const double old_alt = std::min(
                    triangle_altitude(pos[u], pos[v], pos[w1]),
                    triangle_altitude(pos[v], pos[u], pos[w2]));
                const std::array<std::uint32_t, 3> g1{u, w2, w1};
                const std::array<std::uint32_t, 3> g2{w2, v, w1};
                const Vec3 ng1 = tri_normal(g1);
                const Vec3 ng2 = tri_normal(g2);
                const double lg1 = length(ng1), lg2 = length(ng2);
                if (lg1 <= 1e-24 || lg2 <= 1e-24) continue;
                if (dot(ng1 * (1.0 / lg1), n1) < 0.999 || dot(ng2 * (1.0 / lg2), n1) < 0.999) {
                    continue;
                }
                const double new_alt = std::min(
                    triangle_altitude(pos[g1[0]], pos[g1[1]], pos[g1[2]]),
                    triangle_altitude(pos[g2[0]], pos[g2[1]], pos[g2[2]]));
                if (new_alt > old_alt * 1.05 + 1e-15) {
                    tris[f1] = g1;
                    tris[f2] = g2;
                    flipped = true;
                    break;
                }
            }
            if (!flipped) break;
        }
    };

    auto try_collapse_edge = [&](std::uint32_t u, std::uint32_t v, const Vec3* forced_pos) -> bool {
        if (alive_count() < 6) return false;
        std::vector<std::size_t> incident_uv;
        std::set<std::uint32_t> adj_u, adj_v;
        for (std::size_t f = 0; f < tris.size(); ++f) {
            if (!alive[f]) continue;
            bool has_u = false, has_v = false;
            for (std::uint32_t x : tris[f]) {
                if (x == u) has_u = true;
                if (x == v) has_v = true;
            }
            if (has_u && has_v) {
                incident_uv.push_back(f);
            }
            if (has_u) {
                for (std::uint32_t x : tris[f]) if (x != u) adj_u.insert(x);
            }
            if (has_v) {
                for (std::uint32_t x : tris[f]) if (x != v) adj_v.insert(x);
            }
        }
        if (incident_uv.size() != 2) return false;

        // Exact 2-manifold link condition: |N(u) \cap N(v)| == 2.
        std::size_t common = 0;
        for (std::uint32_t x : adj_u) {
            if (adj_v.contains(x)) ++common;
        }
        if (common != 2) return false;

        const std::size_t fL = incident_uv[0];
        const std::size_t fR = incident_uv[1];

        std::vector<Vec3> candidates;
        if (forced_pos) {
            candidates.push_back(*forced_pos);
        } else {
            candidates = {pos[u], pos[v], (pos[u] + pos[v]) * 0.5};
        }

        bool found = false;
        double best_err = std::numeric_limits<double>::infinity();
        Vec3 best_pos = pos[u];

        for (std::size_t ci = 0; ci < candidates.size(); ++ci) {
            const Vec3 p_cand = candidates[ci];
            bool ok = true;
            double qem_err = (ci == 2) ? 1e-26 : 0.0;
            for (std::size_t f = 0; f < tris.size(); ++f) {
                if (!alive[f] || f == fL || f == fR) continue;
                const auto& t = tris[f];
                if (t[0] != u && t[1] != u && t[2] != u &&
                    t[0] != v && t[1] != v && t[2] != v) {
                    continue;
                }
                const Vec3 oa = pos[t[0]], ob = pos[t[1]], oc = pos[t[2]];
                const Vec3 old_n = cross(ob - oa, oc - oa);
                const double old_len = length(old_n);
                const double old_me = std::max({length(ob - oa), length(oc - ob), length(oa - oc)});

                const Vec3 na = (t[0] == u || t[0] == v) ? p_cand : oa;
                const Vec3 nb = (t[1] == u || t[1] == v) ? p_cand : ob;
                const Vec3 nc = (t[2] == u || t[2] == v) ? p_cand : oc;
                const Vec3 new_n = cross(nb - na, nc - na);
                const double new_len = length(new_n);

                if (new_len <= 1e-18) {
                    ok = false;
                    break;
                }
                if (old_len > 1e-12 * std::max(old_me, 1e-12)) {
                    if (dot(new_n, old_n) <= 0.1 * new_len * old_len) {
                        ok = false;
                        break;
                    }
                    const Vec3 unit_old = old_n * (1.0 / old_len);
                    const double d = dot(p_cand - oa, unit_old);
                    qem_err += d * d * old_len;
                } else if (dot(new_n, old_n) < -1e-12 * new_len * std::max(old_len, 1e-18)) {
                    ok = false;
                    break;
                }
            }
            if (ok && qem_err < best_err) {
                best_err = qem_err;
                best_pos = p_cand;
                found = true;
            }
        }
        if (!found) return false;

        alive[fL] = false;
        alive[fR] = false;
        pos[u] = best_pos;
        verts[u].position = best_pos;
        for (std::size_t f = 0; f < tris.size(); ++f) {
            if (!alive[f]) continue;
            for (int k = 0; k < 3; ++k) {
                if (tris[f][k] == v) {
                    tris[f][k] = u;
                }
            }
        }
        return true;
    };

    auto collapse_short_edges = [&](double edge_thresh) {
        if (!(edge_thresh > 0.0)) return;
        const std::size_t max_collapses = tris.size() * 2 + 8;
        for (std::size_t step = 0; step < max_collapses; ++step) {
            struct CandEdge {
                double len;
                std::uint32_t u;
                std::uint32_t v;
            };
            std::vector<CandEdge> cands;
            std::set<EdgeKey> seen_e;
            for (std::size_t f = 0; f < tris.size(); ++f) {
                if (!alive[f]) continue;
                for (int k = 0; k < 3; ++k) {
                    const EdgeKey ek = undirected_edge(tris[f][k], tris[f][(k + 1) % 3]);
                    if (!seen_e.insert(ek).second) continue;
                    const double elen = length(pos[ek.first] - pos[ek.second]);
                    if (elen < edge_thresh) {
                        cands.push_back({elen, ek.first, ek.second});
                    }
                }
            }
            if (cands.empty()) break;
            std::sort(cands.begin(), cands.end(), [](const CandEdge& a, const CandEdge& b) {
                return a.len < b.len;
            });
            bool did = false;
            for (const auto& ce : cands) {
                if (try_collapse_edge(ce.u, ce.v, nullptr)) {
                    did = true;
                    break;
                }
            }
            if (!did) break;
        }
    };

    auto fix_remaining_slivers = [&](double alt_thresh, double edge_thresh) {
        if (!(alt_thresh > 0.0)) return;
        const std::size_t max_fixes = tris.size() + 8;
        for (std::size_t step = 0; step < max_fixes; ++step) {
            std::size_t worst_f = tris.size();
            double worst_alt = alt_thresh;
            for (std::size_t f = 0; f < tris.size(); ++f) {
                if (!alive[f]) continue;
                const double alt = triangle_altitude(pos[tris[f][0]], pos[tris[f][1]], pos[tris[f][2]]);
                if (alt < worst_alt) {
                    worst_alt = alt;
                    worst_f = f;
                }
            }
            if (worst_f == tris.size()) break;

            // Identify longest edge (p_i -> p_j) and opposite vertex p_k.
            const auto t = tris[worst_f];
            int long_k = 0;
            double best_len = -1.0;
            for (int k = 0; k < 3; ++k) {
                const double el = length(pos[t[(k + 1) % 3]] - pos[t[k]]);
                if (el > best_len) {
                    best_len = el;
                    long_k = k;
                }
            }
            const std::uint32_t pi = t[long_k];
            const std::uint32_t pj = t[(long_k + 1) % 3];
            const std::uint32_t pk = t[(long_k + 2) % 3];
            const Vec3 d = pos[pj] - pos[pi];
            const double d2 = length_sq(d);
            if (!(d2 > 1e-24)) break;
            const double s = dot(pos[pk] - pos[pi], d) / d2;
            if (s <= 0.0 || s >= 1.0) {
                const std::uint32_t near_v = (s <= 0.0) ? pi : pj;
                if (!try_collapse_edge(near_v, pk, &pos[near_v])) {
                    break;
                }
                collapse_short_edges(edge_thresh);
                flip_coplanar_slivers();
                continue;
            }

            // Find twin face (pj, pi, pd) sharing reversed edge pj -> pi.
            std::size_t opp_f = tris.size();
            std::uint32_t pd = 0;
            for (std::size_t f = 0; f < tris.size(); ++f) {
                if (!alive[f] || f == worst_f) continue;
                for (int k = 0; k < 3; ++k) {
                    if (tris[f][k] == pj && tris[f][(k + 1) % 3] == pi) {
                        opp_f = f;
                        pd = tris[f][(k + 2) % 3];
                        break;
                    }
                }
                if (opp_f < tris.size()) break;
            }
            if (opp_f == tris.size() || pd == pk) break;

            // Ensure pk and pd do not already share an edge (would break manifold link).
            bool pk_pd_edge = false;
            for (std::size_t f = 0; f < tris.size(); ++f) {
                if (!alive[f]) continue;
                bool hk = false, hd = false;
                for (std::uint32_t x : tris[f]) {
                    if (x == pk) hk = true;
                    if (x == pd) hd = true;
                }
                if (hk && hd) {
                    pk_pd_edge = true;
                    break;
                }
            }
            if (pk_pd_edge) break;

            const Vec3 q_pos = pos[pi] + d * s;
            // Verify replacing pk -> q_pos preserves all incident faces of pk.
            bool ok = true;
            for (std::size_t f = 0; f < tris.size(); ++f) {
                if (!alive[f] || f == worst_f || f == opp_f) continue;
                const auto& tf = tris[f];
                if (tf[0] != pk && tf[1] != pk && tf[2] != pk) continue;
                const Vec3 oa = pos[tf[0]], ob = pos[tf[1]], oc = pos[tf[2]];
                const Vec3 old_n = cross(ob - oa, oc - oa);
                const double old_len = length(old_n);
                const Vec3 na = (tf[0] == pk) ? q_pos : oa;
                const Vec3 nb = (tf[1] == pk) ? q_pos : ob;
                const Vec3 nc = (tf[2] == pk) ? q_pos : oc;
                const Vec3 new_n = cross(nb - na, nc - na);
                const double new_len = length(new_n);
                if (new_len <= 1e-18 ||
                    (old_len > 1e-15 && dot(new_n, old_n) <= 0.1 * new_len * old_len)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;

            // Delete worst_f, move pk to q_pos, and split opp_f across q_pos = pk.
            alive[worst_f] = false;
            pos[pk] = q_pos;
            verts[pk].position = q_pos;
            const bool opp_cap = tri_cap[opp_f];
            tris[opp_f] = {pj, pk, pd};
            tris.push_back({pk, pi, pd});
            alive.push_back(true);
            tri_cap.push_back(opp_cap);

            collapse_short_edges(edge_thresh);
            flip_coplanar_slivers();
        }
    };

    flip_coplanar_slivers();
    collapse_short_edges(min_edge_len);
    flip_coplanar_slivers();
    fix_remaining_slivers(min_alt_len, min_edge_len);
    flip_coplanar_slivers();

    Mesh cand;
    cand.name = mesh.name;
    cand.material = mesh.material;
    cand.vertices = verts;
    std::vector<bool> cand_caps;
    for (std::size_t f = 0; f < tris.size(); ++f) {
        if (!alive[f]) continue;
        if (tris[f][0] == tris[f][1] || tris[f][1] == tris[f][2] || tris[f][2] == tris[f][0]) {
            continue;
        }
        cand.indices.push_back(tris[f][0]);
        cand.indices.push_back(tris[f][1]);
        cand.indices.push_back(tris[f][2]);
        cand_caps.push_back(tri_cap[f]);
    }
    cand = compact_mesh(cand);
    const auto top1 = inspect_mesh_topology(cand, 1e-18);
    if (!top1.valid_indices || top1.boundary_edges != 0 || top1.nonmanifold_edges != 0 ||
        top1.winding_conflicts != 0 || !(top1.signed_volume > 0.0)) {
        return;
    }
    mesh = std::move(cand);
    if (face_is_cap) {
        *face_is_cap = std::move(cand_caps);
    }
}

std::vector<std::pair<Mesh, std::vector<bool>>> split_connected_components(
    const Mesh& mesh,
    const std::vector<bool>& face_is_cap) {
    if (mesh.indices.empty()) {
        return {};
    }
    const std::size_t ntri = mesh.indices.size() / 3;
    std::map<EdgeKey, std::vector<std::size_t>> edge_faces;
    for (std::size_t f = 0; f < ntri; ++f) {
        const std::array<std::uint32_t, 3> t{
            mesh.indices[3 * f + 0], mesh.indices[3 * f + 1], mesh.indices[3 * f + 2]
        };
        for (int k = 0; k < 3; ++k) {
            edge_faces[undirected_edge(t[k], t[(k + 1) % 3])].push_back(f);
        }
    }

    std::vector<bool> visited(ntri, false);
    std::vector<std::pair<Mesh, std::vector<bool>>> parts;
    for (std::size_t start = 0; start < ntri; ++start) {
        if (visited[start]) continue;
        std::queue<std::size_t> q;
        q.push(start);
        visited[start] = true;
        std::vector<std::size_t> comp_faces;
        while (!q.empty()) {
            const std::size_t f = q.front();
            q.pop();
            comp_faces.push_back(f);
            const std::array<std::uint32_t, 3> t{
                mesh.indices[3 * f + 0], mesh.indices[3 * f + 1], mesh.indices[3 * f + 2]
            };
            for (int k = 0; k < 3; ++k) {
                for (std::size_t nf : edge_faces[undirected_edge(t[k], t[(k + 1) % 3])]) {
                    if (!visited[nf]) {
                        visited[nf] = true;
                        q.push(nf);
                    }
                }
            }
        }
        Mesh sub;
        sub.name = mesh.name;
        sub.material = mesh.material;
        sub.vertices = mesh.vertices;
        std::vector<bool> sub_caps;
        sub_caps.reserve(comp_faces.size());
        for (std::size_t f : comp_faces) {
            sub.indices.push_back(mesh.indices[3 * f + 0]);
            sub.indices.push_back(mesh.indices[3 * f + 1]);
            sub.indices.push_back(mesh.indices[3 * f + 2]);
            sub_caps.push_back(f < face_is_cap.size() ? face_is_cap[f] : false);
        }
        parts.emplace_back(compact_mesh(sub), std::move(sub_caps));
    }
    return parts;
}

bool point_inside_closed_mesh(Vec3 p, const Mesh& mesh) {
    // Ray in +X with tiny deterministic irrational tilt to avoid edge hits.
    const Vec3 dir = safe_normalize({1.0, 0.13729, 0.08917});
    int crossings = 0;
    for (std::size_t h = 0; h < mesh.indices.size(); h += 3) {
        const Vec3 v0 = mesh.vertices[mesh.indices[h + 0]].position;
        const Vec3 v1 = mesh.vertices[mesh.indices[h + 1]].position;
        const Vec3 v2 = mesh.vertices[mesh.indices[h + 2]].position;
        const Vec3 e1 = v1 - v0;
        const Vec3 e2 = v2 - v0;
        const Vec3 pvec = cross(dir, e2);
        const double det = dot(e1, pvec);
        if (std::abs(det) < 1e-14) continue;
        const double inv_det = 1.0 / det;
        const Vec3 tvec = p - v0;
        const double u = dot(tvec, pvec) * inv_det;
        if (u < 0.0 || u > 1.0) continue;
        const Vec3 qvec = cross(tvec, e1);
        const double v = dot(dir, qvec) * inv_det;
        if (v < 0.0 || u + v > 1.0) continue;
        const double t = dot(e2, qvec) * inv_det;
        if (t > 1e-12) {
            ++crossings;
        }
    }
    return (crossings % 2) == 1;
}

FractureShard make_shard_record(Mesh m, double density, Vec3 impact_pt, Vec3 impact_dir,
                                double ejection_speed, double tol) {
    FractureShard shard{};
    shard.mesh = std::move(m);
    const auto top = inspect_mesh_topology(shard.mesh, tol);
    shard.boundary_edges = top.boundary_edges;
    shard.nonmanifold_edges = top.nonmanifold_edges;
    shard.watertight = top.watertight();
    shard.volume = mesh_centroid_and_volume(shard.mesh, shard.centroid);
    shard.mass = std::max(0.0, shard.volume * density);
    const Vec3 radial = safe_normalize(shard.centroid - impact_pt, {0.0, 1.0, 0.0});
    shard.initial_velocity = safe_normalize(radial + impact_dir * 0.25, radial) * ejection_speed;
    return shard;
}

std::vector<Particle> spawn_fracture_dust(
    const std::vector<FractureShard>& shards,
    const std::vector<std::vector<bool>>& shard_cap_flags,
    const FractureConfig& config) {
    std::vector<Particle> dust;
    if (config.dust_count == 0 || shards.empty()) {
        return dust;
    }

    struct DustFace {
        Vec3 a, b, c, n;
        double area;
    };
    std::vector<DustFace> faces;
    auto collect_faces = [&](bool caps_only) {
        faces.clear();
        for (std::size_t si = 0; si < shards.size(); ++si) {
            const Mesh& m = shards[si].mesh;
            const auto& caps = shard_cap_flags[si];
            for (std::size_t f = 0; f < m.indices.size() / 3; ++f) {
                if (caps_only && f < caps.size() && !caps[f]) {
                    continue;
                }
                const Vec3 a = m.vertices[m.indices[3 * f + 0]].position;
                const Vec3 b = m.vertices[m.indices[3 * f + 1]].position;
                const Vec3 c = m.vertices[m.indices[3 * f + 2]].position;
                const Vec3 cr = cross(b - a, c - a);
                const double len = length(cr);
                if (len > 1e-14) {
                    faces.push_back({a, b, c, cr * (1.0 / len), 0.5 * len});
                }
            }
        }
    };
    collect_faces(true);
    if (faces.empty()) {
        collect_faces(false);
    }
    if (faces.empty()) {
        return dust;
    }

    std::vector<double> cdf(faces.size());
    double total_area = 0.0;
    for (std::size_t i = 0; i < faces.size(); ++i) {
        total_area += faces[i].area;
        cdf[i] = total_area;
    }

    Rng rng(config.seed ^ 0x517cc1b727220a95ULL);
    const Vec3 impact_dir = safe_normalize(config.impact_normal, {0.0, -1.0, 0.0});
    const double impulse_boost = 1.0 + std::clamp(
        (config.impact_impulse - config.impulse_threshold) / std::max(config.impulse_threshold, 1.0),
        0.0, 3.0);

    dust.reserve(config.dust_count);
    for (std::size_t i = 0; i < config.dust_count; ++i) {
        const double target = rng.uniform01() * total_area;
        auto it = std::lower_bound(cdf.begin(), cdf.end(), target);
        const std::size_t fi = std::min(faces.size() - 1,
                                        static_cast<std::size_t>(std::distance(cdf.begin(), it)));
        const DustFace& df = faces[fi];
        const double s1 = std::sqrt(rng.uniform01());
        const double u2 = rng.uniform01();
        const double w0 = 1.0 - s1;
        const double w1 = s1 * (1.0 - u2);
        const double w2 = s1 * u2;
        const Vec3 pos = df.a * w0 + df.b * w1 + df.c * w2;
        const Vec3 radial = safe_normalize(pos - config.impact_point, df.n);
        const Vec3 jitter{
            rng.uniform(-0.4, 0.4),
            rng.uniform(0.05, 0.65),
            rng.uniform(-0.4, 0.4)
        };
        const Vec3 dir = safe_normalize(radial * 0.6 + df.n * 0.4 - impact_dir * 0.25 + jitter);
        const double spd = config.ejection_speed * impulse_boost * rng.uniform(0.6, 1.8);
        const double shade = rng.uniform(0.82, 1.08);
        Particle p{};
        p.position = pos;
        p.velocity = dir * spd;
        p.radius = rng.uniform(config.dust_radius_min, config.dust_radius_max);
        p.mass = config.dust_mass;
        p.age = 0.0;
        p.lifetime = rng.uniform(config.dust_lifetime_min, config.dust_lifetime_max);
        p.color = {
            std::clamp(config.dust_color.x * shade, 0.0, 1.0),
            std::clamp(config.dust_color.y * shade, 0.0, 1.0),
            std::clamp(config.dust_color.z * shade, 0.0, 1.0)
        };
        p.active = true;
        dust.push_back(p);
    }
    return dust;
}

void validate_fracture_config(const FractureConfig& cfg) {
    if (cfg.num_fragments < 2 || cfg.num_fragments > kMaxFractureFragments) {
        fail("fracture num_fragments must be in [2, kMaxFractureFragments]");
    }
    if (cfg.max_fragments < cfg.num_fragments || cfg.max_fragments > kMaxFractureFragments) {
        fail("fracture max_fragments out of range");
    }
    if (!is_finite(cfg.impulse_threshold) || cfg.impulse_threshold < 0.0 ||
        !is_finite(cfg.impact_impulse) || cfg.impact_impulse < 0.0) {
        fail("fracture impulse threshold and impact impulse must be finite and non-negative");
    }
    if (!is_finite(cfg.total_mass) || cfg.total_mass <= 0.0) {
        fail("fracture total_mass must be positive and finite");
    }
    if (!is_finite(cfg.impact_point) || !is_finite(cfg.impact_normal) ||
        !unit_interval(cfg.impact_bias) || !is_finite(cfg.ejection_speed) || cfg.ejection_speed < 0.0) {
        fail("invalid fracture impact parameters");
    }
    if (cfg.dust_count > kMaxEmitPerStep ||
        !is_finite(cfg.dust_radius_min) || !is_finite(cfg.dust_radius_max) ||
        !(cfg.dust_radius_min > 0.0 && cfg.dust_radius_max >= cfg.dust_radius_min) ||
        !is_finite(cfg.dust_mass) || cfg.dust_mass <= 0.0 ||
        !is_finite(cfg.dust_lifetime_min) || !is_finite(cfg.dust_lifetime_max) ||
        !(cfg.dust_lifetime_min > 0.0 && cfg.dust_lifetime_max >= cfg.dust_lifetime_min) ||
        !valid_color(cfg.dust_color) ||
        !is_finite(cfg.snap_tolerance) || cfg.snap_tolerance <= 0.0) {
        fail("invalid fracture dust or tolerance parameters");
    }
}

void finalize_fracture_result(
    FractureResult& out,
    const Mesh& input_mesh,
    double input_vol,
    double input_mass,
    std::vector<Mesh>&& raw_shards,
    std::vector<std::vector<bool>>&& raw_caps,
    const FractureConfig& cfg,
    double tol) {
    out.input_volume = input_vol;
    out.input_mass = input_mass;
    const double density = input_mass / input_vol;
    const Vec3 impact_dir = safe_normalize(cfg.impact_normal, {0.0, -1.0, 0.0});
    out.shards.reserve(raw_shards.size());

    double sum_vol = 0.0;
    for (std::size_t i = 0; i < raw_shards.size(); ++i) {
        FractureShard sh = make_shard_record(
            std::move(raw_shards[i]), density, cfg.impact_point, impact_dir, cfg.ejection_speed, tol);
        if (sh.volume > 0.0) {
            sum_vol += sh.volume;
            out.shards.push_back(std::move(sh));
        }
    }
    if (out.shards.empty()) {
        FractureShard fallback = make_shard_record(input_mesh, density, cfg.impact_point, impact_dir, 0.0, tol);
        sum_vol = fallback.volume;
        out.shards.push_back(std::move(fallback));
    }

    double sum_mass = 0.0;
    for (auto& sh : out.shards) {
        sh.mass = input_mass * (sh.volume / sum_vol);
        sum_mass += sh.mass;
    }
    out.total_shard_volume = sum_vol;
    out.total_shard_mass = sum_mass;
    out.volume_error_rel = std::abs(sum_vol - input_vol) / input_vol;
    out.mass_error_rel = std::abs(sum_mass - input_mass) / input_mass;
    out.dust_particles = spawn_fracture_dust(out.shards, raw_caps, cfg);
}

// -----------------------------------------------------------------------------
// Validation helpers for ParticleSystem & FluidSolver
// -----------------------------------------------------------------------------

void validate_particle_record(const Particle& p) {
    if (!is_finite(p.position) || !is_finite(p.velocity) ||
        !is_finite(p.radius) || p.radius <= 0.0 ||
        !is_finite(p.mass) || p.mass <= 0.0 ||
        !is_finite(p.age) || p.age < 0.0 ||
        !is_finite(p.lifetime) || p.lifetime <= 0.0 ||
        !valid_color(p.color)) {
        fail("invalid particle attributes");
    }
}

struct CompiledEmitter {
    Rng rng{1};
    double accumulator{0.0};
    std::vector<double> tri_cdf{};
    double total_area{0.0};
};

void validate_and_compile_emitter(const Emitter& e, CompiledEmitter& out) {
    if (!is_finite(e.position) || !is_finite(e.base_velocity) ||
        !is_finite(e.rate) || e.rate < 0.0 ||
        !is_finite(e.normal_speed_min) || !is_finite(e.normal_speed_max) ||
        e.normal_speed_max < e.normal_speed_min ||
        !is_finite(e.cone_angle_rad) || e.cone_angle_rad < 0.0 || e.cone_angle_rad > kPi ||
        !is_finite(e.velocity_jitter) || e.velocity_jitter < 0.0 ||
        !is_finite(e.radius_min) || !is_finite(e.radius_max) ||
        !(e.radius_min > 0.0 && e.radius_max >= e.radius_min) ||
        !is_finite(e.mass_min) || !is_finite(e.mass_max) ||
        !(e.mass_min > 0.0 && e.mass_max >= e.mass_min) ||
        !is_finite(e.lifetime_min) || !is_finite(e.lifetime_max) ||
        !(e.lifetime_min > 0.0 && e.lifetime_max >= e.lifetime_min) ||
        !valid_color(e.color_min) || !valid_color(e.color_max) ||
        e.color_max.x < e.color_min.x || e.color_max.y < e.color_min.y || e.color_max.z < e.color_min.z) {
        fail("invalid emitter parameters");
    }
    (void)require_unit(e.normal, "invalid emitter normal");
    if (e.type == EmitterType::Disk) {
        if (!is_finite(e.disk_radius) || e.disk_radius <= 0.0) {
            fail("disk emitter requires positive disk_radius");
        }
    } else if (e.type == EmitterType::MeshSurface) {
        validate_mesh_basic(e.surface_mesh, "mesh surface emitter requires valid non-empty mesh");
        const std::size_t ntri = e.surface_mesh.indices.size() / 3;
        out.tri_cdf.resize(ntri);
        double area_sum = 0.0;
        for (std::size_t f = 0; f < ntri; ++f) {
            const Vec3 a = e.surface_mesh.vertices[e.surface_mesh.indices[3 * f + 0]].position;
            const Vec3 b = e.surface_mesh.vertices[e.surface_mesh.indices[3 * f + 1]].position;
            const Vec3 c = e.surface_mesh.vertices[e.surface_mesh.indices[3 * f + 2]].position;
            const double area = 0.5 * length(cross(b - a, c - a));
            area_sum += area;
            out.tri_cdf[f] = area_sum;
        }
        if (!(area_sum > 0.0)) {
            fail("mesh surface emitter has zero surface area");
        }
        out.total_area = area_sum;
    }
    out.rng = Rng(e.seed);
    out.accumulator = 0.0;
}

Vec3 sample_cone_direction(Rng& rng, Vec3 axis, double half_angle) noexcept {
    const Vec3 n = safe_normalize(axis);
    if (half_angle <= 0.0) {
        return n;
    }
    Vec3 t{}, b{};
    orthonormal_basis(n, t, b);
    const double cos_max = std::cos(half_angle);
    const double cos_theta = cos_max + (1.0 - cos_max) * rng.uniform01();
    const double sin_theta = std::sqrt(std::max(0.0, 1.0 - cos_theta * cos_theta));
    const double phi = 2.0 * kPi * rng.uniform01();
    return safe_normalize(n * cos_theta + (t * std::cos(phi) + b * std::sin(phi)) * sin_theta, n);
}

} // namespace

// -----------------------------------------------------------------------------
// ParticleSystem implementation
// -----------------------------------------------------------------------------

struct ParticleSystem::Impl {
    std::vector<CompiledEmitter> emitters{};
    std::vector<CompiledMeshCollider> mesh_colliders{};
};

ParticleSystem::ParticleSystem(const ParticleSystemConfig& config)
    : config_(config), impl_(new Impl()) {
    if (config_.max_particles == 0 || config_.max_particles > kMaxParticles) {
        delete impl_;
        impl_ = nullptr;
        fail("ParticleSystem max_particles must be in [1, kMaxParticles]");
    }
    if (!is_finite(config_.gravity) || !is_finite(config_.linear_drag) || config_.linear_drag < 0.0) {
        delete impl_;
        impl_ = nullptr;
        fail("ParticleSystem gravity/linear_drag invalid");
    }
    for (const auto& v : config_.vortices) {
        (void)require_unit(v.axis, "invalid vortex axis");
        if (!is_finite(v.origin) || !is_finite(v.strength) || !is_finite(v.radial_pull) ||
            !is_finite(v.core_radius) || v.core_radius <= 0.0 ||
            !is_finite(v.falloff_radius) || v.falloff_radius < 0.0) {
            delete impl_;
            impl_ = nullptr;
            fail("invalid vortex field parameters");
        }
    }
    for (const auto& tf : config_.turbulence) {
        if (!is_finite(tf.strength) || tf.strength < 0.0 ||
            !is_finite(tf.frequency) || tf.frequency <= 0.0 ||
            !is_finite(tf.time_scale) || tf.time_scale < 0.0 ||
            tf.octaves < 1 || tf.octaves > 4) {
            delete impl_;
            impl_ = nullptr;
            fail("invalid turbulence field parameters");
        }
    }
    try {
        validate_colliders(config_.planes, config_.boxes, config_.spheres, config_.meshes);
        rebuild_runtime_state();
    } catch (...) {
        delete impl_;
        impl_ = nullptr;
        throw;
    }
}

ParticleSystem::~ParticleSystem() {
    delete impl_;
}

ParticleSystem::ParticleSystem(const ParticleSystem& other)
    : config_(other.config_),
      particles_(other.particles_),
      free_slots_(other.free_slots_),
      active_count_(other.active_count_),
      total_emitted_(other.total_emitted_),
      total_culled_(other.total_culled_),
      dropped_on_capacity_(other.dropped_on_capacity_),
      collisions_(other.collisions_),
      sim_time_(other.sim_time_),
      impl_(new Impl(*other.impl_)) {}

ParticleSystem& ParticleSystem::operator=(const ParticleSystem& other) {
    if (this == &other) return *this;
    auto* next_impl = new Impl(*other.impl_);
    delete impl_;
    config_ = other.config_;
    particles_ = other.particles_;
    free_slots_ = other.free_slots_;
    active_count_ = other.active_count_;
    total_emitted_ = other.total_emitted_;
    total_culled_ = other.total_culled_;
    dropped_on_capacity_ = other.dropped_on_capacity_;
    collisions_ = other.collisions_;
    sim_time_ = other.sim_time_;
    impl_ = next_impl;
    return *this;
}

ParticleSystem::ParticleSystem(ParticleSystem&& other) noexcept
    : config_(std::move(other.config_)),
      particles_(std::move(other.particles_)),
      free_slots_(std::move(other.free_slots_)),
      active_count_(other.active_count_),
      total_emitted_(other.total_emitted_),
      total_culled_(other.total_culled_),
      dropped_on_capacity_(other.dropped_on_capacity_),
      collisions_(other.collisions_),
      sim_time_(other.sim_time_),
      impl_(other.impl_) {
    other.impl_ = nullptr;
}

ParticleSystem& ParticleSystem::operator=(ParticleSystem&& other) noexcept {
    if (this == &other) return *this;
    delete impl_;
    config_ = std::move(other.config_);
    particles_ = std::move(other.particles_);
    free_slots_ = std::move(other.free_slots_);
    active_count_ = other.active_count_;
    total_emitted_ = other.total_emitted_;
    total_culled_ = other.total_culled_;
    dropped_on_capacity_ = other.dropped_on_capacity_;
    collisions_ = other.collisions_;
    sim_time_ = other.sim_time_;
    impl_ = other.impl_;
    other.impl_ = nullptr;
    return *this;
}

void ParticleSystem::rebuild_runtime_state() {
    impl_->emitters.resize(config_.emitters.size());
    for (std::size_t i = 0; i < config_.emitters.size(); ++i) {
        validate_and_compile_emitter(config_.emitters[i], impl_->emitters[i]);
    }
    impl_->mesh_colliders.resize(config_.meshes.size());
    for (std::size_t i = 0; i < config_.meshes.size(); ++i) {
        impl_->mesh_colliders[i].bvh.build_from_mesh(config_.meshes[i].mesh);
        impl_->mesh_colliders[i].restitution = config_.meshes[i].restitution;
        impl_->mesh_colliders[i].friction = config_.meshes[i].friction;
        impl_->mesh_colliders[i].single_sided = config_.meshes[i].single_sided;
    }
}

void ParticleSystem::reset() {
    particles_.clear();
    free_slots_.clear();
    active_count_ = 0;
    total_emitted_ = 0;
    total_culled_ = 0;
    dropped_on_capacity_ = 0;
    collisions_ = 0;
    sim_time_ = 0.0;
    for (std::size_t i = 0; i < config_.emitters.size(); ++i) {
        impl_->emitters[i].rng = Rng(config_.emitters[i].seed);
        impl_->emitters[i].accumulator = 0.0;
    }
}

std::size_t ParticleSystem::spawn_particle(const Particle& p) {
    if (!free_slots_.empty()) {
        const std::size_t idx = free_slots_.back();
        free_slots_.pop_back();
        particles_[idx] = p;
        particles_[idx].active = true;
        ++active_count_;
        ++total_emitted_;
        return idx;
    }
    if (particles_.size() < config_.max_particles) {
        const std::size_t idx = particles_.size();
        particles_.push_back(p);
        particles_[idx].active = true;
        ++active_count_;
        ++total_emitted_;
        return idx;
    }
    ++dropped_on_capacity_;
    return config_.max_particles;
}

std::size_t ParticleSystem::add_particle(const Particle& particle) {
    validate_particle_record(particle);
    if (active_count_ >= config_.max_particles) {
        fail("ParticleSystem capacity budget exceeded");
    }
    return spawn_particle(particle);
}

Particle ParticleSystem::sample_emitter_particle(std::size_t emitter_index) {
    const Emitter& e = config_.emitters[emitter_index];
    CompiledEmitter& ce = impl_->emitters[emitter_index];
    Rng& rng = ce.rng;

    Vec3 pos = e.position;
    Vec3 emit_normal = safe_normalize(e.normal);

    if (e.type == EmitterType::Disk) {
        Vec3 t{}, b{};
        orthonormal_basis(emit_normal, t, b);
        const double r = e.disk_radius * std::sqrt(rng.uniform01());
        const double phi = 2.0 * kPi * rng.uniform01();
        pos = e.position + t * (r * std::cos(phi)) + b * (r * std::sin(phi));
    } else if (e.type == EmitterType::MeshSurface) {
        const double target = rng.uniform01() * ce.total_area;
        auto it = std::lower_bound(ce.tri_cdf.begin(), ce.tri_cdf.end(), target);
        const std::size_t fi = std::min(
            ce.tri_cdf.size() - 1,
            static_cast<std::size_t>(std::distance(ce.tri_cdf.begin(), it)));
        const std::uint32_t i0 = e.surface_mesh.indices[3 * fi + 0];
        const std::uint32_t i1 = e.surface_mesh.indices[3 * fi + 1];
        const std::uint32_t i2 = e.surface_mesh.indices[3 * fi + 2];
        const Vec3 a = e.surface_mesh.vertices[i0].position;
        const Vec3 b = e.surface_mesh.vertices[i1].position;
        const Vec3 c = e.surface_mesh.vertices[i2].position;
        const double s1 = std::sqrt(rng.uniform01());
        const double u2 = rng.uniform01();
        const double w0 = 1.0 - s1;
        const double w1 = s1 * (1.0 - u2);
        const double w2 = s1 * u2;
        pos = e.position + a * w0 + b * w1 + c * w2;
        emit_normal = safe_normalize(cross(b - a, c - a), emit_normal);
    }

    const Vec3 dir = sample_cone_direction(rng, emit_normal, e.cone_angle_rad);
    const double nspd = rng.uniform(e.normal_speed_min, e.normal_speed_max);
    const Vec3 jitter{
        rng.uniform(-e.velocity_jitter, e.velocity_jitter),
        rng.uniform(-e.velocity_jitter, e.velocity_jitter),
        rng.uniform(-e.velocity_jitter, e.velocity_jitter)
    };
    Particle p{};
    p.position = pos;
    p.velocity = e.base_velocity + dir * nspd + jitter;
    p.radius = rng.uniform(e.radius_min, e.radius_max);
    p.mass = rng.uniform(e.mass_min, e.mass_max);
    p.age = 0.0;
    p.lifetime = rng.uniform(e.lifetime_min, e.lifetime_max);
    p.color = {
        rng.uniform(e.color_min.x, e.color_max.x),
        rng.uniform(e.color_min.y, e.color_max.y),
        rng.uniform(e.color_min.z, e.color_max.z)
    };
    p.active = true;
    return p;
}

std::size_t ParticleSystem::emit_burst(std::size_t emitter_index, std::size_t count) {
    if (emitter_index >= config_.emitters.size()) {
        fail("emit_burst emitter_index out of range");
    }
    if (count > config_.max_particles || count > kMaxEmitPerStep) {
        fail("emit_burst count exceeds capacity or per-step emission budget");
    }
    std::size_t spawned = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const Particle p = sample_emitter_particle(emitter_index);
        if (spawn_particle(p) < config_.max_particles) {
            ++spawned;
        }
    }
    return spawned;
}

void ParticleSystem::step(double dt, std::size_t substeps) {
    if (!is_finite(dt) || dt <= 0.0) {
        fail("ParticleSystem::step requires finite positive dt");
    }
    if (substeps == 0 || substeps > kMaxSubsteps) {
        fail("ParticleSystem::step substeps must be in [1, kMaxSubsteps]");
    }
    const double sub_dt = dt / static_cast<double>(substeps);

    for (std::size_t s = 0; s < substeps; ++s) {
        for (std::size_t ei = 0; ei < config_.emitters.size(); ++ei) {
            if (!config_.emitters[ei].enabled || config_.emitters[ei].rate <= 0.0) {
                continue;
            }
            impl_->emitters[ei].accumulator += config_.emitters[ei].rate * sub_dt;
            const auto to_emit = static_cast<std::size_t>(std::floor(impl_->emitters[ei].accumulator));
            if (to_emit > kMaxEmitPerStep) {
                fail("emitter rate per step exceeds kMaxEmitPerStep");
            }
            impl_->emitters[ei].accumulator -= static_cast<double>(to_emit);
            for (std::size_t k = 0; k < to_emit; ++k) {
                const Particle p = sample_emitter_particle(ei);
                (void)spawn_particle(p);
            }
        }

        for (std::size_t i = 0; i < particles_.size(); ++i) {
            Particle& p = particles_[i];
            if (!p.active) continue;

            p.age += sub_dt;
            if (p.age >= p.lifetime) {
                p.active = false;
                free_slots_.push_back(i);
                --active_count_;
                ++total_culled_;
                continue;
            }

            Vec3 accel = config_.gravity;
            for (const auto& vf : config_.vortices) {
                accel = accel + eval_vortex(vf, p.position);
            }
            for (const auto& tf : config_.turbulence) {
                accel = accel + eval_turbulence(tf, p.position, sim_time_);
            }

            p.velocity = p.velocity + accel * sub_dt;
            if (config_.linear_drag > 0.0) {
                p.velocity = p.velocity * std::exp(-(config_.linear_drag / p.mass) * sub_dt);
            }
            const Vec3 prev_pos = p.position;
            p.position = p.position + p.velocity * sub_dt;

            collisions_ += resolve_colliders(
                p.position, p.velocity, prev_pos, p.radius,
                config_.planes, config_.boxes, config_.spheres, impl_->mesh_colliders, true);
        }

        sim_time_ += sub_dt;
    }
}

std::vector<Particle> ParticleSystem::active_particles() const {
    std::vector<Particle> out;
    out.reserve(active_count_);
    for (const auto& p : particles_) {
        if (p.active) {
            out.push_back(p);
        }
    }
    return out;
}

ParticleStats ParticleSystem::stats() const noexcept {
    return ParticleStats{
        active_count_,
        config_.max_particles,
        total_emitted_,
        total_culled_,
        dropped_on_capacity_,
        collisions_,
        sim_time_
    };
}

// -----------------------------------------------------------------------------
// PBF Fluid Solver implementation
// -----------------------------------------------------------------------------

double poly6_kernel(double r, double h) {
    if (!is_finite(r) || r < 0.0 || !is_finite(h) || h <= 0.0) {
        fail("poly6_kernel requires r >= 0 and h > 0");
    }
    if (r >= h) {
        return 0.0;
    }
    const double h2 = h * h;
    const double diff = h2 - r * r;
    const double h9 = std::pow(h, 9);
    return (315.0 / (64.0 * kPi * h9)) * diff * diff * diff;
}

Vec3 spiky_kernel_gradient(Vec3 r_vec, double h) {
    if (!is_finite(r_vec) || !is_finite(h) || h <= 0.0) {
        fail("spiky_kernel_gradient requires finite r_vec and h > 0");
    }
    const double r = length(r_vec);
    if (r <= 1e-15 || r >= h) {
        return {};
    }
    const double diff = h - r;
    const double h6 = std::pow(h, 6);
    const double coeff = -45.0 / (kPi * h6) * (diff * diff) / r;
    return r_vec * coeff;
}

std::vector<Particle> make_fluid_block(
    Vec3 min_corner,
    Vec3 max_corner,
    double spacing,
    double rest_density,
    double particle_radius_ratio,
    Vec3 color) {
    if (!is_finite(min_corner) || !is_finite(max_corner) ||
        !(max_corner.x > min_corner.x && max_corner.y > min_corner.y && max_corner.z > min_corner.z) ||
        !is_finite(spacing) || spacing <= 0.0 ||
        !is_finite(rest_density) || rest_density <= 0.0 ||
        !is_finite(particle_radius_ratio) || particle_radius_ratio <= 0.0 ||
        !valid_color(color)) {
        fail("invalid make_fluid_block parameters");
    }
    const double radius = spacing * particle_radius_ratio;
    const double mass = rest_density * spacing * spacing * spacing;
    std::vector<Particle> out;
    const double ox = min_corner.x + 0.5 * spacing;
    const double oy = min_corner.y + 0.5 * spacing;
    const double oz = min_corner.z + 0.5 * spacing;
    const std::size_t nx = static_cast<std::size_t>(std::max(0.0, std::floor((max_corner.x - ox) / spacing) + 1.0));
    const std::size_t ny = static_cast<std::size_t>(std::max(0.0, std::floor((max_corner.y - oy) / spacing) + 1.0));
    const std::size_t nz = static_cast<std::size_t>(std::max(0.0, std::floor((max_corner.z - oz) / spacing) + 1.0));
    if (nx > kMaxFluidParticles || ny > kMaxFluidParticles || nz > kMaxFluidParticles ||
        nx * ny > kMaxFluidParticles || nx * ny * nz > kMaxFluidParticles) {
        fail("make_fluid_block particle count exceeds kMaxFluidParticles");
    }
    out.reserve(nx * ny * nz);
    for (std::size_t iz = 0; iz < nz; ++iz) {
        const double z = oz + static_cast<double>(iz) * spacing;
        if (z > max_corner.z - 0.5 * spacing + 1e-12) continue;
        for (std::size_t iy = 0; iy < ny; ++iy) {
            const double y = oy + static_cast<double>(iy) * spacing;
            if (y > max_corner.y - 0.5 * spacing + 1e-12) continue;
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double x = ox + static_cast<double>(ix) * spacing;
                if (x > max_corner.x - 0.5 * spacing + 1e-12) continue;
                Particle p{};
                p.position = {x, y, z};
                p.radius = radius;
                p.mass = mass;
                p.color = color;
                p.lifetime = 1e6;
                p.active = true;
                out.push_back(p);
            }
        }
    }
    return out;
}

struct FluidSolver::Impl {
    std::vector<CompiledMeshCollider> mesh_colliders{};
    SpatialHash hash{};
    std::vector<Vec3> old_pos{};
    std::vector<Vec3> pred_pos{};
    std::vector<Vec3> vel{};
    std::vector<Vec3> delta_pos{};
    std::vector<Vec3> xsph_vel{};
    std::vector<double> density{};
    std::vector<double> lambda{};
    std::vector<std::size_t> neighbor_offsets{};
    std::vector<std::size_t> neighbor_indices{};
};

FluidSolver::FluidSolver(const FluidConfig& config)
    : config_(config), impl_(new Impl()) {
    if (config_.max_particles == 0 || config_.max_particles > kMaxFluidParticles) {
        delete impl_;
        impl_ = nullptr;
        fail("FluidSolver max_particles must be in [1, kMaxFluidParticles]");
    }
    if (!is_finite(config_.rest_density) || config_.rest_density <= 0.0 ||
        !is_finite(config_.smoothing_radius) || config_.smoothing_radius <= 0.0 ||
        !is_finite(config_.particle_radius) || config_.particle_radius <= 0.0 ||
        config_.particle_radius > config_.smoothing_radius ||
        !is_finite(config_.relaxation_eps) || config_.relaxation_eps <= 0.0 ||
        !unit_interval(config_.xsph_viscosity) ||
        !is_finite(config_.tensile_k) || config_.tensile_k < 0.0 ||
        !is_finite(config_.tensile_n) || config_.tensile_n < 1.0 ||
        !is_finite(config_.tensile_dq_fraction) || config_.tensile_dq_fraction <= 0.0 ||
        config_.tensile_dq_fraction >= 1.0 ||
        !is_finite(config_.velocity_damping) || config_.velocity_damping < 0.0 ||
        config_.solver_iterations == 0 || config_.solver_iterations > kMaxSolverIterations ||
        !is_finite(config_.gravity)) {
        delete impl_;
        impl_ = nullptr;
        fail("invalid FluidConfig parameters");
    }
    try {
        validate_colliders(config_.planes, config_.boxes, config_.spheres, config_.meshes);
        rebuild_colliders();
    } catch (...) {
        delete impl_;
        impl_ = nullptr;
        throw;
    }
}

FluidSolver::~FluidSolver() {
    delete impl_;
}

FluidSolver::FluidSolver(const FluidSolver& other)
    : config_(other.config_),
      particles_(other.particles_),
      initial_count_(other.initial_count_),
      sim_time_(other.sim_time_),
      impl_(new Impl(*other.impl_)) {}

FluidSolver& FluidSolver::operator=(const FluidSolver& other) {
    if (this == &other) return *this;
    auto* next = new Impl(*other.impl_);
    delete impl_;
    config_ = other.config_;
    particles_ = other.particles_;
    initial_count_ = other.initial_count_;
    sim_time_ = other.sim_time_;
    impl_ = next;
    return *this;
}

FluidSolver::FluidSolver(FluidSolver&& other) noexcept
    : config_(std::move(other.config_)),
      particles_(std::move(other.particles_)),
      initial_count_(other.initial_count_),
      sim_time_(other.sim_time_),
      impl_(other.impl_) {
    other.impl_ = nullptr;
}

FluidSolver& FluidSolver::operator=(FluidSolver&& other) noexcept {
    if (this == &other) return *this;
    delete impl_;
    config_ = std::move(other.config_);
    particles_ = std::move(other.particles_);
    initial_count_ = other.initial_count_;
    sim_time_ = other.sim_time_;
    impl_ = other.impl_;
    other.impl_ = nullptr;
    return *this;
}

void FluidSolver::rebuild_colliders() {
    impl_->mesh_colliders.resize(config_.meshes.size());
    for (std::size_t i = 0; i < config_.meshes.size(); ++i) {
        impl_->mesh_colliders[i].bvh.build_from_mesh(config_.meshes[i].mesh);
        impl_->mesh_colliders[i].restitution = config_.meshes[i].restitution;
        impl_->mesh_colliders[i].friction = config_.meshes[i].friction;
        impl_->mesh_colliders[i].single_sided = config_.meshes[i].single_sided;
    }
}

void FluidSolver::set_particles(std::vector<Particle> particles) {
    if (particles.size() > config_.max_particles) {
        fail("FluidSolver particle count exceeds max_particles budget");
    }
    for (auto& p : particles) {
        validate_particle_record(p);
        p.active = true;
    }
    particles_ = std::move(particles);
    initial_count_ = particles_.size();
    sim_time_ = 0.0;
}

void FluidSolver::add_particles(std::span<const Particle> particles) {
    if (particles.size() > config_.max_particles - particles_.size()) {
        fail("FluidSolver add_particles exceeds max_particles budget");
    }
    for (const auto& p : particles) {
        validate_particle_record(p);
        Particle copy = p;
        copy.active = true;
        particles_.push_back(copy);
    }
    initial_count_ = particles_.size();
}

void FluidSolver::clear() {
    particles_.clear();
    initial_count_ = 0;
    sim_time_ = 0.0;
}

FluidMetrics FluidSolver::metrics() const {
    FluidMetrics m{};
    const std::size_t n = particles_.size();
    m.particle_count = n;
    m.initial_particle_count = initial_count_;
    m.count_conserved = (n == initial_count_);
    m.sim_time = sim_time_;
    if (n == 0) {
        return m;
    }

    const double h = config_.smoothing_radius;
    const double h2 = h * h;
    const double poly6_c = 315.0 / (64.0 * kPi * std::pow(h, 9));
    const double w_self = poly6_c * std::pow(h2, 3);
    const double rho0 = config_.rest_density;

    std::vector<Vec3> pos(n);
    for (std::size_t i = 0; i < n; ++i) {
        pos[i] = particles_[i].position;
    }
    SpatialHash hash;
    hash.build(pos, h);

    double sum_rho = 0.0;
    double sum_err = 0.0;
    double sum_raw = 0.0;
    double min_rho = 1e300;
    double max_rho = 0.0;
    double max_err = 0.0;
    double max_raw = 0.0;
    double max_pen = 0.0;
    double ke = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        const Particle& pi = particles_[i];
        double rho = pi.mass * w_self;
        hash.query_particle(i, [&](std::size_t j) {
            if (j == i) return;
            const Vec3 d = pi.position - particles_[j].position;
            const double r2 = length_sq(d);
            if (r2 < h2) {
                const double diff = h2 - r2;
                rho += particles_[j].mass * poly6_c * diff * diff * diff;
            }
        });
        const double comp_err = std::max(0.0, rho / rho0 - 1.0);
        const double raw_err = std::abs(rho / rho0 - 1.0);
        sum_rho += rho;
        sum_err += comp_err;
        sum_raw += raw_err;
        min_rho = std::min(min_rho, rho);
        max_rho = std::max(max_rho, rho);
        max_err = std::max(max_err, comp_err);
        max_raw = std::max(max_raw, raw_err);
        ke += 0.5 * pi.mass * length_sq(pi.velocity);

        const double rad = std::min(pi.radius, config_.particle_radius);
        const double pen = max_collider_penetration(
            pi.position, rad, config_.planes, config_.boxes, config_.spheres, impl_->mesh_colliders);
        max_pen = std::max(max_pen, pen);
    }

    const double inv_n = 1.0 / static_cast<double>(n);
    m.avg_density = sum_rho * inv_n;
    m.min_density = min_rho;
    m.max_density = max_rho;
    m.avg_density_error = sum_err * inv_n;
    m.max_density_error = max_err;
    m.avg_raw_density_error = sum_raw * inv_n;
    m.max_raw_density_error = max_raw;
    m.max_boundary_penetration = max_pen;
    m.kinetic_energy = ke;
    return m;
}

FluidMetrics FluidSolver::step(double dt, std::size_t substeps) {
    if (!is_finite(dt) || dt <= 0.0) {
        fail("FluidSolver::step requires finite positive dt");
    }
    if (substeps == 0 || substeps > kMaxSubsteps) {
        fail("FluidSolver::step substeps must be in [1, kMaxSubsteps]");
    }
    const std::size_t n = particles_.size();
    if (n == 0) {
        sim_time_ += dt;
        return metrics();
    }

    const double sub_dt = dt / static_cast<double>(substeps);
    const double h = config_.smoothing_radius;
    const double h2 = h * h;
    const double rho0 = config_.rest_density;
    const double poly6_c = 315.0 / (64.0 * kPi * std::pow(h, 9));
    const double spiky_c = -45.0 / (kPi * std::pow(h, 6));
    const double w_self = poly6_c * std::pow(h2, 3);
    const double dq = config_.tensile_dq_fraction * h;
    const double w_dq = poly6_kernel(dq, h);
    const double eps_scaled = config_.relaxation_eps / h2;
    const double scorr_scale = config_.tensile_k * h2;

    auto spiky_grad = [&](Vec3 r_vec, std::size_t i, std::size_t j) noexcept -> Vec3 {
        const double r = length(r_vec);
        if (r >= h) return {};
        if (r <= 1e-12 * h) {
            // Deterministic tie-break direction for nearly coincident particles.
            const std::uint64_t key = (static_cast<std::uint64_t>(i) * 2654435761ULL) ^
                                      static_cast<std::uint64_t>(j);
            const double sign = (i < j) ? 1.0 : -1.0;
            const Vec3 dir = safe_normalize({
                sign * (1.0 + static_cast<double>(key & 7U) * 0.1),
                sign * (0.5 + static_cast<double>((key >> 3) & 7U) * 0.1),
                sign * (0.25 + static_cast<double>((key >> 6) & 7U) * 0.1)
            });
            return dir * (spiky_c * h * h);
        }
        const double diff = h - r;
        return r_vec * (spiky_c * diff * diff / r);
    };

    impl_->old_pos.resize(n);
    impl_->pred_pos.resize(n);
    impl_->vel.resize(n);
    impl_->delta_pos.resize(n);
    impl_->xsph_vel.resize(n);
    impl_->density.resize(n);
    impl_->lambda.resize(n);
    impl_->neighbor_offsets.resize(n + 1);

    for (std::size_t s = 0; s < substeps; ++s) {
        for (std::size_t i = 0; i < n; ++i) {
            impl_->old_pos[i] = particles_[i].position;
            Vec3 v = particles_[i].velocity + config_.gravity * sub_dt;
            if (config_.velocity_damping > 0.0) {
                v = v * std::exp(-config_.velocity_damping * sub_dt);
            }
            impl_->vel[i] = v;
            Vec3 p_pred = impl_->old_pos[i] + v * sub_dt;
            const double rad = std::min(particles_[i].radius, config_.particle_radius);
            (void)resolve_colliders(
                p_pred, v, impl_->old_pos[i], rad,
                config_.planes, config_.boxes, config_.spheres, impl_->mesh_colliders, false);
            impl_->pred_pos[i] = p_pred;
        }

        // Build neighbor list once per substep.
        impl_->hash.build(impl_->pred_pos, h);
        impl_->neighbor_indices.clear();
        for (std::size_t i = 0; i < n; ++i) {
            impl_->neighbor_offsets[i] = impl_->neighbor_indices.size();
            const Vec3 pi = impl_->pred_pos[i];
            impl_->hash.query_particle(i, [&](std::size_t j) {
                if (j == i) return;
                if (length_sq(pi - impl_->pred_pos[j]) < h2) {
                    impl_->neighbor_indices.push_back(j);
                }
            });
        }
        impl_->neighbor_offsets[n] = impl_->neighbor_indices.size();

        for (std::size_t iter = 0; iter < config_.solver_iterations; ++iter) {
            for (std::size_t i = 0; i < n; ++i) {
                const double mi = particles_[i].mass;
                const Vec3 pi = impl_->pred_pos[i];
                double rho_i = mi * w_self;
                Vec3 grad_i{};
                double sum_grad_other_sq = 0.0;

                const std::size_t beg = impl_->neighbor_offsets[i];
                const std::size_t end = impl_->neighbor_offsets[i + 1];
                for (std::size_t k = beg; k < end; ++k) {
                    const std::size_t j = impl_->neighbor_indices[k];
                    const Vec3 r_vec = pi - impl_->pred_pos[j];
                    const double r2 = length_sq(r_vec);
                    if (r2 < h2) {
                        const double mj = particles_[j].mass;
                        const double diff = h2 - r2;
                        rho_i += mj * poly6_c * diff * diff * diff;
                        const Vec3 gw = spiky_grad(r_vec, i, j);
                        const Vec3 grad_j = gw * (-mj / rho0);
                        sum_grad_other_sq += length_sq(grad_j);
                        grad_i = grad_i + gw * (mj / rho0);
                    }
                }
                impl_->density[i] = rho_i;
                const double ci = std::max(0.0, rho_i / rho0 - 1.0);
                if (ci > 0.0) {
                    const double denom = length_sq(grad_i) + sum_grad_other_sq + eps_scaled;
                    impl_->lambda[i] = -ci / denom;
                } else {
                    impl_->lambda[i] = 0.0;
                }
            }

            for (std::size_t i = 0; i < n; ++i) {
                const Vec3 pi = impl_->pred_pos[i];
                Vec3 dp{};
                const std::size_t beg = impl_->neighbor_offsets[i];
                const std::size_t end = impl_->neighbor_offsets[i + 1];
                for (std::size_t k = beg; k < end; ++k) {
                    const std::size_t j = impl_->neighbor_indices[k];
                    const Vec3 r_vec = pi - impl_->pred_pos[j];
                    const double r2 = length_sq(r_vec);
                    if (r2 < h2) {
                        const double diff = h2 - r2;
                        const double wij = poly6_c * diff * diff * diff;
                        double scorr = 0.0;
                        if (scorr_scale > 0.0 && (impl_->lambda[i] + impl_->lambda[j]) < 0.0) {
                            scorr = -scorr_scale * std::pow(wij / w_dq, config_.tensile_n);
                        }
                        const Vec3 gw = spiky_grad(r_vec, i, j);
                        dp = dp + gw * ((impl_->lambda[i] + impl_->lambda[j] + scorr) * (particles_[j].mass / rho0));
                    }
                }
                impl_->delta_pos[i] = dp;
            }

            for (std::size_t i = 0; i < n; ++i) {
                Vec3 p_new = impl_->pred_pos[i] + impl_->delta_pos[i];
                const double rad = std::min(particles_[i].radius, config_.particle_radius);
                Vec3 dummy_v = impl_->vel[i];
                (void)resolve_colliders(
                    p_new, dummy_v, impl_->old_pos[i], rad,
                    config_.planes, config_.boxes, config_.spheres, impl_->mesh_colliders, false);
                impl_->pred_pos[i] = p_new;
            }
        }

        const double inv_dt = 1.0 / sub_dt;
        for (std::size_t i = 0; i < n; ++i) {
            impl_->vel[i] = (impl_->pred_pos[i] - impl_->old_pos[i]) * inv_dt;
            particles_[i].position = impl_->pred_pos[i];
        }

        if (config_.xsph_viscosity > 0.0) {
            for (std::size_t i = 0; i < n; ++i) {
                double rho_i = particles_[i].mass * w_self;
                const Vec3 pi = impl_->pred_pos[i];
                const std::size_t beg = impl_->neighbor_offsets[i];
                const std::size_t end = impl_->neighbor_offsets[i + 1];
                for (std::size_t k = beg; k < end; ++k) {
                    const std::size_t j = impl_->neighbor_indices[k];
                    const double r2 = length_sq(pi - impl_->pred_pos[j]);
                    if (r2 < h2) {
                        const double diff = h2 - r2;
                        rho_i += particles_[j].mass * poly6_c * diff * diff * diff;
                    }
                }
                impl_->density[i] = std::max(rho_i, 1e-6);
            }
            for (std::size_t i = 0; i < n; ++i) {
                Vec3 dv{};
                const Vec3 pi = impl_->pred_pos[i];
                const std::size_t beg = impl_->neighbor_offsets[i];
                const std::size_t end = impl_->neighbor_offsets[i + 1];
                for (std::size_t k = beg; k < end; ++k) {
                    const std::size_t j = impl_->neighbor_indices[k];
                    const double r2 = length_sq(pi - impl_->pred_pos[j]);
                    if (r2 < h2) {
                        const double diff = h2 - r2;
                        const double wij = poly6_c * diff * diff * diff;
                        const double w_norm = particles_[j].mass / impl_->density[j];
                        dv = dv + (impl_->vel[j] - impl_->vel[i]) * (w_norm * wij);
                    }
                }
                particles_[i].velocity = impl_->vel[i] + dv * config_.xsph_viscosity;
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                particles_[i].velocity = impl_->vel[i];
            }
        }

        sim_time_ += sub_dt;
    }

    return metrics();
}

// -----------------------------------------------------------------------------
// Cloth-Fluid Coupling implementation
// -----------------------------------------------------------------------------

ClothCouplingResult couple_cloth_fluid(
    std::span<Particle> particles,
    const ClothMeshView& cloth,
    const ClothFluidConfig& config,
    double dt) {
    if (!is_finite(dt) || dt <= 0.0) {
        fail("couple_cloth_fluid requires finite positive dt");
    }
    if (!is_finite(config.fluid_density) || config.fluid_density <= 0.0 ||
        !is_finite(config.drag_coefficient) || config.drag_coefficient < 0.0 ||
        !is_finite(config.buoyancy_scale) || config.buoyancy_scale < 0.0 ||
        !is_finite(config.coupling_radius) || config.coupling_radius <= 0.0 ||
        !unit_interval(config.restitution) || !unit_interval(config.friction) ||
        !is_finite(config.gravity)) {
        fail("invalid ClothFluidConfig parameters");
    }
    const std::size_t nverts = cloth.positions.size();
    if (cloth.velocities.size() != nverts || cloth.inv_masses.size() != nverts ||
        cloth.indices.size() % 3 != 0 || cloth.indices.size() / 3 > kMaxMeshTriangles ||
        !is_finite(cloth.thickness) || cloth.thickness <= 0.0) {
        fail("invalid ClothMeshView buffers or thickness");
    }
    for (std::size_t i = 0; i < nverts; ++i) {
        if (!is_finite(cloth.positions[i]) || !is_finite(cloth.velocities[i]) ||
            !is_finite(cloth.inv_masses[i]) || cloth.inv_masses[i] < 0.0) {
            fail("cloth mesh contains non-finite attributes or negative inv_mass");
        }
    }
    for (const auto idx : cloth.indices) {
        if (idx >= nverts) {
            fail("cloth mesh triangle index out of range");
        }
    }

    ClothCouplingResult out{};
    out.vertex_forces.assign(nverts, {});
    out.vertex_drag_forces.assign(nverts, {});
    out.vertex_buoyancy_forces.assign(nverts, {});
    out.vertex_contact_forces.assign(nverts, {});

    std::vector<std::size_t> active_map;
    std::vector<Vec3> active_pos;
    active_map.reserve(particles.size());
    active_pos.reserve(particles.size());
    Vec3 momentum_before{};
    double max_p_radius = 0.0;
    for (std::size_t i = 0; i < particles.size(); ++i) {
        if (!particles[i].active) continue;
        validate_particle_record(particles[i]);
        active_map.push_back(i);
        active_pos.push_back(particles[i].position);
        momentum_before = momentum_before + particles[i].velocity * particles[i].mass;
        max_p_radius = std::max(max_p_radius, particles[i].radius);
    }

    if (nverts == 0 || cloth.indices.empty() || active_map.empty()) {
        return out;
    }

    const double R = config.coupling_radius;
    const double R2 = R * R;
    const double poly6_c = 315.0 / (64.0 * kPi * std::pow(R, 9));

    SpatialHash p_hash;
    p_hash.build(active_pos, std::max(R, cloth.thickness + max_p_radius));

    std::vector<Vec3> pending_particle_drag_impulse(particles.size());
    std::vector<std::size_t> candidate_ids;
    std::vector<double> candidate_weights;
    std::vector<double> candidate_rho_contrib;

    const std::size_t ntri = cloth.indices.size() / 3;
    for (std::size_t f = 0; f < ntri; ++f) {
        const std::uint32_t i0 = cloth.indices[3 * f + 0];
        const std::uint32_t i1 = cloth.indices[3 * f + 1];
        const std::uint32_t i2 = cloth.indices[3 * f + 2];
        const Vec3 p0 = cloth.positions[i0];
        const Vec3 p1 = cloth.positions[i1];
        const Vec3 p2 = cloth.positions[i2];
        const Vec3 cr = cross(p1 - p0, p2 - p0);
        const double area2 = length(cr);
        if (area2 <= 1e-18) continue;
        const double area = 0.5 * area2;
        const Vec3 n_face = cr * (1.0 / area2);
        const Vec3 v_cloth = (cloth.velocities[i0] + cloth.velocities[i1] + cloth.velocities[i2]) * (1.0 / 3.0);

        const Vec3 qmin{std::min({p0.x, p1.x, p2.x}) - R, std::min({p0.y, p1.y, p2.y}) - R, std::min({p0.z, p1.z, p2.z}) - R};
        const Vec3 qmax{std::max({p0.x, p1.x, p2.x}) + R, std::max({p0.y, p1.y, p2.y}) + R, std::max({p0.z, p1.z, p2.z}) + R};

        candidate_ids.clear();
        candidate_weights.clear();
        candidate_rho_contrib.clear();
        double w_sum = 0.0;
        double local_rho = 0.0;
        Vec3 v_fluid_weighted{};

        p_hash.query_box(qmin, qmax, [&](std::size_t ai) {
            const std::size_t pi_idx = active_map[ai];
            const Particle& pt = particles[pi_idx];
            const ClosestTriResult cp = closest_point_on_triangle(pt.position, p0, p1, p2);
            if (cp.dist_sq <= R2) {
                const double t = 1.0 - cp.dist_sq / R2;
                const double w = t * t;
                const double diff = R2 - cp.dist_sq;
                const double rho_c = pt.mass * poly6_c * diff * diff * diff;
                candidate_ids.push_back(pi_idx);
                candidate_weights.push_back(w);
                candidate_rho_contrib.push_back(rho_c);
                w_sum += w;
                local_rho += rho_c;
                v_fluid_weighted = v_fluid_weighted + pt.velocity * w;
            }
        });

        if (w_sum <= 0.0) {
            continue;
        }
        ++out.wetted_triangles;
        const Vec3 v_fluid = v_fluid_weighted * (1.0 / w_sum);
        const double rho_eff = std::min(config.fluid_density, local_rho);
        const Vec3 v_rel = v_fluid - v_cloth;
        const double v_rel_mag = length(v_rel);

        // Hydrodynamic drag force.
        Vec3 f_drag{};
        if (v_rel_mag > 1e-12 && config.drag_coefficient > 0.0) {
            const double proj_factor = std::max(0.15, std::abs(dot(v_rel * (1.0 / v_rel_mag), n_face)));
            f_drag = v_rel * (0.5 * rho_eff * config.drag_coefficient * area * proj_factor * v_rel_mag);
            if (config.apply_two_way_drag_reaction) {
                // Bound single-step momentum transfer to 35% of local wetted fluid momentum for stability.
                double m_local = 0.0;
                for (std::size_t idx : candidate_ids) {
                    m_local += particles[idx].mass;
                }
                const double max_imp = 0.35 * m_local * v_rel_mag;
                const double f_mag = length(f_drag);
                if (f_mag * dt > max_imp && f_mag > 0.0) {
                    f_drag = f_drag * (max_imp / (f_mag * dt));
                }
                const Vec3 react_imp = f_drag * (-dt);
                for (std::size_t k = 0; k < candidate_ids.size(); ++k) {
                    const double frac = candidate_weights[k] / w_sum;
                    pending_particle_drag_impulse[candidate_ids[k]] =
                        pending_particle_drag_impulse[candidate_ids[k]] + react_imp * frac;
                }
            }
        }

        // Archimedes buoyancy force opposing gravity.
        const double displaced_vol = area * (2.0 * cloth.thickness);
        const Vec3 f_buoy = config.gravity * (-rho_eff * displaced_vol * config.buoyancy_scale);

        const Vec3 f_drag_third = f_drag * (1.0 / 3.0);
        const Vec3 f_buoy_third = f_buoy * (1.0 / 3.0);
        for (std::uint32_t vid : {i0, i1, i2}) {
            out.vertex_drag_forces[vid] = out.vertex_drag_forces[vid] + f_drag_third;
            out.vertex_buoyancy_forces[vid] = out.vertex_buoyancy_forces[vid] + f_buoy_third;
        }
        out.net_cloth_drag_impulse = out.net_cloth_drag_impulse + f_drag * dt;
        out.net_cloth_buoyancy_impulse = out.net_cloth_buoyancy_impulse + f_buoy * dt;
    }

    if (config.apply_two_way_drag_reaction) {
        for (std::size_t idx : active_map) {
            particles[idx].velocity =
                particles[idx].velocity + pending_particle_drag_impulse[idx] * (1.0 / particles[idx].mass);
        }
    }

    // Phase B: Reflect colliding particles off cloth triangles with exact impulse exchange.
    TriangleBvh cloth_bvh;
    cloth_bvh.build(cloth.positions, cloth.indices);
    const double inv_dt = 1.0 / dt;

    for (std::size_t idx : active_map) {
        Particle& p = particles[idx];
        const double contact_r = p.radius + cloth.thickness;
        const Vec3 qmin{p.position.x - contact_r, p.position.y - contact_r, p.position.z - contact_r};
        const Vec3 qmax{p.position.x + contact_r, p.position.y + contact_r, p.position.z + contact_r};

        bool found = false;
        double best_d2 = contact_r * contact_r;
        ClosestTriResult best_cp{};
        TriData best_tri{};

        cloth_bvh.query_aabb(qmin, qmax, [&](std::uint32_t, const TriData& td) {
            const ClosestTriResult cp = closest_point_on_triangle(p.position, td.a, td.b, td.c);
            if (cp.dist_sq < best_d2) {
                best_d2 = cp.dist_sq;
                best_cp = cp;
                best_tri = td;
                found = true;
            }
        });

        if (!found) continue;
        const double d = std::sqrt(best_d2);
        const Vec3 n = (d > 1e-12) ? ((p.position - best_cp.point) * (1.0 / d)) : best_tri.face_normal;
        p.position = best_cp.point + n * contact_r;

        const double w0 = best_cp.barycentric.x;
        const double w1 = best_cp.barycentric.y;
        const double w2 = best_cp.barycentric.z;
        const Vec3 v_cloth = cloth.velocities[best_tri.i0] * w0 +
                             cloth.velocities[best_tri.i1] * w1 +
                             cloth.velocities[best_tri.i2] * w2;
        const Vec3 v_rel = p.velocity - v_cloth;
        const double vn = dot(v_rel, n);
        if (vn < 0.0) {
            const double wp = 1.0 / p.mass;
            const double wc = w0 * w0 * cloth.inv_masses[best_tri.i0] +
                              w1 * w1 * cloth.inv_masses[best_tri.i1] +
                              w2 * w2 * cloth.inv_masses[best_tri.i2];
            const double denom = wp + wc;
            const double jn = -(1.0 + config.restitution) * vn / denom;
            Vec3 impulse = n * jn;

            const Vec3 vt = v_rel - n * vn;
            const double vt_mag = length(vt);
            if (vt_mag > 1e-12 && config.friction > 0.0) {
                const double jt_mag = std::min(config.friction * jn, vt_mag / denom);
                impulse = impulse - vt * (jt_mag / vt_mag);
            }

            p.velocity = p.velocity + impulse * wp;
            const Vec3 f_react = impulse * (-inv_dt);
            out.vertex_contact_forces[best_tri.i0] = out.vertex_contact_forces[best_tri.i0] + f_react * w0;
            out.vertex_contact_forces[best_tri.i1] = out.vertex_contact_forces[best_tri.i1] + f_react * w1;
            out.vertex_contact_forces[best_tri.i2] = out.vertex_contact_forces[best_tri.i2] + f_react * w2;
            out.net_cloth_contact_impulse = out.net_cloth_contact_impulse - impulse;
            ++out.reflected_particles;
        }
    }

    for (std::size_t i = 0; i < nverts; ++i) {
        out.vertex_forces[i] = out.vertex_drag_forces[i] +
                               out.vertex_buoyancy_forces[i] +
                               out.vertex_contact_forces[i];
    }

    Vec3 momentum_after{};
    for (std::size_t idx : active_map) {
        momentum_after = momentum_after + particles[idx].velocity * particles[idx].mass;
    }
    out.net_particle_impulse = momentum_after - momentum_before;
    return out;
}

// -----------------------------------------------------------------------------
// Fracture & Dust implementation
// -----------------------------------------------------------------------------

Mesh make_box_mesh(Vec3 min_corner, Vec3 max_corner, std::size_t material) {
    if (!is_finite(min_corner) || !is_finite(max_corner) ||
        !(max_corner.x > min_corner.x && max_corner.y > min_corner.y && max_corner.z > min_corner.z)) {
        fail("make_box_mesh requires min_corner < max_corner with finite coordinates");
    }
    Mesh m;
    m.name = "box";
    m.material = material;
    m.vertices.resize(8);
    for (unsigned c = 0; c < 8; ++c) {
        m.vertices[c].position = {
            (c & 1U) ? max_corner.x : min_corner.x,
            (c & 2U) ? max_corner.y : min_corner.y,
            (c & 4U) ? max_corner.z : min_corner.z
        };
        m.vertices[c].uv = {(c & 1U) ? 1.0 : 0.0, (c & 2U) ? 1.0 : 0.0};
    }
    // Outward CCW faces on RH +Y up box corners.
    const std::array<std::array<std::uint32_t, 4>, 6> quads{{
        {0, 4, 6, 2}, // -X
        {1, 3, 7, 5}, // +X
        {0, 1, 5, 4}, // -Y
        {2, 6, 7, 3}, // +Y
        {0, 2, 3, 1}, // -Z
        {4, 5, 7, 6}  // +Z
    }};
    m.indices.reserve(36);
    for (const auto& q : quads) {
        m.indices.insert(m.indices.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
    }
    return m;
}

double mesh_signed_volume(const Mesh& mesh) {
    validate_mesh_basic(mesh, "invalid mesh for volume calculation");
    Vec3 dummy{};
    return mesh_centroid_and_volume(mesh, dummy);
}

bool is_mesh_watertight(const Mesh& mesh, double tolerance) {
    if (!is_finite(tolerance) || tolerance <= 0.0) {
        fail("is_mesh_watertight tolerance must be finite and positive");
    }
    return inspect_mesh_topology(mesh, tolerance).watertight();
}

std::pair<Mesh, Mesh> split_mesh_by_plane(
    const Mesh& mesh,
    Vec3 plane_point,
    Vec3 plane_normal,
    double tolerance) {
    if (!is_finite(plane_point) || !is_finite(tolerance) || tolerance <= 0.0) {
        fail("invalid split_mesh_by_plane parameters");
    }
    const Vec3 unit_n = require_unit(plane_normal, "invalid split plane normal");
    const Mesh closed = prepare_watertight_mesh(mesh, tolerance);
    auto neg = clip_halfspace(closed, plane_point, unit_n, tolerance);
    auto pos = clip_halfspace(closed, plane_point, unit_n * -1.0, tolerance);
    auto clean_half = [&](Mesh& hm) {
        if (hm.indices.empty()) return;
        const auto t = inspect_mesh_topology(hm, tolerance);
        const Vec3 ext = t.bounds.max - t.bounds.min;
        const double sc = std::max({ext.x, ext.y, ext.z, 1e-6});
        simplify_coplanar_patches(hm, nullptr, tolerance);
        clean_fracture_mesh(
            hm, nullptr,
            std::max(tolerance * 20.0, std::min(5e-6, 1e-3 * sc)),
            std::max(tolerance * 15.0, std::min(2e-6, 5e-4 * sc)));
    };
    clean_half(neg.mesh);
    clean_half(pos.mesh);
    return {std::move(neg.mesh), std::move(pos.mesh)};
}

FractureResult fracture_voronoi(const Mesh& closed_mesh, const FractureConfig& config) {
    validate_fracture_config(config);
    const Mesh base = prepare_watertight_mesh(closed_mesh, config.snap_tolerance);
    const auto top = inspect_mesh_topology(base, config.snap_tolerance);
    const double input_vol = top.signed_volume;

    FractureResult out{};
    if (config.impact_impulse <= config.impulse_threshold) {
        out.fractured = false;
        std::vector<std::vector<bool>> no_caps(1, std::vector<bool>(base.indices.size() / 3, false));
        std::vector<Mesh> intact{base};
        FractureConfig zero_dust = config;
        zero_dust.dust_count = 0;
        finalize_fracture_result(out, base, input_vol, config.total_mass,
                                 std::move(intact), std::move(no_caps), zero_dust, config.snap_tolerance);
        return out;
    }

    out.fractured = true;
    const Vec3 bmin = top.bounds.min;
    const Vec3 bmax = top.bounds.max;
    const Vec3 ext = bmax - bmin;
    const double scale = std::max({ext.x, ext.y, ext.z, 1e-6});
    const double min_site_sep2 = (1e-4 * scale) * (1e-4 * scale);

    const Vec3 clamped_impact{
        std::clamp(config.impact_point.x, bmin.x, bmax.x),
        std::clamp(config.impact_point.y, bmin.y, bmax.y),
        std::clamp(config.impact_point.z, bmin.z, bmax.z)
    };

    Rng rng(config.seed);
    std::vector<Vec3> sites;
    sites.reserve(config.num_fragments);
    std::size_t attempts = 0;
    const std::size_t max_attempts = config.num_fragments * 128;

    while (sites.size() < config.num_fragments && attempts < max_attempts) {
        ++attempts;
        Vec3 cand{};
        const bool use_bias = (rng.uniform01() < config.impact_bias * 0.7);
        if (use_bias) {
            cand = {
                std::clamp(clamped_impact.x + rng.uniform(-0.35, 0.35) * ext.x, bmin.x + 1e-5 * ext.x, bmax.x - 1e-5 * ext.x),
                std::clamp(clamped_impact.y + rng.uniform(-0.35, 0.35) * ext.y, bmin.y + 1e-5 * ext.y, bmax.y - 1e-5 * ext.y),
                std::clamp(clamped_impact.z + rng.uniform(-0.35, 0.35) * ext.z, bmin.z + 1e-5 * ext.z, bmax.z - 1e-5 * ext.z)
            };
        } else {
            cand = {
                bmin.x + rng.uniform(0.02, 0.98) * ext.x,
                bmin.y + rng.uniform(0.02, 0.98) * ext.y,
                bmin.z + rng.uniform(0.02, 0.98) * ext.z
            };
        }
        bool too_close = false;
        for (const auto& s : sites) {
            if (length_sq(cand - s) < min_site_sep2) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;
        if (point_inside_closed_mesh(cand, base) || attempts > max_attempts / 2) {
            sites.push_back(cand);
        }
    }

    if (sites.size() < 2) {
        sites.clear();
        const Vec3 mid = (bmin + bmax) * 0.5;
        sites.push_back(mid - ext * 0.2);
        sites.push_back(mid + ext * 0.2);
    }

    std::vector<Mesh> raw_shards;
    std::vector<std::vector<bool>> raw_caps;

    for (std::size_t i = 0; i < sites.size(); ++i) {
        Mesh cell = base;
        std::vector<bool> cell_caps(base.indices.size() / 3, false);

        for (std::size_t j = 0; j < sites.size(); ++j) {
            if (i == j || cell.indices.empty()) continue;
            const Vec3 delta = sites[j] - sites[i];
            const Vec3 unit_n = safe_normalize(delta);
            const Vec3 mid = (sites[i] + sites[j]) * 0.5;

            // Quick AABB rejection: if all mesh corners satisfy dot(c - mid, unit_n) <= -tol, skip.
            const auto cell_top = inspect_mesh_topology(cell, config.snap_tolerance);
            double max_sd = -1e300;
            for (unsigned c = 0; c < 8; ++c) {
                const Vec3 corner{
                    (c & 1U) ? cell_top.bounds.max.x : cell_top.bounds.min.x,
                    (c & 2U) ? cell_top.bounds.max.y : cell_top.bounds.min.y,
                    (c & 4U) ? cell_top.bounds.max.z : cell_top.bounds.min.z
                };
                max_sd = std::max(max_sd, dot(corner - mid, unit_n));
            }
            if (max_sd <= -config.snap_tolerance) {
                continue;
            }

            std::vector<bool> next_caps;
            auto clipped = clip_halfspace(cell, mid, unit_n, config.snap_tolerance, &cell_caps, &next_caps);
            cell = std::move(clipped.mesh);
            cell_caps = std::move(next_caps);
            if (!cell.indices.empty()) {
                simplify_coplanar_patches(cell, &cell_caps, config.snap_tolerance);
                clean_fracture_mesh(
                    cell, &cell_caps,
                    std::max(config.snap_tolerance, 1e-8),
                    std::max(config.snap_tolerance, 1e-8));
            }
        }

        if (cell.indices.empty()) continue;

        const double shard_min_edge = std::max(config.snap_tolerance * 40.0, std::min(5e-6, 1e-3 * scale));
        const double shard_min_alt = std::max(config.snap_tolerance * 20.0, std::min(2e-6, 5e-4 * scale));

        auto comps = split_connected_components(cell, cell_caps);
        if (raw_shards.size() + comps.size() + (sites.size() - 1 - i) <= config.max_fragments) {
            for (auto& [comp_mesh, comp_caps] : comps) {
                simplify_coplanar_patches(comp_mesh, &comp_caps, config.snap_tolerance);
                clean_fracture_mesh(comp_mesh, &comp_caps, shard_min_edge, shard_min_alt);
                if (mesh_signed_volume(comp_mesh) > 1e-9 * input_vol) {
                    raw_shards.push_back(std::move(comp_mesh));
                    raw_caps.push_back(std::move(comp_caps));
                }
            }
        } else if (mesh_signed_volume(cell) > 1e-9 * input_vol) {
            simplify_coplanar_patches(cell, &cell_caps, config.snap_tolerance);
            clean_fracture_mesh(cell, &cell_caps, shard_min_edge, shard_min_alt);
            if (mesh_signed_volume(cell) > 1e-9 * input_vol) {
                raw_shards.push_back(std::move(cell));
                raw_caps.push_back(std::move(cell_caps));
            }
        }
    }

    finalize_fracture_result(out, base, input_vol, config.total_mass,
                             std::move(raw_shards), std::move(raw_caps), config, config.snap_tolerance);
    return out;
}

FractureResult fracture_by_planes(
    const Mesh& closed_mesh,
    std::span<const CuttingPlane> planes,
    const FractureConfig& config) {
    validate_fracture_config(config);
    if (planes.empty() || planes.size() > kMaxFractureFragments) {
        fail("fracture_by_planes requires 1..kMaxFractureFragments cutting planes");
    }
    for (const auto& pl : planes) {
        if (!is_finite(pl.point)) fail("invalid cutting plane point");
        (void)require_unit(pl.normal, "invalid cutting plane normal");
    }
    const Mesh base = prepare_watertight_mesh(closed_mesh, config.snap_tolerance);
    const auto top = inspect_mesh_topology(base, config.snap_tolerance);
    const double input_vol = top.signed_volume;
    const Vec3 b_ext = top.bounds.max - top.bounds.min;
    const double scale = std::max({b_ext.x, b_ext.y, b_ext.z, 1e-6});
    const double shard_min_edge = std::max(config.snap_tolerance * 40.0, std::min(5e-6, 1e-3 * scale));
    const double shard_min_alt = std::max(config.snap_tolerance * 20.0, std::min(2e-6, 5e-4 * scale));

    FractureResult out{};
    if (config.impact_impulse <= config.impulse_threshold) {
        out.fractured = false;
        std::vector<std::vector<bool>> no_caps(1, std::vector<bool>(base.indices.size() / 3, false));
        std::vector<Mesh> intact{base};
        FractureConfig zero_dust = config;
        zero_dust.dust_count = 0;
        finalize_fracture_result(out, base, input_vol, config.total_mass,
                                 std::move(intact), std::move(no_caps), zero_dust, config.snap_tolerance);
        return out;
    }

    out.fractured = true;
    std::vector<Mesh> raw_shards{base};
    std::vector<std::vector<bool>> raw_caps{std::vector<bool>(base.indices.size() / 3, false)};

    for (const auto& pl : planes) {
        const Vec3 unit_n = safe_normalize(pl.normal);
        std::vector<Mesh> next_shards;
        std::vector<std::vector<bool>> next_caps;
        for (std::size_t i = 0; i < raw_shards.size(); ++i) {
            if (next_shards.size() + (raw_shards.size() - i) >= config.max_fragments) {
                next_shards.push_back(std::move(raw_shards[i]));
                next_caps.push_back(std::move(raw_caps[i]));
                continue;
            }
            std::vector<bool> neg_c, pos_c;
            auto neg = clip_halfspace(raw_shards[i], pl.point, unit_n, config.snap_tolerance, &raw_caps[i], &neg_c);
            auto pos = clip_halfspace(raw_shards[i], pl.point, unit_n * -1.0, config.snap_tolerance, &raw_caps[i], &pos_c);

            auto push_side = [&](Mesh&& m, std::vector<bool>&& caps) {
                if (m.indices.empty()) return;
                simplify_coplanar_patches(m, &caps, config.snap_tolerance);
                clean_fracture_mesh(m, &caps, shard_min_edge, shard_min_alt);
                auto comps = split_connected_components(m, caps);
                if (next_shards.size() + comps.size() <= config.max_fragments) {
                    for (auto& [cm, cc] : comps) {
                        simplify_coplanar_patches(cm, &cc, config.snap_tolerance);
                        clean_fracture_mesh(cm, &cc, shard_min_edge, shard_min_alt);
                        if (mesh_signed_volume(cm) > 1e-9 * input_vol) {
                            next_shards.push_back(std::move(cm));
                            next_caps.push_back(std::move(cc));
                        }
                    }
                } else if (mesh_signed_volume(m) > 1e-9 * input_vol) {
                    next_shards.push_back(std::move(m));
                    next_caps.push_back(std::move(caps));
                }
            };
            push_side(std::move(neg.mesh), std::move(neg_c));
            push_side(std::move(pos.mesh), std::move(pos_c));
        }
        raw_shards = std::move(next_shards);
        raw_caps = std::move(next_caps);
    }

    finalize_fracture_result(out, base, input_vol, config.total_mass,
                             std::move(raw_shards), std::move(raw_caps), config, config.snap_tolerance);
    return out;
}

FractureBody::FractureBody(
    const Mesh& closed_mesh,
    double total_mass,
    double impulse_threshold,
    std::size_t max_total_fragments,
    std::uint64_t seed)
    : total_mass_(total_mass),
      impulse_threshold_(impulse_threshold),
      max_total_fragments_(max_total_fragments),
      seed_(seed) {
    if (!is_finite(total_mass) || total_mass <= 0.0 ||
        !is_finite(impulse_threshold) || impulse_threshold < 0.0 ||
        max_total_fragments < 2 || max_total_fragments > kMaxFractureFragments) {
        fail("invalid FractureBody parameters");
    }
    const Mesh base = prepare_watertight_mesh(closed_mesh, 1e-7);
    const auto top = inspect_mesh_topology(base, 1e-7);
    initial_volume_ = top.signed_volume;
    shards_.push_back(make_shard_record(base, total_mass_ / initial_volume_, {}, {0, 1, 0}, 0.0, 1e-7));
}

FractureResult FractureBody::apply_impact(
    std::size_t shard_index,
    Vec3 impact_point,
    Vec3 impact_normal,
    double impact_impulse,
    std::size_t split_count,
    std::size_t dust_count,
    ParticleSystem* dust_sink,
    double snap_tolerance) {
    if (shard_index >= shards_.size()) {
        fail("FractureBody::apply_impact shard_index out of range");
    }
    if (!is_finite(impact_point) || !is_finite(impact_normal) ||
        !is_finite(impact_impulse) || impact_impulse < 0.0 ||
        split_count < 2 || split_count > kMaxFractureFragments ||
        dust_count > kMaxEmitPerStep ||
        !is_finite(snap_tolerance) || snap_tolerance <= 0.0) {
        fail("invalid FractureBody::apply_impact arguments");
    }

    const FractureShard target = shards_[shard_index];
    FractureConfig cfg{};
    cfg.seed = seed_ ^ (++impact_counter_ * 0x9e3779b97f4a7c15ULL);
    const std::size_t budget_left = max_total_fragments_ > shards_.size()
                                        ? (max_total_fragments_ - shards_.size() + 1)
                                        : 1;
    cfg.num_fragments = std::min(split_count, std::max<std::size_t>(2, budget_left));
    cfg.max_fragments = std::max(cfg.num_fragments, budget_left);
    cfg.impulse_threshold = impulse_threshold_;
    cfg.total_mass = target.mass;
    cfg.impact_point = impact_point;
    cfg.impact_normal = impact_normal;
    cfg.impact_impulse = (budget_left <= 1) ? 0.0 : impact_impulse;
    cfg.dust_count = (budget_left <= 1) ? 0 : dust_count;
    cfg.snap_tolerance = snap_tolerance;

    FractureResult res = fracture_voronoi(target.mesh, cfg);
    if (res.fractured && res.shards.size() >= 1) {
        shards_.erase(shards_.begin() + static_cast<std::ptrdiff_t>(shard_index));
        shards_.insert(shards_.begin() + static_cast<std::ptrdiff_t>(shard_index),
                       res.shards.begin(), res.shards.end());
        if (dust_sink) {
            for (const auto& dp : res.dust_particles) {
                if (dust_sink->stats().active_count < dust_sink->config().max_particles) {
                    dust_sink->add_particle(dp);
                }
            }
        }
    }

    // Report whole-body conservation across all active shards.
    double total_v = 0.0;
    double total_m = 0.0;
    for (const auto& s : shards_) {
        total_v += s.volume;
        total_m += s.mass;
    }
    res.input_volume = initial_volume_;
    res.total_shard_volume = total_v;
    res.volume_error_rel = std::abs(total_v - initial_volume_) / initial_volume_;
    res.input_mass = total_mass_;
    res.total_shard_mass = total_m;
    res.mass_error_rel = std::abs(total_m - total_mass_) / total_mass_;
    return res;
}

// -----------------------------------------------------------------------------
// Scene export for CPU / CUDA rendering
// -----------------------------------------------------------------------------

Mesh make_proxy_mesh(ProxyShape shape, double unit_radius, std::size_t material) {
    if (!is_finite(unit_radius) || unit_radius <= 0.0) {
        fail("make_proxy_mesh requires positive finite radius");
    }
    Mesh m;
    m.material = material;
    if (shape == ProxyShape::Octahedron) {
        m.name = "particle_octahedron";
        const std::array<Vec3, 6> pts{{
            { 1, 0, 0}, {-1, 0, 0},
            { 0, 1, 0}, { 0,-1, 0},
            { 0, 0, 1}, { 0, 0,-1}
        }};
        for (const auto& p : pts) {
            Vertex v{};
            v.position = p * unit_radius;
            m.vertices.push_back(v);
        }
        m.indices = {
            0, 2, 4,  4, 2, 1,  1, 2, 5,  5, 2, 0,
            4, 3, 0,  1, 3, 4,  5, 3, 1,  0, 3, 5
        };
        return m;
    }

    m.name = "particle_icosahedron";
    const double phi = 0.5 * (1.0 + std::sqrt(5.0));
    const std::array<Vec3, 12> raw{{
        {-1,  phi, 0}, { 1,  phi, 0}, {-1, -phi, 0}, { 1, -phi, 0},
        { 0, -1,  phi}, { 0,  1,  phi}, { 0, -1, -phi}, { 0,  1, -phi},
        { phi, 0, -1}, { phi, 0,  1}, {-phi, 0, -1}, {-phi, 0,  1}
    }};
    for (const auto& p : raw) {
        const Vec3 n = safe_normalize(p);
        Vertex v{};
        v.position = n * unit_radius;
        v.normal = n;
        m.vertices.push_back(v);
    }
    m.indices = {
        0, 11, 5,   0, 5, 1,    0, 1, 7,    0, 7, 10,   0, 10, 11,
        1, 5, 9,    5, 11, 4,   11, 10, 2,  10, 7, 6,   7, 1, 8,
        3, 9, 4,    3, 4, 2,    3, 2, 6,    3, 6, 8,    3, 8, 9,
        4, 9, 5,    2, 4, 11,   6, 2, 10,   8, 6, 7,    9, 8, 1
    };
    return m;
}

Scene build_simulation_scene(
    std::span<const Particle> particles,
    std::span<const FractureShard> shards,
    const SceneExportOptions& options) {
    if (!unit_interval(options.particle_roughness) || !unit_interval(options.particle_metallic) ||
        !valid_color(options.shard_color) ||
        !unit_interval(options.shard_roughness) || !unit_interval(options.shard_metallic) ||
        !is_finite(options.shard_explode_offset) || options.shard_explode_offset < 0.0 ||
        !is_finite(options.ground_y) || !is_finite(options.ground_half_extent) ||
        options.ground_half_extent <= 0.0 || !valid_color(options.ground_color) ||
        options.max_triangles == 0 || options.max_triangles > kMaxSceneTriangles ||
        options.max_materials == 0 || options.max_materials > 65536) {
        fail("invalid SceneExportOptions");
    }

    Scene scene;
    scene.light.direction = safe_normalize({-1.0, -2.0, -1.0});
    scene.light.color = {1.0, 1.0, 1.0};
    scene.light.intensity = 2.5;
    scene.camera.position = {3.0, 2.0, 4.0};
    scene.camera.target = {0.0, 0.0, 0.0};
    scene.camera.up = {0.0, 1.0, 0.0};
    scene.camera.fov_y_degrees = 45.0;

    std::size_t tri_budget = 0;
    auto reserve_tris = [&](std::size_t add) {
        if (add > options.max_triangles - tri_budget) {
            fail("exported scene exceeds triangle budget");
        }
        tri_budget += add;
    };

    const Mesh unit_proxy = make_proxy_mesh(options.proxy_shape, 1.0, 0);
    const std::size_t proxy_tris = unit_proxy.indices.size() / 3;

    // Group active particles by quantized RGB color so uniform colors share one proxy mesh.
    const std::size_t quant_levels = (options.max_materials >= 4096) ? 255U : 15U;
    std::map<std::uint32_t, std::size_t> color_to_mesh;

    auto ensure_color_mesh = [&](Vec3 col) -> std::size_t {
        const auto qr = static_cast<std::uint32_t>(std::lround(std::clamp(col.x, 0.0, 1.0) * quant_levels));
        const auto qg = static_cast<std::uint32_t>(std::lround(std::clamp(col.y, 0.0, 1.0) * quant_levels));
        const auto qb = static_cast<std::uint32_t>(std::lround(std::clamp(col.z, 0.0, 1.0) * quant_levels));
        const std::uint32_t key = (qr << 16) | (qg << 8) | qb;
        auto it = color_to_mesh.find(key);
        if (it != color_to_mesh.end()) {
            return it->second;
        }
        if (scene.materials.size() >= options.max_materials) {
            return 0;
        }
        const std::size_t mat_id = scene.materials.size();
        Material mat{};
        mat.name = "particle_mat_" + std::to_string(mat_id);
        mat.base_color = {
            std::clamp(col.x, 0.0, 1.0),
            std::clamp(col.y, 0.0, 1.0),
            std::clamp(col.z, 0.0, 1.0)
        };
        mat.roughness = options.particle_roughness;
        mat.metallic = options.particle_metallic;
        scene.materials.push_back(mat);

        Mesh m = unit_proxy;
        m.material = mat_id;
        m.name = "particle_proxy_" + std::to_string(mat_id);
        const std::size_t mesh_id = scene.meshes.size();
        scene.meshes.push_back(std::move(m));
        color_to_mesh.emplace(key, mesh_id);
        return mesh_id;
    };

    for (std::size_t i = 0; i < particles.size(); ++i) {
        const Particle& p = particles[i];
        if (!p.active) continue;
        validate_particle_record(p);
        reserve_tris(proxy_tris);
        const std::size_t mesh_id = ensure_color_mesh(p.color);
        Node node{};
        node.name = "particle_" + std::to_string(i);
        const double r = p.radius;
        node.local.m = {
            r, 0, 0, 0,
            0, r, 0, 0,
            0, 0, r, 0,
            p.position.x, p.position.y, p.position.z, 1
        };
        node.meshes.push_back(mesh_id);
        scene.nodes.push_back(std::move(node));
    }

    if (!shards.empty()) {
        Vec3 shards_center{};
        double vol_sum = 0.0;
        for (const auto& sh : shards) {
            shards_center = shards_center + sh.centroid * std::max(sh.volume, 1e-12);
            vol_sum += std::max(sh.volume, 1e-12);
        }
        shards_center = shards_center * (1.0 / vol_sum);

        if (scene.materials.size() >= options.max_materials) {
            fail("scene export exceeded max_materials before adding shards");
        }
        const std::size_t shard_mat_id = scene.materials.size();
        Material smat{};
        smat.name = "fracture_shard_mat";
        smat.base_color = options.shard_color;
        smat.roughness = options.shard_roughness;
        smat.metallic = options.shard_metallic;
        scene.materials.push_back(smat);

        for (std::size_t i = 0; i < shards.size(); ++i) {
            const FractureShard& sh = shards[i];
            validate_mesh_basic(sh.mesh, "invalid shard mesh in scene export");
            reserve_tris(sh.mesh.indices.size() / 3);
            Mesh m = sh.mesh;
            m.material = shard_mat_id;
            m.name = "shard_" + std::to_string(i);
            const std::size_t mesh_id = scene.meshes.size();
            scene.meshes.push_back(std::move(m));

            Node node{};
            node.name = "shard_node_" + std::to_string(i);
            if (options.shard_explode_offset > 0.0) {
                const Vec3 dir = safe_normalize(sh.centroid - shards_center, {0.0, 1.0, 0.0});
                node.local = translation(dir * options.shard_explode_offset);
            }
            node.meshes.push_back(mesh_id);
            scene.nodes.push_back(std::move(node));
        }
    }

    if (options.include_ground_plane) {
        if (scene.materials.size() >= options.max_materials) {
            fail("scene export exceeded max_materials before ground plane");
        }
        reserve_tris(2);
        const std::size_t gmat_id = scene.materials.size();
        Material gmat{};
        gmat.name = "ground_mat";
        gmat.base_color = options.ground_color;
        gmat.roughness = 0.85;
        scene.materials.push_back(gmat);

        const double e = options.ground_half_extent;
        const double y = options.ground_y;
        Mesh gm{};
        gm.name = "ground_plane";
        gm.material = gmat_id;
        gm.vertices = {
            {{-e, y, -e}, {0, 1, 0}, {0, 0}, std::nullopt},
            {{-e, y,  e}, {0, 1, 0}, {0, 1}, std::nullopt},
            {{ e, y,  e}, {0, 1, 0}, {1, 1}, std::nullopt},
            {{ e, y, -e}, {0, 1, 0}, {1, 0}, std::nullopt}
        };
        gm.indices = {0, 1, 2, 0, 2, 3};
        const std::size_t gm_id = scene.meshes.size();
        scene.meshes.push_back(std::move(gm));

        Node gnode{};
        gnode.name = "ground_node";
        gnode.meshes.push_back(gm_id);
        scene.nodes.push_back(std::move(gnode));
    }

    if (scene.materials.empty()) {
        Material fallback{};
        fallback.name = "default";
        scene.materials.push_back(fallback);
    }

    if (options.auto_frame_camera && !scene.nodes.empty()) {
        const Bounds b = scene_bounds(scene);
        const Vec3 center = (b.min + b.max) * 0.5;
        const double extent = std::max(length(b.max - b.min), 0.25);
        scene.camera.target = center;
        scene.camera.position = center + Vec3{extent * 1.15, extent * 0.8, extent * 1.45};
        scene.camera.up = {0.0, 1.0, 0.0};
    }

    validate_scene(scene);
    return scene;
}

Scene build_particle_scene(std::span<const Particle> particles, const SceneExportOptions& options) {
    return build_simulation_scene(particles, {}, options);
}

Scene build_fracture_scene(const FractureResult& fracture, const SceneExportOptions& options) {
    return build_simulation_scene(fracture.dust_particles, fracture.shards, options);
}

} // namespace meshyni::physics::particles
