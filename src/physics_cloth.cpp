#include "meshyni/physics_cloth.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace meshyni::physics::cloth {
namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kCoordLimit = 1e30;
constexpr double kEps = 1e-12;

[[noreturn]] void fail(const std::string& msg) {
    throw std::invalid_argument("physics_cloth: " + msg);
}

void require(bool ok, const std::string& msg) {
    if (!ok) fail(msg);
}

bool finite_scalar(double x) noexcept {
    return std::isfinite(x) && std::abs(x) <= kCoordLimit;
}

bool finite_vec3(Vec3 v) noexcept {
    return finite_scalar(v.x) && finite_scalar(v.y) && finite_scalar(v.z);
}

bool finite_vec4(Vec4 q) noexcept {
    return finite_scalar(q.x) && finite_scalar(q.y) && finite_scalar(q.z) && finite_scalar(q.w);
}

double vec_len_sq(Vec3 v) noexcept {
    return dot(v, v);
}

double vec_len(Vec3 v) noexcept {
    return std::hypot(v.x, v.y, v.z);
}

Vec3 vec_unit(Vec3 v, Vec3 fallback = {0.0, 0.0, 0.0}) noexcept {
    const double s = std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
    if (!(s > 0.0) || !std::isfinite(s)) return fallback;
    const Vec3 scaled{v.x / s, v.y / s, v.z / s};
    const double inv = 1.0 / std::sqrt(dot(scaled, scaled));
    if (!std::isfinite(inv)) return fallback;
    return scaled * inv;
}

Vec3 vec_unit_checked(Vec3 v, const char* what) {
    require(finite_vec3(v), what);
    const double s = std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
    require(s > 0.0, what);
    const Vec3 scaled{v.x / s, v.y / s, v.z / s};
    return scaled * (1.0 / std::sqrt(dot(scaled, scaled)));
}

Vec4 quat_unit_checked(Vec4 q, const char* what) {
    require(finite_vec4(q), what);
    const double s = std::max({std::abs(q.x), std::abs(q.y), std::abs(q.z), std::abs(q.w)});
    require(s > 0.0, what);
    const Vec4 sc{q.x / s, q.y / s, q.z / s, q.w / s};
    const double n = std::hypot(std::hypot(sc.x, sc.y), std::hypot(sc.z, sc.w));
    require(n > 0.0 && std::isfinite(n), what);
    return {sc.x / n, sc.y / n, sc.z / n, sc.w / n};
}

Vec4 quat_conj(Vec4 q) noexcept {
    return {-q.x, -q.y, -q.z, q.w};
}

Vec3 quat_rotate_vec(Vec4 q, Vec3 p) noexcept {
    const Vec3 v{q.x, q.y, q.z};
    const Vec3 u = cross(v, p) * 2.0;
    return p + u * q.w + cross(v, u);
}

bool valid_affine(const Mat4& m) noexcept {
    for (double x : m.m) {
        if (!finite_scalar(x)) return false;
    }
    return m.m[3] == 0.0 && m.m[7] == 0.0 && m.m[11] == 0.0 && m.m[15] == 1.0;
}

double matrix_det3(const Mat4& m) noexcept {
    const Vec3 a{m.m[0], m.m[1], m.m[2]};
    const Vec3 b{m.m[4], m.m[5], m.m[6]};
    const Vec3 c{m.m[8], m.m[9], m.m[10]};
    return dot(a, cross(b, c));
}

Bounds empty_bounds() noexcept {
    const double inf = std::numeric_limits<double>::infinity();
    return {{inf, inf, inf}, {-inf, -inf, -inf}};
}

void expand_bounds(Bounds& b, Vec3 p) noexcept {
    b.min = {std::min(b.min.x, p.x), std::min(b.min.y, p.y), std::min(b.min.z, p.z)};
    b.max = {std::max(b.max.x, p.x), std::max(b.max.y, p.y), std::max(b.max.z, p.z)};
}

Bounds merge_bounds(const Bounds& a, const Bounds& b) noexcept {
    return {
        {std::min(a.min.x, b.min.x), std::min(a.min.y, b.min.y), std::min(a.min.z, b.min.z)},
        {std::max(a.max.x, b.max.x), std::max(a.max.y, b.max.y), std::max(a.max.z, b.max.z)}
    };
}

Bounds pad_bounds(const Bounds& b, double margin) noexcept {
    const Vec3 m{margin, margin, margin};
    return {b.min - m, b.max + m};
}

bool bounds_overlap(const Bounds& a, const Bounds& b) noexcept {
    return a.min.x <= b.max.x && a.max.x >= b.min.x &&
           a.min.y <= b.max.y && a.max.y >= b.min.y &&
           a.min.z <= b.max.z && a.max.z >= b.min.z;
}

double bounds_dist_sq(Vec3 p, const Bounds& b) noexcept {
    double d2 = 0.0;
    if (p.x < b.min.x) { const double d = b.min.x - p.x; d2 += d * d; }
    else if (p.x > b.max.x) { const double d = p.x - b.max.x; d2 += d * d; }
    if (p.y < b.min.y) { const double d = b.min.y - p.y; d2 += d * d; }
    else if (p.y > b.max.y) { const double d = p.y - b.max.y; d2 += d * d; }
    if (p.z < b.min.z) { const double d = b.min.z - p.z; d2 += d * d; }
    else if (p.z > b.max.z) { const double d = p.z - b.max.z; d2 += d * d; }
    return d2;
}

double coord_axis(Vec3 v, unsigned axis) noexcept {
    return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

enum class TriFeature : int {
    VertA = 0,
    VertB = 1,
    VertC = 2,
    EdgeAB = 3,
    EdgeBC = 4,
    EdgeCA = 5,
    Face = 6
};

// Exact Voronoi-region closest point on triangle (a, b, c) with feature tag.
Vec3 closest_point_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c, TriFeature& feature) noexcept {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const double d1 = dot(ab, ap);
    const double d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        feature = TriFeature::VertA;
        return a;
    }

    const Vec3 bp = p - b;
    const double d3 = dot(ab, bp);
    const double d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        feature = TriFeature::VertB;
        return b;
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double denom = d1 - d3;
        const double v = denom > 1e-18 ? d1 / denom : 0.0;
        feature = TriFeature::EdgeAB;
        return a + ab * v;
    }

    const Vec3 cp = p - c;
    const double d5 = dot(ab, cp);
    const double d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        feature = TriFeature::VertC;
        return c;
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double denom = d2 - d6;
        const double w = denom > 1e-18 ? d2 / denom : 0.0;
        feature = TriFeature::EdgeCA;
        return a + ac * w;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double denom = (d4 - d3) + (d5 - d6);
        const double w = denom > 1e-18 ? (d4 - d3) / denom : 0.0;
        feature = TriFeature::EdgeBC;
        return b + (c - b) * w;
    }

    const double denom = va + vb + vc;
    if (denom <= 1e-18) {
        feature = TriFeature::VertA;
        return a;
    }
    const double inv = 1.0 / denom;
    const double v = vb * inv;
    const double w = vc * inv;
    feature = TriFeature::Face;
    return a + ab * v + ac * w;
}

Vec3 triangle_feature_normal(const TriangleMeshCollider::Triangle& tri, TriFeature f) noexcept {
    switch (f) {
        case TriFeature::VertA: return tri.pseudo_a;
        case TriFeature::VertB: return tri.pseudo_b;
        case TriFeature::VertC: return tri.pseudo_c;
        case TriFeature::EdgeAB: return tri.edge_normal_ab;
        case TriFeature::EdgeBC: return tri.edge_normal_bc;
        case TriFeature::EdgeCA: return tri.edge_normal_ca;
        case TriFeature::Face: return tri.face_normal;
    }
    return tri.face_normal;
}

// Closest points between segments [p1, q1] and [p2, q2].
void closest_points_segments(
    Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2,
    double& s, double& t, Vec3& c1, Vec3& c2) noexcept {
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const double a = dot(d1, d1);
    const double e = dot(d2, d2);
    const double f = dot(d2, r);

    if (a <= 1e-18 && e <= 1e-18) {
        s = 0.0;
        t = 0.0;
        c1 = p1;
        c2 = p2;
        return;
    }
    if (a <= 1e-18) {
        s = 0.0;
        t = std::clamp(f / e, 0.0, 1.0);
    } else {
        const double c = dot(d1, r);
        if (e <= 1e-18) {
            t = 0.0;
            s = std::clamp(-c / a, 0.0, 1.0);
        } else {
            const double b = dot(d1, d2);
            const double denom = a * e - b * b;
            if (denom > 1e-18) {
                s = std::clamp((b * f - c * e) / denom, 0.0, 1.0);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = std::clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = std::clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}

bool segment_intersects_triangle(
    Vec3 p0, Vec3 p1, Vec3 a, Vec3 b, Vec3 c,
    double& t_hit, Vec3& hit_point) noexcept {
    const Vec3 dir = p1 - p0;
    const Vec3 e1 = b - a;
    const Vec3 e2 = c - a;
    const Vec3 h = cross(dir, e2);
    const double det = dot(e1, h);
    if (std::abs(det) <= 1e-15) return false;
    const double inv_det = 1.0 / det;
    const Vec3 s = p0 - a;
    const double u = inv_det * dot(s, h);
    if (u < -1e-7 || u > 1.0 + 1e-7) return false;
    const Vec3 q = cross(s, e1);
    const double v = inv_det * dot(dir, q);
    if (v < -1e-7 || u + v > 1.0 + 1e-7) return false;
    const double t = inv_det * dot(e2, q);
    if (t < 0.0 || t > 1.0) return false;
    t_hit = t;
    hit_point = p0 + dir * t;
    return true;
}

bool segment_intersects_aabb(Vec3 p0, Vec3 p1, Vec3 half_extents, double& t_mid) noexcept {
    double tmin = 0.0;
    double tmax = 1.0;
    const Vec3 d = p1 - p0;
    for (unsigned ax = 0; ax < 3; ++ax) {
        const double o = coord_axis(p0, ax);
        const double dir = coord_axis(d, ax);
        const double h = coord_axis(half_extents, ax);
        if (std::abs(dir) <= 1e-15) {
            if (o < -h || o > h) return false;
        } else {
            double t1 = (-h - o) / dir;
            double t2 = (h - o) / dir;
            if (t1 > t2) std::swap(t1, t2);
            tmin = std::max(tmin, t1);
            tmax = std::min(tmax, t2);
            if (tmin > tmax) return false;
        }
    }
    t_mid = 0.5 * (tmin + tmax);
    return true;
}

struct BoxSdfResult {
    double signed_dist{0.0};
    Vec3 closest_point{};
    Vec3 normal{};
};

BoxSdfResult box_sdf(Vec3 p, const BoxCollider& box) noexcept {
    const Vec4 q = quat_unit_checked(box.rotation, "box collider rotation");
    const Vec3 p_loc = quat_rotate_vec(quat_conj(q), p - box.center);
    const Vec3 h = box.half_extents;
    const Vec3 d{std::abs(p_loc.x) - h.x, std::abs(p_loc.y) - h.y, std::abs(p_loc.z) - h.z};

    Vec3 closest_loc{};
    Vec3 n_loc{};
    double sd = 0.0;
    if (d.x > 0.0 || d.y > 0.0 || d.z > 0.0) {
        closest_loc = {
            std::clamp(p_loc.x, -h.x, h.x),
            std::clamp(p_loc.y, -h.y, h.y),
            std::clamp(p_loc.z, -h.z, h.z)
        };
        const Vec3 diff = p_loc - closest_loc;
        sd = vec_len(diff);
        n_loc = vec_unit(diff, {0.0, 1.0, 0.0});
    } else {
        // Point is inside box: find closest face along largest (least negative) d component.
        closest_loc = p_loc;
        if (d.x >= d.y && d.x >= d.z) {
            sd = d.x;
            const double s = p_loc.x >= 0.0 ? 1.0 : -1.0;
            closest_loc.x = s * h.x;
            n_loc = {s, 0.0, 0.0};
        } else if (d.y >= d.z) {
            sd = d.y;
            const double s = p_loc.y >= 0.0 ? 1.0 : -1.0;
            closest_loc.y = s * h.y;
            n_loc = {0.0, s, 0.0};
        } else {
            sd = d.z;
            const double s = p_loc.z >= 0.0 ? 1.0 : -1.0;
            closest_loc.z = s * h.z;
            n_loc = {0.0, 0.0, s};
        }
    }
    return {sd, box.center + quat_rotate_vec(q, closest_loc), vec_unit(quat_rotate_vec(q, n_loc), {0.0, 1.0, 0.0})};
}

// Compute triangle mesh collider BVH and Baerentzen-Aanaes angle-weighted pseudo-normals.
void build_triangle_collider_accel(TriangleMeshCollider& col) {
    const std::size_t nv = col.vertices.size();
    const std::size_t nt = col.triangles.size();
    require(nv > 0 && nt > 0, "triangle mesh collider cannot be empty");
    require(nt <= kMaxColliderTriangles, "collider triangle count exceeds budget");

    // Deterministic position welding via quantized spatial grid (1e-8 m) for computing
    // watertight pseudo-normals and component connectivity across UV/hard-normal seams.
    constexpr double kWeldTol = 1e-8;
    constexpr double kInvWeld = 1.0 / kWeldTol;
    using Cell = std::array<std::int64_t, 3>;
    std::map<Cell, std::vector<std::uint32_t>> grid;
    std::vector<Vec3> welded_positions;
    std::vector<std::uint32_t> v_to_weld(nv);

    for (std::size_t i = 0; i < nv; ++i) {
        const Vec3 p = col.vertices[i];
        require(finite_vec3(p), "non-finite collider vertex");
        const double qx = std::floor(p.x * kInvWeld);
        const double qy = std::floor(p.y * kInvWeld);
        const double qz = std::floor(p.z * kInvWeld);
        require(std::abs(qx) < 4e18 && std::abs(qy) < 4e18 && std::abs(qz) < 4e18,
                "collider coordinates exceed spatial weld range");
        const Cell cell{
            static_cast<std::int64_t>(qx),
            static_cast<std::int64_t>(qy),
            static_cast<std::int64_t>(qz)
        };
        std::uint32_t hit = std::numeric_limits<std::uint32_t>::max();
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const auto it = grid.find({cell[0] + dx, cell[1] + dy, cell[2] + dz});
                    if (it == grid.end()) continue;
                    for (std::uint32_t wid : it->second) {
                        if (vec_len(p - welded_positions[wid]) <= kWeldTol) {
                            hit = std::min(hit, wid);
                        }
                    }
                }
            }
        }
        if (hit == std::numeric_limits<std::uint32_t>::max()) {
            hit = static_cast<std::uint32_t>(welded_positions.size());
            welded_positions.push_back(p);
            grid[cell].push_back(hit);
        }
        v_to_weld[i] = hit;
    }

    // DSU over triangles connected through welded edges.
    std::vector<std::uint32_t> parent(nt);
    std::iota(parent.begin(), parent.end(), 0u);
    auto dsu_find = [&](std::uint32_t x) {
        while (x != parent[x]) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto dsu_join = [&](std::uint32_t a, std::uint32_t b) {
        a = dsu_find(a);
        b = dsu_find(b);
        if (a != b) parent[b] = a;
    };

    using EdgeKey = std::pair<std::uint32_t, std::uint32_t>;
    struct EdgeInfo {
        std::uint32_t first_tri{0};
        std::uint32_t count{0};
        Vec3 normal_sum{};
    };
    std::map<EdgeKey, EdgeInfo> edge_map;
    std::vector<Vec3> weld_pseudo(welded_positions.size(), Vec3{});

    auto angle_at = [](Vec3 center, Vec3 p1, Vec3 p2) -> double {
        const Vec3 u = vec_unit(p1 - center);
        const Vec3 v = vec_unit(p2 - center);
        if (vec_len_sq(u) <= 1e-18 || vec_len_sq(v) <= 1e-18) return 0.0;
        return std::acos(std::clamp(dot(u, v), -1.0, 1.0));
    };

    for (std::uint32_t ti = 0; ti < static_cast<std::uint32_t>(nt); ++ti) {
        auto& tri = col.triangles[ti];
        require(tri.a < nv && tri.b < nv && tri.c < nv, "collider triangle index out of range");
        const Vec3 pa = col.vertices[tri.a];
        const Vec3 pb = col.vertices[tri.b];
        const Vec3 pc = col.vertices[tri.c];
        tri.face_normal = vec_unit(cross(pb - pa, pc - pa), {0.0, 1.0, 0.0});
        tri.bounds = empty_bounds();
        expand_bounds(tri.bounds, pa);
        expand_bounds(tri.bounds, pb);
        expand_bounds(tri.bounds, pc);

        const std::uint32_t wa = v_to_weld[tri.a];
        const std::uint32_t wb = v_to_weld[tri.b];
        const std::uint32_t wc = v_to_weld[tri.c];
        const Vec3 cross_n = cross(pb - pa, pc - pa);
        if (vec_len_sq(cross_n) > 1e-24) {
            const Vec3 fn = vec_unit(cross_n);
            tri.face_normal = fn;
            weld_pseudo[wa] = weld_pseudo[wa] + fn * angle_at(pa, pb, pc);
            weld_pseudo[wb] = weld_pseudo[wb] + fn * angle_at(pb, pc, pa);
            weld_pseudo[wc] = weld_pseudo[wc] + fn * angle_at(pc, pa, pb);

            const std::array<EdgeKey, 3> keys = {
                EdgeKey{std::min(wa, wb), std::max(wa, wb)},
                EdgeKey{std::min(wb, wc), std::max(wb, wc)},
                EdgeKey{std::min(wc, wa), std::max(wc, wa)}
            };
            for (const auto& ek : keys) {
                auto& info = edge_map[ek];
                if (info.count == 0) {
                    info.first_tri = ti;
                } else {
                    dsu_join(info.first_tri, ti);
                }
                info.count += 1;
                info.normal_sum = info.normal_sum + fn;
            }
        }
    }

    for (auto& n : weld_pseudo) {
        n = vec_unit(n, {0.0, 1.0, 0.0});
    }

    // Map DSU roots to compact component indices and test per-component closure.
    std::map<std::uint32_t, std::uint32_t> comp_map;
    for (std::uint32_t ti = 0; ti < static_cast<std::uint32_t>(nt); ++ti) {
        const auto root = dsu_find(ti);
        auto [it, inserted] = comp_map.emplace(root, static_cast<std::uint32_t>(comp_map.size()));
        (void)inserted;
        col.triangles[ti].component = it->second;
    }
    col.component_closed.assign(comp_map.size(), true);
    for (const auto& [ek, info] : edge_map) {
        (void)ek;
        if (info.count != 2) {
            col.component_closed[col.triangles[info.first_tri].component] = false;
        }
    }
    col.closed_manifold = !col.component_closed.empty() &&
        std::all_of(col.component_closed.begin(), col.component_closed.end(), [](bool v) { return v; });

    for (std::uint32_t ti = 0; ti < static_cast<std::uint32_t>(nt); ++ti) {
        auto& tri = col.triangles[ti];
        const std::uint32_t wa = v_to_weld[tri.a];
        const std::uint32_t wb = v_to_weld[tri.b];
        const std::uint32_t wc = v_to_weld[tri.c];
        tri.pseudo_a = weld_pseudo[wa];
        tri.pseudo_b = weld_pseudo[wb];
        tri.pseudo_c = weld_pseudo[wc];

        auto get_edge_normal = [&](std::uint32_t u, std::uint32_t v) -> Vec3 {
            const auto it = edge_map.find({std::min(u, v), std::max(u, v)});
            if (it == edge_map.end()) return tri.face_normal;
            return vec_unit(it->second.normal_sum, tri.face_normal);
        };
        tri.edge_normal_ab = get_edge_normal(wa, wb);
        tri.edge_normal_bc = get_edge_normal(wb, wc);
        tri.edge_normal_ca = get_edge_normal(wc, wa);
    }

    // Build deterministic median BVH over triangle centroids.
    col.tri_order.resize(nt);
    std::iota(col.tri_order.begin(), col.tri_order.end(), 0u);
    std::vector<Vec3> centroids(nt);
    for (std::size_t i = 0; i < nt; ++i) {
        const auto& tri = col.triangles[i];
        centroids[i] = (col.vertices[tri.a] + col.vertices[tri.b] + col.vertices[tri.c]) * (1.0 / 3.0);
    }

    col.bvh_nodes.clear();
    col.bvh_nodes.reserve(nt);

    auto build_node = [&](auto& self, std::uint32_t first, std::uint32_t count, unsigned depth) -> std::uint32_t {
        const std::uint32_t node_idx = static_cast<std::uint32_t>(col.bvh_nodes.size());
        col.bvh_nodes.emplace_back();

        Bounds box = empty_bounds();
        Bounds cbox = empty_bounds();
        for (std::uint32_t k = 0; k < count; ++k) {
            const std::uint32_t ti = col.tri_order[first + k];
            box = merge_bounds(box, col.triangles[ti].bounds);
            expand_bounds(cbox, centroids[ti]);
        }
        col.bvh_nodes[node_idx].bounds = box;

        constexpr std::uint32_t kLeafCap = 4;
        constexpr unsigned kMaxDepth = 60;
        if (count <= kLeafCap || depth >= kMaxDepth) {
            col.bvh_nodes[node_idx].first = first;
            col.bvh_nodes[node_idx].count = count;
            return node_idx;
        }

        const Vec3 ext = cbox.max - cbox.min;
        unsigned axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

        const std::uint32_t mid = count / 2;
        if (coord_axis(ext, axis) > 1e-12) {
            std::nth_element(
                col.tri_order.begin() + first,
                col.tri_order.begin() + first + mid,
                col.tri_order.begin() + first + count,
                [&](std::uint32_t lhs, std::uint32_t rhs) {
                    const double la = coord_axis(centroids[lhs], axis);
                    const double rb = coord_axis(centroids[rhs], axis);
                    if (la != rb) return la < rb;
                    return lhs < rhs;
                });
        }
        const std::uint32_t left = self(self, first, mid, depth + 1);
        const std::uint32_t right = self(self, first + mid, count - mid, depth + 1);
        col.bvh_nodes[node_idx].left = left;
        col.bvh_nodes[node_idx].right = right;
        col.bvh_nodes[node_idx].count = 0;
        return node_idx;
    };

    (void)build_node(build_node, 0u, static_cast<std::uint32_t>(nt), 0u);
}

template <class Fn>
void bvh_query_aabb(const TriangleMeshCollider& col, const Bounds& query_box, Fn&& callback) {
    if (col.bvh_nodes.empty()) return;
    std::array<std::uint32_t, 64> stack{};
    int sp = 0;
    stack[sp++] = 0u;
    while (sp > 0) {
        const auto& node = col.bvh_nodes[stack[--sp]];
        if (!bounds_overlap(node.bounds, query_box)) continue;
        if (node.is_leaf()) {
            for (std::uint32_t k = 0; k < node.count; ++k) {
                const std::uint32_t ti = col.tri_order[node.first + k];
                if (bounds_overlap(col.triangles[ti].bounds, query_box)) {
                    callback(ti);
                }
            }
        } else {
            if (sp + 2 <= 64) {
                stack[sp++] = node.right;
                stack[sp++] = node.left;
            }
        }
    }
}

struct ClosestTriHit {
    std::uint32_t tri_idx{0};
    double dist_sq{std::numeric_limits<double>::infinity()};
    Vec3 closest_point{};
    TriFeature feature{TriFeature::Face};
    bool found{false};
};

ClosestTriHit bvh_nearest_triangle(const TriangleMeshCollider& col, Vec3 p) {
    ClosestTriHit best;
    if (col.bvh_nodes.empty()) return best;
    std::array<std::uint32_t, 64> stack{};
    int sp = 0;
    stack[sp++] = 0u;
    while (sp > 0) {
        const auto& node = col.bvh_nodes[stack[--sp]];
        if (bounds_dist_sq(p, node.bounds) >= best.dist_sq) continue;
        if (node.is_leaf()) {
            for (std::uint32_t k = 0; k < node.count; ++k) {
                const std::uint32_t ti = col.tri_order[node.first + k];
                const auto& tri = col.triangles[ti];
                if (bounds_dist_sq(p, tri.bounds) >= best.dist_sq) continue;
                TriFeature feat = TriFeature::Face;
                const Vec3 q = closest_point_triangle(
                    p, col.vertices[tri.a], col.vertices[tri.b], col.vertices[tri.c], feat);
                const double d2 = vec_len_sq(p - q);
                if (d2 < best.dist_sq) {
                    best = {ti, d2, q, feat, true};
                }
            }
        } else {
            const double dl = bounds_dist_sq(p, col.bvh_nodes[node.left].bounds);
            const double dr = bounds_dist_sq(p, col.bvh_nodes[node.right].bounds);
            if (sp + 2 <= 64) {
                // Push farther child first so closer child pops first.
                if (dl < dr) {
                    if (dr < best.dist_sq) stack[sp++] = node.right;
                    if (dl < best.dist_sq) stack[sp++] = node.left;
                } else {
                    if (dl < best.dist_sq) stack[sp++] = node.left;
                    if (dr < best.dist_sq) stack[sp++] = node.right;
                }
            }
        }
    }
    return best;
}

double compute_mesh_signed_volume(
    const std::vector<Vec3>& positions,
    const std::vector<std::uint32_t>& surface_to_particle,
    const std::vector<std::uint32_t>& indices) noexcept {
    if (indices.empty()) return 0.0;
    const Vec3 origin = positions[surface_to_particle[indices[0]]];
    long double vol6 = 0.0L;
    for (std::size_t k = 0; k < indices.size(); k += 3) {
        const Vec3 a = positions[surface_to_particle[indices[k]]] - origin;
        const Vec3 b = positions[surface_to_particle[indices[k + 1]]] - origin;
        const Vec3 c = positions[surface_to_particle[indices[k + 2]]] - origin;
        vol6 += static_cast<long double>(dot(a, cross(b, c)));
    }
    return static_cast<double>(vol6 / 6.0L);
}

double tet_signed_volume(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3) noexcept {
    return dot(cross(p1 - p0, p2 - p0), p3 - p0) / 6.0;
}

double compute_dihedral_angle(Vec3 pa, Vec3 pb, Vec3 pc, Vec3 pd,
                              double& len_e_sq, double& area_sum) noexcept {
    const Vec3 e = pb - pa;
    len_e_sq = vec_len_sq(e);
    if (len_e_sq <= 1e-24) {
        area_sum = 0.0;
        return 0.0;
    }
    const Vec3 e_hat = e * (1.0 / std::sqrt(len_e_sq));
    const Vec3 n1_raw = cross(e, pc - pa);
    const Vec3 n2_raw = cross(pd - pa, e);
    const double n1_len = vec_len(n1_raw);
    const double n2_len = vec_len(n2_raw);
    area_sum = 0.5 * (n1_len + n2_len);
    if (n1_len <= 1e-18 || n2_len <= 1e-18) return 0.0;
    const Vec3 n1 = n1_raw * (1.0 / n1_len);
    const Vec3 n2 = n2_raw * (1.0 / n2_len);
    const double sin_phi = dot(cross(n2, n1), e_hat);
    const double cos_phi = std::clamp(dot(n1, n2), -1.0, 1.0);
    return std::atan2(sin_phi, cos_phi);
}

double wrap_angle(double a) noexcept {
    return std::atan2(std::sin(a), std::cos(a));
}

void validate_params(const ClothParams& p) {
    require(finite_scalar(p.area_density_kg_m2) && p.area_density_kg_m2 > 0.0,
            "area_density_kg_m2 must be finite and positive");
    require(finite_scalar(p.volume_density_kg_m3) && p.volume_density_kg_m3 > 0.0,
            "volume_density_kg_m3 must be finite and positive");
    require(finite_scalar(p.stretch_compliance) && p.stretch_compliance >= 0.0,
            "stretch_compliance must be finite and >= 0");
    require(finite_scalar(p.shear_compliance) && p.shear_compliance >= 0.0,
            "shear_compliance must be finite and >= 0");
    require(finite_scalar(p.bend_compliance) && p.bend_compliance >= 0.0,
            "bend_compliance must be finite and >= 0");
    require(finite_scalar(p.volume_compliance) && p.volume_compliance >= 0.0,
            "volume_compliance must be finite and >= 0");
    require(finite_scalar(p.thickness_m) && p.thickness_m >= 0.0 && p.thickness_m <= 1.0,
            "thickness_m must be finite and in [0, 1]");
    require(finite_scalar(p.air_drag) && p.air_drag >= 0.0,
            "air_drag must be finite and >= 0");
    require(finite_scalar(p.air_density_kg_m3) && p.air_density_kg_m3 >= 0.0,
            "air_density_kg_m3 must be finite and >= 0");
    require(finite_scalar(p.damping) && p.damping >= 0.0 && p.damping <= 1.0,
            "damping must be finite and in [0, 1]");
    require(finite_scalar(p.max_edge_stretch) && p.max_edge_stretch >= 1.0,
            "max_edge_stretch must be finite and >= 1.0");
    require(finite_scalar(p.min_edge_compress) && p.min_edge_compress > 0.0 && p.min_edge_compress <= 1.0,
            "min_edge_compress must be finite and in (0, 1]");
    require(p.strain_iterations <= kMaxSolverIterations, "strain_iterations exceeds budget");
}

void validate_config(const SolverConfig& cfg) {
    require(finite_scalar(cfg.dt) && cfg.dt > 0.0 && cfg.dt <= kMaxDt,
            "dt must be finite and in (0, kMaxDt]");
    require(cfg.substeps > 0 && cfg.substeps <= kMaxSubsteps,
            "substeps must be in [1, kMaxSubsteps]");
    require(cfg.constraint_iterations > 0 && cfg.constraint_iterations <= kMaxSolverIterations,
            "constraint_iterations must be in [1, kMaxSolverIterations]");
    require(finite_vec3(cfg.gravity), "gravity must be finite");
    require(finite_vec3(cfg.wind), "wind must be finite");
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> extract_unique_surface_edges(const ClothState& state) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> edges;
    edges.reserve(state.surface_indices.size());
    for (std::size_t k = 0; k < state.surface_indices.size(); k += 3) {
        const std::uint32_t a = state.surface_to_particle[state.surface_indices[k]];
        const std::uint32_t b = state.surface_to_particle[state.surface_indices[k + 1]];
        const std::uint32_t c = state.surface_to_particle[state.surface_indices[k + 2]];
        if (a != b) edges.emplace_back(std::min(a, b), std::max(a, b));
        if (b != c) edges.emplace_back(std::min(b, c), std::max(b, c));
        if (c != a) edges.emplace_back(std::min(c, a), std::max(c, a));
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    return edges;
}

// Build topological stretch & dihedral bending (and optional coplanar shear) constraints from surface triangles.
void populate_surface_constraints(ClothState& state, bool add_stretch, bool add_shear, bool add_bend) {
    const std::size_t n_tris = state.surface_indices.size() / 3;
    using EdgeKey = std::pair<std::uint32_t, std::uint32_t>;
    struct Adj {
        std::uint32_t tri0{0}, opp0{0};
        std::uint32_t tri1{0}, opp1{0};
        std::uint32_t count{0};
        bool ordered_0_uv{true}; // whether tri0 visits edge as u -> v
    };
    std::map<EdgeKey, Adj> adj;

    for (std::size_t t = 0; t < n_tris; ++t) {
        const std::uint32_t p0 = state.surface_to_particle[state.surface_indices[3 * t]];
        const std::uint32_t p1 = state.surface_to_particle[state.surface_indices[3 * t + 1]];
        const std::uint32_t p2 = state.surface_to_particle[state.surface_indices[3 * t + 2]];
        const std::array<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, 3> corners = {
            std::tuple{p0, p1, p2},
            std::tuple{p1, p2, p0},
            std::tuple{p2, p0, p1}
        };
        for (const auto& [u, v, opp] : corners) {
            if (u == v) continue;
            const EdgeKey key{std::min(u, v), std::max(u, v)};
            auto& entry = adj[key];
            if (entry.count == 0) {
                entry.tri0 = static_cast<std::uint32_t>(t);
                entry.opp0 = opp;
                entry.ordered_0_uv = (u < v);
            } else if (entry.count == 1) {
                entry.tri1 = static_cast<std::uint32_t>(t);
                entry.opp1 = opp;
            }
            entry.count += 1;
        }
    }

    std::set<EdgeKey> existing_edges;
    for (const auto& dc : state.distance_constraints) {
        existing_edges.emplace(std::min(dc.i, dc.j), std::max(dc.i, dc.j));
    }

    for (const auto& [key, info] : adj) {
        if (add_stretch && existing_edges.insert(key).second) {
            const double l0 = vec_len(state.rest_positions[key.first] - state.rest_positions[key.second]);
            if (l0 > 1e-12) {
                state.distance_constraints.push_back({key.first, key.second, l0, state.params.stretch_compliance, false});
            }
        }
        if (info.count == 2 && info.opp0 != info.opp1) {
            // Orient edge (a, b) so tri0 has winding (a, b, opp0) -> consistent dihedral angle.
            const std::uint32_t a = info.ordered_0_uv ? key.first : key.second;
            const std::uint32_t b = info.ordered_0_uv ? key.second : key.first;
            const std::uint32_t c = info.opp0;
            const std::uint32_t d = info.opp1;
            double len_e_sq = 0.0, area_sum = 0.0;
            const double phi0 = compute_dihedral_angle(
                state.rest_positions[a], state.rest_positions[b],
                state.rest_positions[c], state.rest_positions[d],
                len_e_sq, area_sum);
            if (len_e_sq > 1e-18 && area_sum > 1e-18) {
                if (add_bend) {
                    state.bending_constraints.push_back({
                        a, b, c, d, phi0, area_sum, len_e_sq, state.params.bend_compliance
                    });
                }
                if (add_shear && std::abs(phi0) < 0.75) {
                    const EdgeKey cross_key{std::min(c, d), std::max(c, d)};
                    if (existing_edges.insert(cross_key).second) {
                        const double ls = vec_len(state.rest_positions[c] - state.rest_positions[d]);
                        if (ls > 1e-12) {
                            state.distance_constraints.push_back({c, d, ls, state.params.shear_compliance, true});
                        }
                    }
                }
            }
        }
    }
    require(state.distance_constraints.size() + state.bending_constraints.size() + state.tetrahedra.size() <= kMaxConstraints,
            "total constraint count exceeds budget");
}

// Apply accumulated Coulomb friction given accumulated normal*friction impulse vector.
void apply_accumulated_friction(
    Vec3& pos, const Vec3& prev_pos, Vec3 friction_impulse) noexcept {
    const double mu_pen = vec_len(friction_impulse);
    if (mu_pen <= 1e-18) return;
    const Vec3 n = friction_impulse * (1.0 / mu_pen);
    const Vec3 dx = pos - prev_pos;
    const Vec3 dx_t = dx - n * dot(dx, n);
    const double len_t = vec_len(dx_t);
    if (len_t <= 1e-15) return;
    const double scale = std::min(1.0, mu_pen / len_t);
    pos = pos - dx_t * scale;
}

// Resolve vertex vs all colliders (analytic + triangle mesh BVH) and accumulate friction impulse.
void resolve_vertex_collisions(
    ClothState& state,
    const CollisionWorld& world,
    double thickness,
    std::vector<Vec3>* friction_accum) {
    const std::size_t n = state.positions.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (state.pinned[i] || state.inv_masses[i] == 0.0) continue;
        Vec3& p = state.positions[i];
        const Vec3& p_prev = state.prev_positions[i];

        auto record_fric = [&](Vec3 nrm, double pen, double mu) {
            if (friction_accum && mu > 0.0 && pen > 0.0) {
                (*friction_accum)[i] = (*friction_accum)[i] + nrm * (pen * mu);
            }
        };

        // 1. Planes
        for (const auto& pl : world.planes) {
            const Vec3 nrm = vec_unit(pl.normal, {0.0, 1.0, 0.0});
            const double d = dot(p - pl.point, nrm);
            if (d < thickness) {
                const double pen = thickness - d;
                p = p + nrm * pen;
                record_fric(nrm, pen, pl.friction);
            }
        }

        // 2. Spheres
        for (const auto& sp : world.spheres) {
            const Vec3 diff = p - sp.center;
            const double dist = vec_len(diff);
            const double target = sp.radius + thickness;
            if (dist < target) {
                Vec3 nrm = dist > 1e-12 ? diff * (1.0 / dist) : vec_unit(p_prev - sp.center, {0.0, 1.0, 0.0});
                const double pen = target - dist;
                p = sp.center + nrm * target;
                record_fric(nrm, pen, sp.friction);
            }
        }

        // 3. Capsules
        for (const auto& cap : world.capsules) {
            const Vec3 ab = cap.b - cap.a;
            const double ab_sq = vec_len_sq(ab);
            const double t = ab_sq > 1e-18 ? std::clamp(dot(p - cap.a, ab) / ab_sq, 0.0, 1.0) : 0.0;
            const Vec3 q = cap.a + ab * t;
            const Vec3 diff = p - q;
            const double dist = vec_len(diff);
            const double target = cap.radius + thickness;
            if (dist < target) {
                Vec3 nrm = dist > 1e-12 ? diff * (1.0 / dist) : vec_unit(p_prev - q, {0.0, 1.0, 0.0});
                const double pen = target - dist;
                p = q + nrm * target;
                record_fric(nrm, pen, cap.friction);
            }
        }

        // 4. Boxes
        for (const auto& box : world.boxes) {
            const auto res = box_sdf(p, box);
            if (res.signed_dist < thickness) {
                const double pen = thickness - res.signed_dist;
                p = res.closest_point + res.normal * thickness;
                record_fric(res.normal, pen, box.friction);
            }
        }

        // 5. Triangle mesh colliders (anti-tunneling + per-component closest feature projection)
        for (const auto& mc : world.meshes) {
            if (mc.bvh_nodes.empty()) continue;
            const Bounds& root_b = mc.bvh_nodes[0].bounds;
            const double margin = std::max(thickness * 3.0, 0.03);

            // Fast root AABB rejection for [p_prev, p]
            Bounds step_box = empty_bounds();
            expand_bounds(step_box, p_prev);
            expand_bounds(step_box, p);
            step_box = pad_bounds(step_box, margin);
            if (!bounds_overlap(step_box, root_b)) continue;

            // Step A: anti-tunneling segment check if particle moved significantly.
            const Vec3 step_vec = p - p_prev;
            if (vec_len_sq(step_vec) > 1e-16) {
                double best_t = 2.0;
                Vec3 best_hit{};
                Vec3 best_n{};
                bool hit_found = false;
                Bounds seg_box = pad_bounds([&] {
                    Bounds b = empty_bounds();
                    expand_bounds(b, p_prev);
                    expand_bounds(b, p);
                    return b;
                }(), 1e-6);

                bvh_query_aabb(mc, seg_box, [&](std::uint32_t ti) {
                    const auto& tri = mc.triangles[ti];
                    const Vec3 va = mc.vertices[tri.a];
                    const Vec3 vb = mc.vertices[tri.b];
                    const Vec3 vc = mc.vertices[tri.c];
                    double t_hit = 0.0;
                    Vec3 hit{};
                    if (segment_intersects_triangle(p_prev, p, va, vb, vc, t_hit, hit)) {
                        const double prev_side = dot(p_prev - va, tri.face_normal);
                        if (prev_side >= -1e-6 && t_hit < best_t) {
                            best_t = t_hit;
                            best_hit = hit;
                            best_n = tri.face_normal;
                            hit_found = true;
                        }
                    }
                });
                if (hit_found) {
                    const double pen = std::max(0.0, thickness - dot(p - best_hit, best_n));
                    p = best_hit + best_n * thickness;
                    record_fric(best_n, pen, mc.friction);
                }
            }

            // Step B: proximity & inside-mesh push-out per component (closest surface wins).
            struct CompCandidate {
                double dist_sq{std::numeric_limits<double>::infinity()};
                std::uint32_t tri_idx{0};
                Vec3 q{};
                TriFeature feat{TriFeature::Face};
                bool valid{false};
            };
            // Most queries touch only 1-2 components; use small sorted vector by component id.
            std::vector<std::pair<std::uint32_t, CompCandidate>> comp_hits;

            const Bounds prox_box = pad_bounds(Bounds{p, p}, margin);
            bvh_query_aabb(mc, prox_box, [&](std::uint32_t ti) {
                const auto& tri = mc.triangles[ti];
                TriFeature feat = TriFeature::Face;
                const Vec3 q = closest_point_triangle(
                    p, mc.vertices[tri.a], mc.vertices[tri.b], mc.vertices[tri.c], feat);
                const double d2 = vec_len_sq(p - q);
                if (d2 > margin * margin) return;

                auto it = std::find_if(comp_hits.begin(), comp_hits.end(),
                                       [&](const auto& kv) { return kv.first == tri.component; });
                if (it == comp_hits.end()) {
                    comp_hits.push_back({tri.component, CompCandidate{d2, ti, q, feat, true}});
                } else if (d2 < it->second.dist_sq) {
                    it->second = {d2, ti, q, feat, true};
                }
            });

            if (comp_hits.empty()) continue;
            // Sort components by smallest Euclidean distance so exposed outer surface leads.
            std::sort(comp_hits.begin(), comp_hits.end(),
                      [](const auto& a, const auto& b) { return a.second.dist_sq < b.second.dist_sq; });

            for (const auto& [comp_id, hit] : comp_hits) {
                const auto& tri = mc.triangles[hit.tri_idx];
                const Vec3 n_p = triangle_feature_normal(tri, hit.feat);
                const double dist = std::sqrt(hit.dist_sq);
                const double side = dot(p - hit.q, n_p);
                const bool closed = mc.component_closed[comp_id];
                const double d_signed = closed ? (side >= 0.0 ? dist : -dist) : dist;
                if (d_signed < thickness) {
                    Vec3 dir = n_p;
                    if (closed) {
                        if (side >= 0.0 && dist > 1e-12) dir = (p - hit.q) * (1.0 / dist);
                        else if (side < 0.0 && dist > 1e-12) dir = (hit.q - p) * (1.0 / dist);
                    } else {
                        const double prev_side = dot(p_prev - hit.q, n_p);
                        if (prev_side < 0.0) dir = n_p * -1.0;
                    }
                    const double pen = thickness - d_signed;
                    p = hit.q + dir * thickness;
                    record_fric(dir, pen, mc.friction);
                }
            }
        }
    }
}

// Resolve cloth surface edges against spheres, capsules, boxes, and triangle mesh colliders.
void resolve_edge_collisions(
    ClothState& state,
    const CollisionWorld& world,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& edges,
    double thickness,
    std::vector<Vec3>* friction_accum) {
    for (const auto& [u, v] : edges) {
        const double wu = state.pinned[u] ? 0.0 : state.inv_masses[u];
        const double wv = state.pinned[v] ? 0.0 : state.inv_masses[v];
        if (wu + wv <= 0.0) continue;

        Vec3& pu = state.positions[u];
        Vec3& pv = state.positions[v];
        const Vec3& prev_u = state.prev_positions[u];
        const Vec3& prev_v = state.prev_positions[v];

        auto apply_edge_push = [&](double s, Vec3 dir, double pen, double friction) {
            if (pen <= 0.0) return;
            const double alpha = 1.0 - s;
            const double denom = alpha * alpha * wu + s * s * wv;
            if (denom <= 1e-18) return;
            const Vec3 corr_u = dir * (pen * (alpha * wu / denom));
            const Vec3 corr_v = dir * (pen * (s * wv / denom));
            pu = pu + corr_u;
            pv = pv + corr_v;
            if (friction_accum && friction > 0.0) {
                (*friction_accum)[u] = (*friction_accum)[u] + corr_u * friction;
                (*friction_accum)[v] = (*friction_accum)[v] + corr_v * friction;
            }
        };

        // 1. Spheres
        for (const auto& sp : world.spheres) {
            const Vec3 d = pv - pu;
            const double len2 = vec_len_sq(d);
            const double s = len2 > 1e-18 ? std::clamp(dot(sp.center - pu, d) / len2, 0.0, 1.0) : 0.5;
            if (s <= 1e-4 || s >= 1.0 - 1e-4) continue;
            const Vec3 c = pu + d * s;
            const Vec3 diff = c - sp.center;
            const double dist = vec_len(diff);
            const double target = sp.radius + thickness;
            if (dist < target) {
                const Vec3 nrm = dist > 1e-12 ? diff * (1.0 / dist) : Vec3{0.0, 1.0, 0.0};
                apply_edge_push(s, nrm, target - dist, sp.friction);
            }
        }

        // 2. Capsules
        for (const auto& cap : world.capsules) {
            double s = 0.0, t = 0.0;
            Vec3 c1{}, c2{};
            closest_points_segments(pu, pv, cap.a, cap.b, s, t, c1, c2);
            if (s <= 1e-4 || s >= 1.0 - 1e-4) continue;
            const Vec3 diff = c1 - c2;
            const double dist = vec_len(diff);
            const double target = cap.radius + thickness;
            if (dist < target) {
                const Vec3 nrm = dist > 1e-12 ? diff * (1.0 / dist) : Vec3{0.0, 1.0, 0.0};
                apply_edge_push(s, nrm, target - dist, cap.friction);
            }
        }

        // 3. Boxes
        for (const auto& box : world.boxes) {
            const Vec4 q = quat_unit_checked(box.rotation, "box collider rotation");
            const Vec4 qc = quat_conj(q);
            const Vec3 au = quat_rotate_vec(qc, pu - box.center);
            const Vec3 av = quat_rotate_vec(qc, pv - box.center);
            double t_mid = 0.0;
            if (segment_intersects_aabb(au, av, box.half_extents, t_mid)) {
                const Vec3 c_world = pu + (pv - pu) * t_mid;
                const auto res = box_sdf(c_world, box);
                if (res.signed_dist < thickness) {
                    apply_edge_push(t_mid, res.normal, thickness - res.signed_dist, box.friction);
                }
            } else {
                // Check 12 box edges in local space
                const Vec3 h = box.half_extents;
                const std::array<Vec3, 8> corners = {
                    Vec3{-h.x, -h.y, -h.z}, Vec3{ h.x, -h.y, -h.z},
                    Vec3{ h.x,  h.y, -h.z}, Vec3{-h.x,  h.y, -h.z},
                    Vec3{-h.x, -h.y,  h.z}, Vec3{ h.x, -h.y,  h.z},
                    Vec3{ h.x,  h.y,  h.z}, Vec3{-h.x,  h.y,  h.z}
                };
                constexpr std::array<std::pair<int, int>, 12> box_edges = {{
                    {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
                }};
                double best_d = thickness;
                double best_s = 0.5;
                Vec3 best_dir_loc{0.0, 1.0, 0.0};
                bool hit = false;
                for (const auto& [bi, bj] : box_edges) {
                    double s = 0.0, t = 0.0;
                    Vec3 c1{}, c2{};
                    closest_points_segments(au, av, corners[bi], corners[bj], s, t, c1, c2);
                    if (s <= 1e-4 || s >= 1.0 - 1e-4) continue;
                    const double d = vec_len(c1 - c2);
                    if (d < best_d) {
                        best_d = d;
                        best_s = s;
                        best_dir_loc = vec_unit(c1 - c2, {0.0, 1.0, 0.0});
                        hit = true;
                    }
                }
                if (hit) {
                    apply_edge_push(best_s, quat_rotate_vec(q, best_dir_loc), thickness - best_d, box.friction);
                }
            }
        }

        // 4. Triangle mesh colliders (per-component closest edge-triangle & intersection)
        struct EdgeMeshCompHit {
            std::uint32_t component{0};
            bool intersected{false};
            double hit_t{2.0};
            Vec3 hit_point{};
            Vec3 hit_normal{};
            double dist_sq{std::numeric_limits<double>::infinity()};
            double s{0.5};
            Vec3 c_cloth{};
            Vec3 c_tri{};
            Vec3 n_pseudo{};
        };
        auto query_edge_components = [&](const TriangleMeshCollider& mc, double pad) {
            std::vector<EdgeMeshCompHit> hits;
            if (mc.bvh_nodes.empty()) return hits;
            Bounds eb = empty_bounds();
            expand_bounds(eb, pu);
            expand_bounds(eb, pv);
            eb = pad_bounds(eb, pad);
            if (!bounds_overlap(eb, mc.bvh_nodes[0].bounds)) return hits;

            bvh_query_aabb(mc, eb, [&](std::uint32_t ti) {
                const auto& tri = mc.triangles[ti];
                const Vec3 va = mc.vertices[tri.a];
                const Vec3 vb = mc.vertices[tri.b];
                const Vec3 vc = mc.vertices[tri.c];

                auto get_comp = [&]() -> EdgeMeshCompHit& {
                    auto it = std::find_if(hits.begin(), hits.end(),
                                           [&](const EdgeMeshCompHit& h) { return h.component == tri.component; });
                    if (it != hits.end()) return *it;
                    EdgeMeshCompHit entry;
                    entry.component = tri.component;
                    hits.push_back(entry);
                    return hits.back();
                };
                EdgeMeshCompHit& rec = get_comp();

                double t_hit = 0.0;
                Vec3 hit{};
                if (segment_intersects_triangle(pu, pv, va, vb, vc, t_hit, hit)) {
                    if (!rec.intersected || t_hit < rec.hit_t) {
                        rec.intersected = true;
                        rec.hit_t = t_hit;
                        rec.hit_point = hit;
                        rec.hit_normal = tri.face_normal;
                    }
                }

                // Endpoints to triangle interior/edges/vertices
                for (int ep = 0; ep < 2; ++ep) {
                    const Vec3 p_ep = ep == 0 ? pu : pv;
                    TriFeature feat = TriFeature::Face;
                    const Vec3 q = closest_point_triangle(p_ep, va, vb, vc, feat);
                    const double d2 = vec_len_sq(p_ep - q);
                    if (d2 < rec.dist_sq) {
                        rec.dist_sq = d2;
                        rec.s = ep == 0 ? 0.0 : 1.0;
                        rec.c_cloth = p_ep;
                        rec.c_tri = q;
                        rec.n_pseudo = triangle_feature_normal(tri, feat);
                    }
                }

                // Edge [pu, pv] vs triangle edges
                const std::array<std::tuple<Vec3, Vec3, Vec3, Vec3, Vec3>, 3> tri_edges = {
                    std::tuple{va, vb, tri.edge_normal_ab, tri.pseudo_a, tri.pseudo_b},
                    std::tuple{vb, vc, tri.edge_normal_bc, tri.pseudo_b, tri.pseudo_c},
                    std::tuple{vc, va, tri.edge_normal_ca, tri.pseudo_c, tri.pseudo_a}
                };
                for (const auto& [ea, eb_p, e_nrm, pa_n, pb_n] : tri_edges) {
                    double s = 0.0, t = 0.0;
                    Vec3 c_cloth{}, c_tri{};
                    closest_points_segments(pu, pv, ea, eb_p, s, t, c_cloth, c_tri);
                    const double d2 = vec_len_sq(c_cloth - c_tri);
                    if (d2 < rec.dist_sq) {
                        rec.dist_sq = d2;
                        rec.s = s;
                        rec.c_cloth = c_cloth;
                        rec.c_tri = c_tri;
                        Vec3 n_p = e_nrm;
                        if (t <= 1e-4) n_p = pa_n;
                        else if (t >= 1.0 - 1e-4) n_p = pb_n;
                        rec.n_pseudo = n_p;
                    }
                }
            });
            std::sort(hits.begin(), hits.end(),
                      [](const EdgeMeshCompHit& a, const EdgeMeshCompHit& b) {
                          return a.dist_sq < b.dist_sq;
                      });
            return hits;
        };

        for (const auto& mc : world.meshes) {
            const auto hits = query_edge_components(mc, std::max(thickness * 2.0, 0.02));
            for (const auto& rec : hits) {
                if (rec.intersected) {
                    Vec3 dir = rec.hit_normal;
                    if (!mc.component_closed[rec.component]) {
                        const Vec3 prev_mid = (prev_u + prev_v) * 0.5;
                        if (dot(prev_mid - rec.hit_point, dir) < 0.0) dir = dir * -1.0;
                    }
                    apply_edge_push(rec.hit_t, dir, thickness, mc.friction);
                }
                if (std::isfinite(rec.dist_sq) && rec.s > 1e-4 && rec.s < 1.0 - 1e-4) {
                    const double dist = std::sqrt(rec.dist_sq);
                    const double side = dot(rec.c_cloth - rec.c_tri, rec.n_pseudo);
                    const bool closed = mc.component_closed[rec.component];
                    const double d_signed = closed ? (side >= 0.0 ? dist : -dist) : dist;
                    if (d_signed < thickness) {
                        Vec3 dir = rec.n_pseudo;
                        if (closed) {
                            if (side >= 0.0 && dist > 1e-12) dir = (rec.c_cloth - rec.c_tri) * (1.0 / dist);
                            else if (side < 0.0 && dist > 1e-12) dir = (rec.c_tri - rec.c_cloth) * (1.0 / dist);
                        } else {
                            const Vec3 prev_c = prev_u * (1.0 - rec.s) + prev_v * rec.s;
                            if (dot(prev_c - rec.c_tri, rec.n_pseudo) < 0.0) dir = rec.n_pseudo * -1.0;
                        }
                        apply_edge_push(rec.s, dir, thickness - d_signed, mc.friction);
                    }
                }
            }
        }
    }
}

void resolve_self_collisions(ClothState& state, double thickness) {
    if (thickness <= 0.0 || state.positions.size() < 2) return;
    const double min_dist = 2.0 * thickness;
    const double cell_size = min_dist;
    const double inv_cell = 1.0 / cell_size;

    // Build deterministic exclusion set of 1-ring constraint pairs so adjacent particles don't repel.
    std::vector<std::uint64_t> excluded;
    excluded.reserve(state.distance_constraints.size());
    for (const auto& dc : state.distance_constraints) {
        const std::uint32_t a = std::min(dc.i, dc.j);
        const std::uint32_t b = std::max(dc.i, dc.j);
        excluded.push_back((static_cast<std::uint64_t>(a) << 32) | b);
    }
    std::sort(excluded.begin(), excluded.end());
    excluded.erase(std::unique(excluded.begin(), excluded.end()), excluded.end());

    using Cell = std::array<std::int64_t, 3>;
    std::map<Cell, std::vector<std::uint32_t>> grid;
    const std::size_t n = state.positions.size();
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(n); ++i) {
        const Vec3 p = state.positions[i];
        const Cell c{
            static_cast<std::int64_t>(std::floor(p.x * inv_cell)),
            static_cast<std::int64_t>(std::floor(p.y * inv_cell)),
            static_cast<std::int64_t>(std::floor(p.z * inv_cell))
        };
        grid[c].push_back(i);
    }

    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(n); ++i) {
        const Vec3 pi = state.positions[i];
        const Cell c{
            static_cast<std::int64_t>(std::floor(pi.x * inv_cell)),
            static_cast<std::int64_t>(std::floor(pi.y * inv_cell)),
            static_cast<std::int64_t>(std::floor(pi.z * inv_cell))
        };
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const auto it = grid.find({c[0] + dx, c[1] + dy, c[2] + dz});
                    if (it == grid.end()) continue;
                    for (std::uint32_t j : it->second) {
                        if (j <= i) continue;
                        const std::uint64_t key = (static_cast<std::uint64_t>(i) << 32) | j;
                        if (std::binary_search(excluded.begin(), excluded.end(), key)) continue;
                        const double rest_d = vec_len(state.rest_positions[i] - state.rest_positions[j]);
                        if (rest_d < min_dist) continue;

                        const double wi = state.pinned[i] ? 0.0 : state.inv_masses[i];
                        const double wj = state.pinned[j] ? 0.0 : state.inv_masses[j];
                        const double w_sum = wi + wj;
                        if (w_sum <= 0.0) continue;

                        const Vec3 diff = state.positions[i] - state.positions[j];
                        const double d = vec_len(diff);
                        if (d < min_dist && d > 1e-12) {
                            const Vec3 corr = diff * ((min_dist - d) / d);
                            state.positions[i] = state.positions[i] + corr * (wi / w_sum);
                            state.positions[j] = state.positions[j] - corr * (wj / w_sum);
                        }
                    }
                }
            }
        }
    }
}

// Compute smooth outward normals for an indexed triangle mesh.
void compute_smooth_normals(Mesh& m) {
    for (auto& v : m.vertices) {
        v.normal = {};
    }
    for (std::size_t k = 0; k < m.indices.size(); k += 3) {
        const auto i0 = m.indices[k];
        const auto i1 = m.indices[k + 1];
        const auto i2 = m.indices[k + 2];
        const Vec3 a = m.vertices[i0].position;
        const Vec3 b = m.vertices[i1].position;
        const Vec3 c = m.vertices[i2].position;
        const Vec3 n = cross(b - a, c - a);
        m.vertices[i0].normal = m.vertices[i0].normal + n;
        m.vertices[i1].normal = m.vertices[i1].normal + n;
        m.vertices[i2].normal = m.vertices[i2].normal + n;
    }
    for (auto& v : m.vertices) {
        v.normal = vec_unit(v.normal, {0.0, 1.0, 0.0});
        if (v.tangent) {
            auto& t = *v.tangent;
            Vec3 dir = vec_unit({t.x, t.y, t.z});
            dir = dir - v.normal * dot(v.normal, dir);
            if (vec_len(dir) < 1e-10) {
                const Vec3 ax = std::abs(v.normal.x) < 0.8 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
                dir = cross(ax, v.normal);
            }
            dir = vec_unit(dir, {1.0, 0.0, 0.0});
            t.x = dir.x;
            t.y = dir.y;
            t.z = dir.z;
        }
    }
}

Mesh make_unit_icosphere(unsigned subdivisions) {
    const double phi = (1.0 + std::sqrt(5.0)) * 0.5;
    std::vector<Vec3> verts = {
        {-1,  phi, 0}, { 1,  phi, 0}, {-1, -phi, 0}, { 1, -phi, 0},
        { 0, -1,  phi}, { 0,  1,  phi}, { 0, -1, -phi}, { 0,  1, -phi},
        { phi, 0, -1}, { phi, 0,  1}, {-phi, 0, -1}, {-phi, 0,  1}
    };
    for (auto& v : verts) v = vec_unit(v);
    std::vector<std::uint32_t> tris = {
        0,11,5, 0,5,1, 0,1,7, 0,7,10, 0,10,11,
        1,5,9, 5,11,4, 11,10,2, 10,7,6, 7,1,8,
        3,9,4, 3,4,2, 3,2,6, 3,6,8, 3,8,9,
        4,9,5, 2,4,11, 6,2,10, 8,6,7, 9,8,1
    };

    for (unsigned s = 0; s < subdivisions; ++s) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> mid_cache;
        auto get_mid = [&](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
            const std::pair<std::uint32_t, std::uint32_t> key{std::min(a, b), std::max(a, b)};
            auto [it, ins] = mid_cache.emplace(key, static_cast<std::uint32_t>(verts.size()));
            if (ins) {
                verts.push_back(vec_unit((verts[a] + verts[b]) * 0.5));
            }
            return it->second;
        };
        std::vector<std::uint32_t> next_tris;
        next_tris.reserve(tris.size() * 4);
        for (std::size_t k = 0; k < tris.size(); k += 3) {
            const std::uint32_t a = tris[k], b = tris[k + 1], c = tris[k + 2];
            const std::uint32_t ab = get_mid(a, b);
            const std::uint32_t bc = get_mid(b, c);
            const std::uint32_t ca = get_mid(c, a);
            next_tris.insert(next_tris.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        tris = std::move(next_tris);
    }

    Mesh out;
    out.name = "sphere";
    out.vertices.reserve(verts.size());
    for (const auto& p : verts) {
        const double u = 0.5 + std::atan2(p.z, p.x) / (2.0 * kPi);
        const double v = 0.5 - std::asin(std::clamp(p.y, -1.0, 1.0)) / kPi;
        out.vertices.push_back({p, p, {u, v}, std::nullopt});
    }
    out.indices = std::move(tris);
    return out;
}

Mesh make_collider_mesh_box(Vec3 center, Vec3 half, Vec4 rot, std::size_t mat) {
    const Vec4 q = quat_unit_checked(rot, "box rotation");
    const std::array<Vec3, 8> corners = {
        Vec3{-half.x, -half.y, -half.z}, Vec3{ half.x, -half.y, -half.z},
        Vec3{ half.x,  half.y, -half.z}, Vec3{-half.x,  half.y, -half.z},
        Vec3{-half.x, -half.y,  half.z}, Vec3{ half.x, -half.y,  half.z},
        Vec3{ half.x,  half.y,  half.z}, Vec3{-half.x,  half.y,  half.z}
    };
    Mesh m;
    m.name = "collider_box";
    m.material = mat;
    for (const auto& c : corners) {
        m.vertices.push_back({center + quat_rotate_vec(q, c), {0, 1, 0}, {0, 0}, std::nullopt});
    }
    m.indices = {
        0,2,1, 0,3,2, // -Z
        4,5,6, 4,6,7, // +Z
        0,1,5, 0,5,4, // -Y
        3,7,6, 3,6,2, // +Y
        0,4,7, 0,7,3, // -X
        1,2,6, 1,6,5  // +X
    };
    compute_smooth_normals(m);
    return m;
}

Mesh make_collider_mesh_capsule(const CapsuleCollider& cap, std::size_t mat) {
    const Vec3 ab = cap.b - cap.a;
    const double ab_len = vec_len(ab);
    const Vec3 axis = ab_len > 1e-12 ? ab * (1.0 / ab_len) : Vec3{0.0, 1.0, 0.0};
    const Vec3 ref = std::abs(axis.x) < 0.8 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    const Vec3 u = vec_unit(cross(axis, ref));
    const Vec3 v = cross(axis, u);

    constexpr int kSeg = 16;
    constexpr int kRings = 6;
    Mesh m;
    m.name = "collider_capsule";
    m.material = mat;
    auto push_ring = [&](Vec3 center, double r, double h_off) {
        for (int i = 0; i < kSeg; ++i) {
            const double ang = (2.0 * kPi * i) / kSeg;
            const Vec3 rad = (u * std::cos(ang) + v * std::sin(ang)) * r;
            const Vec3 p = center + rad + axis * h_off;
            m.vertices.push_back({p, vec_unit(p - center), {static_cast<double>(i) / kSeg, 0.5}, std::nullopt});
        }
    };
    m.vertices.push_back({cap.a - axis * cap.radius, axis * -1.0, {0.5, 0.0}, std::nullopt});
    for (int r = 1; r <= kRings; ++r) {
        const double lat = -0.5 * kPi + (0.5 * kPi * r) / kRings;
        push_ring(cap.a, cap.radius * std::cos(lat), cap.radius * std::sin(lat));
    }
    for (int r = 0; r < kRings; ++r) {
        const double lat = (0.5 * kPi * r) / kRings;
        push_ring(cap.b, cap.radius * std::cos(lat), cap.radius * std::sin(lat));
    }
    m.vertices.push_back({cap.b + axis * cap.radius, axis, {0.5, 1.0}, std::nullopt});

    const std::uint32_t bot = 0;
    const std::uint32_t top = static_cast<std::uint32_t>(m.vertices.size() - 1);
    for (int i = 0; i < kSeg; ++i) {
        const int j = (i + 1) % kSeg;
        m.indices.insert(m.indices.end(), {bot, static_cast<std::uint32_t>(1 + j), static_cast<std::uint32_t>(1 + i)});
    }
    const int total_rings = 2 * kRings;
    for (int r = 0; r < total_rings - 1; ++r) {
        const std::uint32_t r0 = static_cast<std::uint32_t>(1 + r * kSeg);
        const std::uint32_t r1 = r0 + kSeg;
        for (int i = 0; i < kSeg; ++i) {
            const std::uint32_t j = static_cast<std::uint32_t>((i + 1) % kSeg);
            m.indices.insert(m.indices.end(), {r0 + i, r0 + j, r1 + j, r0 + i, r1 + j, r1 + i});
        }
    }
    const std::uint32_t last_ring = static_cast<std::uint32_t>(1 + (total_rings - 1) * kSeg);
    for (int i = 0; i < kSeg; ++i) {
        const std::uint32_t j = static_cast<std::uint32_t>((i + 1) % kSeg);
        m.indices.insert(m.indices.end(), {last_ring + i, last_ring + j, top});
    }
    compute_smooth_normals(m);
    return m;
}

void auto_fit_camera(Scene& s) {
    if (s.nodes.empty() || s.meshes.empty()) return;
    bool has = false;
    for (const auto& n : s.nodes) {
        if (!n.meshes.empty()) { has = true; break; }
    }
    if (!has) return;
    const Bounds b = scene_bounds(s);
    const Vec3 center = (b.min + b.max) * 0.5;
    const Vec3 half = (b.max - b.min) * 0.5;
    const double radius = std::max(vec_len(half), 0.1);
    const Vec3 dir = vec_unit({3.0, 2.0, 4.0});
    s.camera.target = center;
    s.camera.position = center + dir * (radius / std::tan(45.0 * kPi / 360.0) * 1.45 + radius);
    s.camera.up = {0.0, 1.0, 0.0};
    s.camera.fov_y_degrees = 45.0;
}

} // namespace

TriangleMeshCollider TriangleMeshCollider::from_mesh(const Mesh& mesh, const Mat4& world, double friction) {
    require(finite_scalar(friction) && friction >= 0.0, "collider friction must be finite and >= 0");
    require(valid_affine(world), "collider world transform must be finite and affine");
    require(!mesh.vertices.empty() && !mesh.indices.empty() && mesh.indices.size() % 3 == 0,
            "collider mesh must have non-empty indexed triangles");
    const std::size_t n_tris = mesh.indices.size() / 3;
    require(n_tris <= kMaxColliderTriangles, "collider triangle count exceeds budget");

    TriangleMeshCollider col;
    col.friction = friction;
    col.vertices.reserve(mesh.vertices.size());
    for (const auto& v : mesh.vertices) {
        const Vec3 wp = transform_point(world, v.position);
        require(finite_vec3(wp), "non-finite transformed collider vertex");
        col.vertices.push_back(wp);
    }

    const bool flip_winding = matrix_det3(world) < 0.0;
    col.triangles.reserve(n_tris);
    for (std::size_t k = 0; k < mesh.indices.size(); k += 3) {
        Triangle t;
        t.a = mesh.indices[k];
        t.b = mesh.indices[flip_winding ? k + 2 : k + 1];
        t.c = mesh.indices[flip_winding ? k + 1 : k + 2];
        col.triangles.push_back(t);
    }
    build_triangle_collider_accel(col);
    return col;
}

TriangleMeshCollider TriangleMeshCollider::from_scene(const Scene& scene, double friction) {
    require(finite_scalar(friction) && friction >= 0.0, "collider friction must be finite and >= 0");
    std::vector<Mat4> worlds;
    try {
        validate_scene(scene);
        worlds = world_transforms(scene);
    } catch (const std::exception& e) {
        fail(std::string("invalid collider scene: ") + e.what());
    }

    TriangleMeshCollider col;
    col.friction = friction;
    col.source_scene = scene;
    col.has_source_scene = true;

    for (std::size_t ni = 0; ni < scene.nodes.size(); ++ni) {
        const Mat4& world = worlds[ni];
        const bool flip_winding = matrix_det3(world) < 0.0;
        for (std::size_t mid : scene.nodes[ni].meshes) {
            const Mesh& m = scene.meshes[mid];
            require(col.triangles.size() + m.indices.size() / 3 <= kMaxColliderTriangles,
                    "scene collider triangle count exceeds budget");
            const std::uint32_t v_offset = static_cast<std::uint32_t>(col.vertices.size());
            require(col.vertices.size() + m.vertices.size() <= kMaxColliderTriangles * 3,
                    "scene collider vertex count exceeds budget");
            for (const auto& v : m.vertices) {
                const Vec3 wp = transform_point(world, v.position);
                require(finite_vec3(wp), "non-finite world vertex in collider scene");
                col.vertices.push_back(wp);
            }
            for (std::size_t k = 0; k < m.indices.size(); k += 3) {
                Triangle t;
                t.a = v_offset + m.indices[k];
                t.b = v_offset + m.indices[flip_winding ? k + 2 : k + 1];
                t.c = v_offset + m.indices[flip_winding ? k + 1 : k + 2];
                col.triangles.push_back(t);
            }
        }
    }
    build_triangle_collider_accel(col);
    return col;
}

TriangleMeshCollider TriangleMeshCollider::from_posed_asset(
    const AnimatedAsset& asset, const Pose& pose, double friction) {
    Scene baked;
    try {
        baked = bake_pose(asset, pose);
    } catch (const std::exception& e) {
        fail(std::string("failed to bake posed asset for collider: ") + e.what());
    }
    return from_scene(baked, friction);
}

void CollisionWorld::add_plane(const PlaneCollider& p) {
    require(planes.size() + spheres.size() + capsules.size() + boxes.size() + meshes.size() < kMaxColliders,
            "collider count exceeds budget");
    require(finite_vec3(p.point), "invalid plane collider point");
    (void)vec_unit_checked(p.normal, "invalid plane collider normal");
    require(finite_scalar(p.friction) && p.friction >= 0.0, "invalid plane collider friction");
    PlaneCollider clean = p;
    clean.normal = vec_unit_checked(p.normal, "invalid plane collider normal");
    planes.push_back(clean);
}

void CollisionWorld::add_sphere(const SphereCollider& s) {
    require(planes.size() + spheres.size() + capsules.size() + boxes.size() + meshes.size() < kMaxColliders,
            "collider count exceeds budget");
    require(finite_vec3(s.center), "invalid sphere collider center");
    require(finite_scalar(s.radius) && s.radius > 0.0, "sphere collider radius must be positive");
    require(finite_scalar(s.friction) && s.friction >= 0.0, "invalid sphere collider friction");
    spheres.push_back(s);
}

void CollisionWorld::add_capsule(const CapsuleCollider& c) {
    require(planes.size() + spheres.size() + capsules.size() + boxes.size() + meshes.size() < kMaxColliders,
            "collider count exceeds budget");
    require(finite_vec3(c.a) && finite_vec3(c.b), "invalid capsule endpoints");
    require(finite_scalar(c.radius) && c.radius > 0.0, "capsule radius must be positive");
    require(finite_scalar(c.friction) && c.friction >= 0.0, "invalid capsule friction");
    capsules.push_back(c);
}

void CollisionWorld::add_box(const BoxCollider& b) {
    require(planes.size() + spheres.size() + capsules.size() + boxes.size() + meshes.size() < kMaxColliders,
            "collider count exceeds budget");
    require(finite_vec3(b.center), "invalid box center");
    require(finite_vec3(b.half_extents) && b.half_extents.x > 0.0 && b.half_extents.y > 0.0 && b.half_extents.z > 0.0,
            "box half_extents must be positive and finite");
    BoxCollider clean = b;
    clean.rotation = quat_unit_checked(b.rotation, "box rotation");
    require(finite_scalar(b.friction) && b.friction >= 0.0, "invalid box friction");
    boxes.push_back(clean);
}

void CollisionWorld::add_mesh(const Mesh& mesh, const Mat4& world, double friction) {
    require(planes.size() + spheres.size() + capsules.size() + boxes.size() + meshes.size() < kMaxColliders,
            "collider count exceeds budget");
    meshes.push_back(TriangleMeshCollider::from_mesh(mesh, world, friction));
}

void CollisionWorld::add_scene(const Scene& scene, double friction) {
    require(planes.size() + spheres.size() + capsules.size() + boxes.size() + meshes.size() < kMaxColliders,
            "collider count exceeds budget");
    meshes.push_back(TriangleMeshCollider::from_scene(scene, friction));
}

void CollisionWorld::add_posed_asset(const AnimatedAsset& asset, const Pose& pose, double friction) {
    require(planes.size() + spheres.size() + capsules.size() + boxes.size() + meshes.size() < kMaxColliders,
            "collider count exceeds budget");
    meshes.push_back(TriangleMeshCollider::from_posed_asset(asset, pose, friction));
}

void CollisionWorld::validate() const {
    const std::size_t total = planes.size() + spheres.size() + capsules.size() + boxes.size() + meshes.size();
    require(total <= kMaxColliders, "collider count exceeds budget");
    for (const auto& p : planes) {
        require(finite_vec3(p.point), "invalid plane point");
        (void)vec_unit_checked(p.normal, "invalid plane normal");
        require(finite_scalar(p.friction) && p.friction >= 0.0, "invalid plane friction");
    }
    for (const auto& s : spheres) {
        require(finite_vec3(s.center) && finite_scalar(s.radius) && s.radius > 0.0 &&
                finite_scalar(s.friction) && s.friction >= 0.0, "invalid sphere collider");
    }
    for (const auto& c : capsules) {
        require(finite_vec3(c.a) && finite_vec3(c.b) && finite_scalar(c.radius) && c.radius > 0.0 &&
                finite_scalar(c.friction) && c.friction >= 0.0, "invalid capsule collider");
    }
    for (const auto& b : boxes) {
        require(finite_vec3(b.center) && finite_vec3(b.half_extents) &&
                b.half_extents.x > 0.0 && b.half_extents.y > 0.0 && b.half_extents.z > 0.0 &&
                finite_scalar(b.friction) && b.friction >= 0.0, "invalid box collider");
        (void)quat_unit_checked(b.rotation, "invalid box rotation");
    }
    std::size_t total_tris = 0;
    for (const auto& m : meshes) {
        require(!m.vertices.empty() && !m.triangles.empty() && m.bvh_nodes.size() >= 1,
                "uninitialized triangle mesh collider");
        require(finite_scalar(m.friction) && m.friction >= 0.0, "invalid mesh collider friction");
        total_tris += m.triangles.size();
        require(total_tris <= kMaxColliderTriangles, "total collider triangles exceed budget");
    }
}

void ClothState::pin_vertex(std::size_t particle_idx) {
    require(particle_idx < positions.size(), "pin_vertex index out of range");
    pinned[particle_idx] = true;
    inv_masses[particle_idx] = 0.0;
    velocities[particle_idx] = {};
    prev_positions[particle_idx] = positions[particle_idx];
}

void ClothState::pin_vertex(std::size_t particle_idx, Vec3 position) {
    require(particle_idx < positions.size(), "pin_vertex index out of range");
    require(finite_vec3(position), "pin_vertex position must be finite");
    positions[particle_idx] = position;
    prev_positions[particle_idx] = position;
    velocities[particle_idx] = {};
    pinned[particle_idx] = true;
    inv_masses[particle_idx] = 0.0;
}

void ClothState::unpin_vertex(std::size_t particle_idx, double mass_kg) {
    require(particle_idx < positions.size(), "unpin_vertex index out of range");
    require(finite_scalar(mass_kg) && mass_kg > 0.0, "unpin_vertex mass_kg must be finite and positive");
    pinned[particle_idx] = false;
    inv_masses[particle_idx] = 1.0 / mass_kg;
}

void ClothState::validate() const {
    validate_params(params);
    const std::size_t n = positions.size();
    require(n > 0 && n <= kMaxParticles, "particle count must be in [1, kMaxParticles]");
    require(prev_positions.size() == n && velocities.size() == n &&
            rest_positions.size() == n && inv_masses.size() == n && pinned.size() == n,
            "particle array size mismatch");
    for (std::size_t i = 0; i < n; ++i) {
        require(finite_vec3(positions[i]) && finite_vec3(prev_positions[i]) &&
                finite_vec3(velocities[i]) && finite_vec3(rest_positions[i]),
                "non-finite particle vector");
        require(finite_scalar(inv_masses[i]) && inv_masses[i] >= 0.0,
                "invalid inverse mass");
    }
    require(surface_indices.size() % 3 == 0 && surface_indices.size() / 3 <= kMaxTriangles,
            "invalid surface triangle count");
    if (!surface_indices.empty()) {
        const std::size_t sv = surface_to_particle.size();
        require(sv > 0 && sv <= kMaxParticles, "surface_to_particle must map surface vertices");
        for (std::uint32_t p_idx : surface_to_particle) {
            require(p_idx < n, "surface_to_particle entry out of range");
        }
        for (std::uint32_t idx : surface_indices) {
            require(idx < sv, "surface triangle index out of range");
        }
        require(uvs.empty() || uvs.size() == sv, "uv count mismatch");
        require(has_tangent.empty() || (has_tangent.size() == sv && tangents.size() == sv),
                "tangent array mismatch");
    }
    require(tetrahedra.size() <= kMaxTetrahedra, "tetrahedra count exceeds budget");
    require(distance_constraints.size() + bending_constraints.size() + tetrahedra.size() <= kMaxConstraints,
            "constraint count exceeds budget");
    for (const auto& dc : distance_constraints) {
        require(dc.i < n && dc.j < n, "distance constraint index out of range");
        require(finite_scalar(dc.rest_length) && dc.rest_length >= 0.0, "invalid constraint rest_length");
        require(finite_scalar(dc.compliance) && dc.compliance >= 0.0, "invalid constraint compliance");
    }
    for (const auto& bc : bending_constraints) {
        require(bc.a < n && bc.b < n && bc.c < n && bc.d < n, "bending constraint index out of range");
        require(finite_scalar(bc.rest_angle) && finite_scalar(bc.rest_area_sum) &&
                finite_scalar(bc.rest_edge_len_sq) && finite_scalar(bc.compliance) &&
                bc.compliance >= 0.0, "invalid bending constraint");
    }
    for (const auto& tet : tetrahedra) {
        require(tet.i0 < n && tet.i1 < n && tet.i2 < n && tet.i3 < n, "tetrahedron index out of range");
        require(finite_scalar(tet.rest_volume) && tet.rest_volume > 0.0 &&
                finite_scalar(tet.compliance) && tet.compliance >= 0.0, "invalid tetrahedron");
    }
}

ClothState make_cloth_grid(
    std::size_t nx, std::size_t ny,
    double width_m, double height_m,
    Vec3 origin, const ClothParams& params, bool in_xz_plane) {
    validate_params(params);
    require(nx > 0 && ny > 0, "cloth grid subdivisions must be positive");
    require(finite_scalar(width_m) && width_m > 0.0 && finite_scalar(height_m) && height_m > 0.0,
            "cloth grid dimensions must be finite and positive");
    require(finite_vec3(origin), "cloth grid origin must be finite");
    require(nx <= kMaxParticles && ny <= kMaxParticles && (nx + 1) <= kMaxParticles / (ny + 1),
            "cloth grid particle count exceeds budget");
    require(nx * ny * 2 <= kMaxTriangles, "cloth grid triangle count exceeds budget");

    Mesh m;
    m.name = "cloth_grid";
    const std::size_t cols = nx + 1;
    const std::size_t rows = ny + 1;
    m.vertices.reserve(cols * rows);
    for (std::size_t iy = 0; iy < rows; ++iy) {
        const double v = static_cast<double>(iy) / static_cast<double>(ny);
        for (std::size_t ix = 0; ix < cols; ++ix) {
            const double u = static_cast<double>(ix) / static_cast<double>(nx);
            Vec3 pos;
            Vec3 nrm;
            if (in_xz_plane) {
                pos = {origin.x + (u - 0.5) * width_m, origin.y, origin.z + (v - 0.5) * height_m};
                nrm = {0.0, 1.0, 0.0};
            } else {
                pos = {origin.x + (u - 0.5) * width_m, origin.y + (0.5 - v) * height_m, origin.z};
                nrm = {0.0, 0.0, 1.0};
            }
            m.vertices.push_back({pos, nrm, {u, v}, std::nullopt});
        }
    }
    m.indices.reserve(nx * ny * 6);
    for (std::size_t iy = 0; iy < ny; ++iy) {
        for (std::size_t ix = 0; ix < nx; ++ix) {
            const std::uint32_t v00 = static_cast<std::uint32_t>(iy * cols + ix);
            const std::uint32_t v10 = v00 + 1;
            const std::uint32_t v01 = v00 + static_cast<std::uint32_t>(cols);
            const std::uint32_t v11 = v01 + 1;
            // +Y outward CCW in XZ plane, +Z outward CCW in XY plane.
            m.indices.insert(m.indices.end(), {v00, v01, v11, v00, v11, v10});
        }
    }
    ClothParams grid_params = params;
    grid_params.is_soft_body = false;
    return make_cloth_from_mesh(m, grid_params);
}

ClothState make_cloth_from_mesh(const Mesh& mesh, const ClothParams& params) {
    validate_params(params);
    require(!mesh.vertices.empty() && !mesh.indices.empty() && mesh.indices.size() % 3 == 0,
            "cloth mesh must contain non-empty indexed triangles");
    require(mesh.vertices.size() <= kMaxParticles, "cloth mesh vertices exceed budget");
    require(mesh.indices.size() / 3 <= kMaxTriangles, "cloth mesh triangles exceed budget");

    ClothState state;
    state.name = mesh.name.empty() ? "cloth" : mesh.name;
    state.material = mesh.material;
    state.params = params;

    const std::size_t sv = mesh.vertices.size();
    state.surface_to_particle.resize(sv);
    state.uvs.reserve(sv);
    state.has_tangent.reserve(sv);
    state.tangents.reserve(sv);

    for (std::size_t i = 0; i < sv; ++i) {
        const auto& v = mesh.vertices[i];
        require(finite_vec3(v.position), "non-finite vertex position in cloth mesh");
        require(finite_scalar(v.uv.x) && finite_scalar(v.uv.y), "non-finite UV in cloth mesh");
        state.uvs.push_back(v.uv);
        state.has_tangent.push_back(v.tangent.has_value());
        state.tangents.push_back(v.tangent.value_or(Vec4{1, 0, 0, 1}));
    }
    for (std::uint32_t idx : mesh.indices) {
        require(idx < sv, "cloth mesh index out of range");
    }
    state.surface_indices = mesh.indices;

    if (params.weld_seams) {
        constexpr double kSeamTol = 1e-9;
        using Cell = std::array<std::int64_t, 3>;
        std::map<Cell, std::vector<std::uint32_t>> grid;
        for (std::size_t i = 0; i < sv; ++i) {
            const Vec3 p = mesh.vertices[i].position;
            const Cell cell{
                static_cast<std::int64_t>(std::floor(p.x / kSeamTol)),
                static_cast<std::int64_t>(std::floor(p.y / kSeamTol)),
                static_cast<std::int64_t>(std::floor(p.z / kSeamTol))
            };
            std::uint32_t hit = std::numeric_limits<std::uint32_t>::max();
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const auto it = grid.find({cell[0] + dx, cell[1] + dy, cell[2] + dz});
                        if (it == grid.end()) continue;
                        for (std::uint32_t pid : it->second) {
                            if (vec_len(p - state.positions[pid]) <= kSeamTol) {
                                hit = std::min(hit, pid);
                            }
                        }
                    }
                }
            }
            if (hit == std::numeric_limits<std::uint32_t>::max()) {
                hit = static_cast<std::uint32_t>(state.positions.size());
                state.positions.push_back(p);
                grid[cell].push_back(hit);
            }
            state.surface_to_particle[i] = hit;
        }
    } else {
        state.positions.reserve(sv);
        for (std::size_t i = 0; i < sv; ++i) {
            state.positions.push_back(mesh.vertices[i].position);
            state.surface_to_particle[i] = static_cast<std::uint32_t>(i);
        }
    }

    const std::size_t np = state.positions.size();
    state.prev_positions = state.positions;
    state.rest_positions = state.positions;
    state.velocities.assign(np, Vec3{});
    state.pinned.assign(np, false);

    // Area-weighted vertex masses
    std::vector<double> masses(np, 0.0);
    double total_area = 0.0;
    for (std::size_t k = 0; k < state.surface_indices.size(); k += 3) {
        const std::uint32_t i0 = state.surface_to_particle[state.surface_indices[k]];
        const std::uint32_t i1 = state.surface_to_particle[state.surface_indices[k + 1]];
        const std::uint32_t i2 = state.surface_to_particle[state.surface_indices[k + 2]];
        const double area = 0.5 * vec_len(cross(
            state.positions[i1] - state.positions[i0],
            state.positions[i2] - state.positions[i0]));
        total_area += area;
        const double share = (area / 3.0) * params.area_density_kg_m2;
        masses[i0] += share;
        masses[i1] += share;
        masses[i2] += share;
    }
    require(total_area > 1e-12, "cloth mesh has degenerate zero surface area");
    const double min_mass = (total_area * params.area_density_kg_m2) / static_cast<double>(np) * 1e-4;
    state.inv_masses.resize(np);
    for (std::size_t i = 0; i < np; ++i) {
        const double m = std::max(masses[i], min_mass);
        state.inv_masses[i] = 1.0 / m;
    }

    populate_surface_constraints(
        state, true, params.add_shear_constraints, params.add_bending_constraints);
    state.validate();
    return state;
}

ClothState make_soft_box(
    Vec3 lo, Vec3 hi, std::size_t nx, std::size_t ny, std::size_t nz, const ClothParams& params) {
    validate_params(params);
    require(finite_vec3(lo) && finite_vec3(hi), "soft box bounds must be finite");
    require(lo.x < hi.x && lo.y < hi.y && lo.z < hi.z, "soft box requires lo < hi on all axes");
    require(nx > 0 && ny > 0 && nz > 0, "soft box grid subdivisions must be positive");
    require(nx <= 100 && ny <= 100 && nz <= 100, "soft box subdivision exceeds lattice limit");
    const std::size_t nv = (nx + 1) * (ny + 1) * (nz + 1);
    const std::size_t ntets = 6 * nx * ny * nz;
    require(nv <= kMaxParticles && ntets <= kMaxTetrahedra, "soft box exceeds particle/tetrahedra budget");

    auto grid_idx = [&](std::size_t i, std::size_t j, std::size_t k) {
        return (k * (ny + 1) + j) * (nx + 1) + i;
    };

    // Place boundary vertices first so surface_to_particle maps cleanly 0..S-1.
    std::vector<std::uint32_t> grid_to_particle(nv);
    std::vector<Vec3> particle_pos;
    particle_pos.reserve(nv);
    std::vector<Vec2> surface_uvs;
    std::size_t surface_count = 0;

    for (std::size_t k = 0; k <= nz; ++k) {
        for (std::size_t j = 0; j <= ny; ++j) {
            for (std::size_t i = 0; i <= nx; ++i) {
                if (i == 0 || i == nx || j == 0 || j == ny || k == 0 || k == nz) {
                    const double u = static_cast<double>(i) / static_cast<double>(nx);
                    const double v = static_cast<double>(j) / static_cast<double>(ny);
                    const double w = static_cast<double>(k) / static_cast<double>(nz);
                    const Vec3 p{
                        lo.x + (hi.x - lo.x) * u,
                        lo.y + (hi.y - lo.y) * v,
                        lo.z + (hi.z - lo.z) * w
                    };
                    grid_to_particle[grid_idx(i, j, k)] = static_cast<std::uint32_t>(particle_pos.size());
                    particle_pos.push_back(p);
                    surface_uvs.push_back({u, v});
                    ++surface_count;
                }
            }
        }
    }
    for (std::size_t k = 1; k < nz; ++k) {
        for (std::size_t j = 1; j < ny; ++j) {
            for (std::size_t i = 1; i < nx; ++i) {
                const Vec3 p{
                    lo.x + (hi.x - lo.x) * (static_cast<double>(i) / static_cast<double>(nx)),
                    lo.y + (hi.y - lo.y) * (static_cast<double>(j) / static_cast<double>(ny)),
                    lo.z + (hi.z - lo.z) * (static_cast<double>(k) / static_cast<double>(nz))
                };
                grid_to_particle[grid_idx(i, j, k)] = static_cast<std::uint32_t>(particle_pos.size());
                particle_pos.push_back(p);
            }
        }
    }

    ClothState state;
    state.name = "soft_box";
    state.params = params;
    state.params.is_soft_body = true;
    state.positions = std::move(particle_pos);
    state.prev_positions = state.positions;
    state.rest_positions = state.positions;
    state.velocities.assign(nv, Vec3{});
    state.pinned.assign(nv, false);
    state.uvs = std::move(surface_uvs);
    state.surface_to_particle.resize(surface_count);
    std::iota(state.surface_to_particle.begin(), state.surface_to_particle.end(), 0u);

    auto P = [&](std::size_t i, std::size_t j, std::size_t k) -> std::uint32_t {
        return grid_to_particle[grid_idx(i, j, k)];
    };

    // Boundary surface triangles matching the Kuhn 6-tet diagonal splits on every face.
    auto add_tri = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        state.surface_indices.insert(state.surface_indices.end(), {a, b, c});
    };
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            // k = 0 (-Z face): outward normal -Z, diagonal (0,0)-(1,1)
            add_tri(P(i, j, 0), P(i + 1, j + 1, 0), P(i + 1, j, 0));
            add_tri(P(i, j, 0), P(i, j + 1, 0), P(i + 1, j + 1, 0));
            // k = nz (+Z face): outward normal +Z, diagonal (0,0)-(1,1)
            add_tri(P(i, j, nz), P(i + 1, j, nz), P(i + 1, j + 1, nz));
            add_tri(P(i, j, nz), P(i + 1, j + 1, nz), P(i, j + 1, nz));
        }
    }
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t i = 0; i < nx; ++i) {
            // j = 0 (-Y face): outward normal -Y
            add_tri(P(i, 0, k), P(i + 1, 0, k), P(i + 1, 0, k + 1));
            add_tri(P(i, 0, k), P(i + 1, 0, k + 1), P(i, 0, k + 1));
            // j = ny (+Y face): outward normal +Y
            add_tri(P(i, ny, k), P(i + 1, ny, k + 1), P(i + 1, ny, k));
            add_tri(P(i, ny, k), P(i, ny, k + 1), P(i + 1, ny, k + 1));
        }
    }
    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            // i = 0 (-X face): outward normal -X
            add_tri(P(0, j, k), P(0, j, k + 1), P(0, j + 1, k + 1));
            add_tri(P(0, j, k), P(0, j + 1, k + 1), P(0, j + 1, k));
            // i = nx (+X face): outward normal +X
            add_tri(P(nx, j, k), P(nx, j + 1, k + 1), P(nx, j, k + 1));
            add_tri(P(nx, j, k), P(nx, j + 1, k), P(nx, j + 1, k + 1));
        }
    }

    // Build 6 Kuhn tetrahedra per cell and distribute volume mass.
    std::vector<double> masses(nv, 0.0);
    std::set<std::pair<std::uint32_t, std::uint32_t>> edges;
    auto push_tet = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
        double vol = tet_signed_volume(
            state.rest_positions[a], state.rest_positions[b],
            state.rest_positions[c], state.rest_positions[d]);
        if (vol < 0.0) {
            std::swap(c, d);
            vol = -vol;
        }
        state.tetrahedra.push_back({a, b, c, d, vol, params.volume_compliance});
        state.rest_total_tet_volume_m3 += vol;
        const double share = 0.25 * vol * params.volume_density_kg_m3;
        masses[a] += share;
        masses[b] += share;
        masses[c] += share;
        masses[d] += share;
        const std::array<std::uint32_t, 4> vs{a, b, c, d};
        for (int u = 0; u < 4; ++u) {
            for (int v = u + 1; v < 4; ++v) {
                edges.emplace(std::min(vs[u], vs[v]), std::max(vs[u], vs[v]));
            }
        }
    };

    for (std::size_t k = 0; k < nz; ++k) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t i = 0; i < nx; ++i) {
                const auto v000 = P(i, j, k);
                const auto v100 = P(i + 1, j, k);
                const auto v110 = P(i + 1, j + 1, k);
                const auto v010 = P(i, j + 1, k);
                const auto v001 = P(i, j, k + 1);
                const auto v101 = P(i + 1, j, k + 1);
                const auto v111 = P(i + 1, j + 1, k + 1);
                const auto v011 = P(i, j + 1, k + 1);
                push_tet(v000, v100, v110, v111);
                push_tet(v000, v100, v111, v101);
                push_tet(v000, v010, v111, v110);
                push_tet(v000, v010, v011, v111);
                push_tet(v000, v001, v101, v111);
                push_tet(v000, v001, v111, v011);
            }
        }
    }

    state.inv_masses.resize(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        state.inv_masses[i] = 1.0 / std::max(masses[i], 1e-9);
    }

    for (const auto& [u, v] : edges) {
        const double l0 = vec_len(state.rest_positions[u] - state.rest_positions[v]);
        state.distance_constraints.push_back({u, v, l0, params.stretch_compliance, false});
    }

    state.has_closed_surface_volume = true;
    state.rest_surface_volume_m3 = compute_mesh_signed_volume(
        state.rest_positions, state.surface_to_particle, state.surface_indices);
    state.validate();
    return state;
}

ClothState make_soft_sphere(
    Vec3 center, double radius, unsigned subdivisions, unsigned radial_layers, const ClothParams& params) {
    validate_params(params);
    require(finite_vec3(center), "soft sphere center must be finite");
    require(finite_scalar(radius) && radius > 0.0, "soft sphere radius must be finite and positive");
    require(subdivisions <= 4, "soft sphere subdivisions exceed limit (max 4)");
    require(radial_layers >= 1 && radial_layers <= 8, "soft sphere radial_layers must be in [1, 8]");

    Mesh shell = make_unit_icosphere(subdivisions);
    const std::size_t vs = shell.vertices.size();
    const std::size_t nt = shell.indices.size() / 3;
    const std::size_t total_verts = vs * radial_layers + 1;
    const std::size_t total_tets = nt * (1 + 3 * (radial_layers - 1));
    require(total_verts <= kMaxParticles && total_tets <= kMaxTetrahedra,
            "soft sphere exceeds particle/tetrahedra budget");

    ClothState state;
    state.name = "soft_sphere";
    state.params = params;
    state.params.is_soft_body = true;

    // Layer 0..vs-1 is the outer surface so surface_to_particle is 0..vs-1.
    state.positions.reserve(total_verts);
    state.uvs.reserve(vs);
    for (const auto& v : shell.vertices) {
        state.positions.push_back(center + v.position * radius);
        state.uvs.push_back(v.uv);
    }
    for (unsigned layer = radial_layers - 1; layer >= 1; --layer) {
        const double r = radius * (static_cast<double>(layer) / static_cast<double>(radial_layers));
        for (const auto& v : shell.vertices) {
            state.positions.push_back(center + v.position * r);
        }
    }
    const std::uint32_t center_idx = static_cast<std::uint32_t>(state.positions.size());
    state.positions.push_back(center);

    state.prev_positions = state.positions;
    state.rest_positions = state.positions;
    state.velocities.assign(total_verts, Vec3{});
    state.pinned.assign(total_verts, false);
    state.surface_to_particle.resize(vs);
    std::iota(state.surface_to_particle.begin(), state.surface_to_particle.end(), 0u);
    state.surface_indices = shell.indices;

    std::vector<double> masses(total_verts, 0.0);
    std::set<std::pair<std::uint32_t, std::uint32_t>> edges;
    auto push_tet = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
        double vol = tet_signed_volume(
            state.rest_positions[a], state.rest_positions[b],
            state.rest_positions[c], state.rest_positions[d]);
        if (vol < 0.0) {
            std::swap(c, d);
            vol = -vol;
        }
        require(vol > 1e-15, "degenerate tetrahedron in soft sphere");
        state.tetrahedra.push_back({a, b, c, d, vol, params.volume_compliance});
        state.rest_total_tet_volume_m3 += vol;
        const double share = 0.25 * vol * params.volume_density_kg_m3;
        masses[a] += share;
        masses[b] += share;
        masses[c] += share;
        masses[d] += share;
        const std::array<std::uint32_t, 4> arr{a, b, c, d};
        for (int u = 0; u < 4; ++u) {
            for (int v = u + 1; v < 4; ++v) {
                edges.emplace(std::min(arr[u], arr[v]), std::max(arr[u], arr[v]));
            }
        }
    };

    // Innermost shell (layer offset = (radial_layers - 1) * vs) connects to center_idx.
    const std::uint32_t inner_offset = static_cast<std::uint32_t>((radial_layers - 1) * vs);
    for (std::size_t k = 0; k < shell.indices.size(); k += 3) {
        push_tet(
            center_idx,
            inner_offset + shell.indices[k],
            inner_offset + shell.indices[k + 1],
            inner_offset + shell.indices[k + 2]);
    }

    // Concentric prism shells from outer (0) inward to (radial_layers - 2).
    for (unsigned l = 0; l + 1 < radial_layers; ++l) {
        const std::uint32_t outer_off = static_cast<std::uint32_t>(l * vs);
        const std::uint32_t inner_off = static_cast<std::uint32_t>((l + 1) * vs);
        for (std::size_t k = 0; k < shell.indices.size(); k += 3) {
            std::array<std::uint32_t, 3> tri = {shell.indices[k], shell.indices[k + 1], shell.indices[k + 2]};
            // Sort by base vertex index p < q < r so all side quads share matching diagonals.
            std::sort(tri.begin(), tri.end());
            const std::uint32_t p = tri[0], q = tri[1], r = tri[2];
            const std::uint32_t p0 = inner_off + p, q0 = inner_off + q, r0 = inner_off + r;
            const std::uint32_t p1 = outer_off + p, q1 = outer_off + q, r1 = outer_off + r;
            push_tet(p0, q0, r0, r1);
            push_tet(p0, q0, q1, r1);
            push_tet(p0, p1, q1, r1);
        }
    }

    state.inv_masses.resize(total_verts);
    for (std::size_t i = 0; i < total_verts; ++i) {
        state.inv_masses[i] = 1.0 / std::max(masses[i], 1e-9);
    }

    for (const auto& [u, v] : edges) {
        const double l0 = vec_len(state.rest_positions[u] - state.rest_positions[v]);
        state.distance_constraints.push_back({u, v, l0, params.stretch_compliance, false});
    }

    state.has_closed_surface_volume = true;
    state.rest_surface_volume_m3 = compute_mesh_signed_volume(
        state.rest_positions, state.surface_to_particle, state.surface_indices);
    state.validate();
    return state;
}

ClothState make_soft_body_from_closed_mesh(const Mesh& mesh, const ClothParams& params) {
    validate_params(params);
    require(!mesh.vertices.empty() && !mesh.indices.empty() && mesh.indices.size() % 3 == 0,
            "closed soft-body mesh cannot be empty");
    require(mesh.vertices.size() + 1 <= kMaxParticles && mesh.indices.size() / 3 <= kMaxTriangles,
            "closed soft-body mesh exceeds budget");

    ClothParams soft_params = params;
    soft_params.is_soft_body = true;
    soft_params.weld_seams = true;

    ClothState state = make_cloth_from_mesh(mesh, soft_params);

    // Verify closed oriented surface on particle topology.
    std::map<std::pair<std::uint32_t, std::uint32_t>, int> edge_counts;
    for (std::size_t k = 0; k < state.surface_indices.size(); k += 3) {
        const std::uint32_t a = state.surface_to_particle[state.surface_indices[k]];
        const std::uint32_t b = state.surface_to_particle[state.surface_indices[k + 1]];
        const std::uint32_t c = state.surface_to_particle[state.surface_indices[k + 2]];
        edge_counts[{std::min(a, b), std::max(a, b)}] += 1;
        edge_counts[{std::min(b, c), std::max(b, c)}] += 1;
        edge_counts[{std::min(c, a), std::max(c, a)}] += 1;
    }
    for (const auto& [ek, cnt] : edge_counts) {
        (void)ek;
        require(cnt == 2, "soft body mesh must be closed and manifold (no boundary/non-manifold edges)");
    }

    const double vol = compute_mesh_signed_volume(
        state.rest_positions, state.surface_to_particle, state.surface_indices);
    require(vol > 1e-12, "closed soft body mesh must have positive outward volume");
    state.has_closed_surface_volume = true;
    state.rest_surface_volume_m3 = vol;

    // Check if star-shaped from centroid so we can add interior hub tetrahedra.
    Vec3 centroid{};
    const std::size_t np = state.positions.size();
    for (const Vec3& p : state.rest_positions) centroid = centroid + p;
    centroid = centroid * (1.0 / static_cast<double>(np));

    bool star_shaped = true;
    for (std::size_t k = 0; k < state.surface_indices.size(); k += 3) {
        const std::uint32_t a = state.surface_to_particle[state.surface_indices[k]];
        const std::uint32_t b = state.surface_to_particle[state.surface_indices[k + 1]];
        const std::uint32_t c = state.surface_to_particle[state.surface_indices[k + 2]];
        if (tet_signed_volume(centroid, state.rest_positions[a], state.rest_positions[b], state.rest_positions[c]) <= 1e-12) {
            star_shaped = false;
            break;
        }
    }

    if (star_shaped && state.tetrahedra.size() + state.surface_indices.size() / 3 <= kMaxTetrahedra) {
        const std::uint32_t hub = static_cast<std::uint32_t>(state.positions.size());
        state.positions.push_back(centroid);
        state.prev_positions.push_back(centroid);
        state.rest_positions.push_back(centroid);
        state.velocities.push_back(Vec3{});
        state.pinned.push_back(false);
        state.inv_masses.push_back(0.0);

        std::vector<double> masses(state.positions.size(), 0.0);
        for (std::size_t k = 0; k < state.surface_indices.size(); k += 3) {
            const std::uint32_t a = state.surface_to_particle[state.surface_indices[k]];
            const std::uint32_t b = state.surface_to_particle[state.surface_indices[k + 1]];
            const std::uint32_t c = state.surface_to_particle[state.surface_indices[k + 2]];
            const double tv = tet_signed_volume(centroid, state.rest_positions[a], state.rest_positions[b], state.rest_positions[c]);
            state.tetrahedra.push_back({hub, a, b, c, tv, params.volume_compliance});
            state.rest_total_tet_volume_m3 += tv;
            const double share = 0.25 * tv * params.volume_density_kg_m3;
            masses[hub] += share;
            masses[a] += share;
            masses[b] += share;
            masses[c] += share;
        }
        for (std::size_t i = 0; i < state.positions.size(); ++i) {
            state.inv_masses[i] = 1.0 / std::max(masses[i], 1e-9);
        }
        for (std::size_t i = 0; i < hub; ++i) {
            const double l0 = vec_len(state.rest_positions[i] - centroid);
            state.distance_constraints.push_back({
                static_cast<std::uint32_t>(i), hub, l0, params.stretch_compliance, false});
        }
    } else {
        // Non-star closed shell: scale particle masses to total volumetric mass,
        // relying on surface constraints + global closed-surface volume preservation.
        double cur_mass = 0.0;
        for (double w : state.inv_masses) cur_mass += (w > 0.0 ? 1.0 / w : 0.0);
        const double target_mass = vol * params.volume_density_kg_m3;
        if (cur_mass > 1e-12 && target_mass > 1e-12) {
            const double scale = cur_mass / target_mass;
            for (double& w : state.inv_masses) w *= scale;
        }
    }

    state.validate();
    return state;
}

ClothState make_soft_body_from_tets(
    const Mesh& surface_mesh, const std::vector<Tetrahedron>& tetrahedra, const ClothParams& params) {
    validate_params(params);
    require(!surface_mesh.vertices.empty() && !surface_mesh.indices.empty() && surface_mesh.indices.size() % 3 == 0,
            "soft body surface mesh cannot be empty");
    require(!tetrahedra.empty() && tetrahedra.size() <= kMaxTetrahedra,
            "tetrahedra list must be non-empty and within budget");

    ClothParams soft_params = params;
    soft_params.is_soft_body = true;

    ClothState state = make_cloth_from_mesh(surface_mesh, soft_params);
    const std::size_t np = state.positions.size();
    std::vector<double> masses(np, 0.0);
    std::set<std::pair<std::uint32_t, std::uint32_t>> existing_edges;
    for (const auto& dc : state.distance_constraints) {
        existing_edges.emplace(std::min(dc.i, dc.j), std::max(dc.i, dc.j));
    }

    for (const auto& t_in : tetrahedra) {
        require(t_in.i0 < np && t_in.i1 < np && t_in.i2 < np && t_in.i3 < np,
                "tetrahedron vertex index out of range");
        Tetrahedron t = t_in;
        double vol = tet_signed_volume(
            state.rest_positions[t.i0], state.rest_positions[t.i1],
            state.rest_positions[t.i2], state.rest_positions[t.i3]);
        if (vol < 0.0) {
            std::swap(t.i2, t.i3);
            vol = -vol;
        }
        require(vol > 1e-12, "degenerate zero-volume tetrahedron");
        t.rest_volume = vol;
        t.compliance = t_in.compliance > 0.0 ? t_in.compliance : params.volume_compliance;
        require(finite_scalar(t.compliance) && t.compliance >= 0.0, "invalid tetrahedron compliance");
        state.tetrahedra.push_back(t);
        state.rest_total_tet_volume_m3 += vol;

        const double share = 0.25 * vol * params.volume_density_kg_m3;
        masses[t.i0] += share;
        masses[t.i1] += share;
        masses[t.i2] += share;
        masses[t.i3] += share;

        const std::array<std::uint32_t, 4> vs{t.i0, t.i1, t.i2, t.i3};
        for (int u = 0; u < 4; ++u) {
            for (int v = u + 1; v < 4; ++v) {
                const std::pair<std::uint32_t, std::uint32_t> key{std::min(vs[u], vs[v]), std::max(vs[u], vs[v])};
                if (existing_edges.insert(key).second) {
                    const double l0 = vec_len(state.rest_positions[key.first] - state.rest_positions[key.second]);
                    if (l0 > 1e-12) {
                        state.distance_constraints.push_back({key.first, key.second, l0, params.stretch_compliance, false});
                    }
                }
            }
        }
    }

    for (std::size_t i = 0; i < np; ++i) {
        state.inv_masses[i] = 1.0 / std::max(masses[i], 1e-9);
    }
    const double surf_vol = compute_mesh_signed_volume(
        state.rest_positions, state.surface_to_particle, state.surface_indices);
    if (surf_vol > 1e-12) {
        state.has_closed_surface_volume = true;
        state.rest_surface_volume_m3 = surf_vol;
    }
    state.validate();
    return state;
}

ClothDiagnostics compute_diagnostics(const ClothState& state, const CollisionWorld& world) {
    state.validate();
    world.validate();

    ClothDiagnostics diag{};
    diag.particle_count = state.positions.size();
    diag.triangle_count = state.surface_indices.size() / 3;

    double ke = 0.0;
    for (std::size_t i = 0; i < state.positions.size(); ++i) {
        if (state.pinned[i] || state.inv_masses[i] == 0.0) {
            ++diag.pinned_count;
        } else {
            const double m = 1.0 / state.inv_masses[i];
            ke += 0.5 * m * vec_len_sq(state.velocities[i]);
        }
    }
    diag.kinetic_energy_j = ke;

    // Stretch diagnostics across structural stretch edges
    double max_stretch = 0.0;
    double min_ratio = std::numeric_limits<double>::infinity();
    bool has_edges = false;
    for (const auto& dc : state.distance_constraints) {
        if (dc.is_shear || dc.rest_length <= 1e-12) continue;
        const double l = vec_len(state.positions[dc.i] - state.positions[dc.j]);
        const double r = l / dc.rest_length;
        max_stretch = std::max(max_stretch, r);
        min_ratio = std::min(min_ratio, r);
        has_edges = true;
    }
    diag.max_edge_stretch = has_edges ? max_stretch : 1.0;
    diag.min_edge_ratio = has_edges ? min_ratio : 1.0;

    // Volume diagnostics
    if (state.has_closed_surface_volume && state.rest_surface_volume_m3 > 1e-12) {
        diag.rest_volume_m3 = state.rest_surface_volume_m3;
        diag.current_volume_m3 = compute_mesh_signed_volume(
            state.positions, state.surface_to_particle, state.surface_indices);
        diag.volume_ratio = diag.current_volume_m3 / diag.rest_volume_m3;
    } else if (!state.tetrahedra.empty() && state.rest_total_tet_volume_m3 > 1e-12) {
        double vol = 0.0;
        for (const auto& t : state.tetrahedra) {
            vol += tet_signed_volume(
                state.positions[t.i0], state.positions[t.i1],
                state.positions[t.i2], state.positions[t.i3]);
        }
        diag.rest_volume_m3 = state.rest_total_tet_volume_m3;
        diag.current_volume_m3 = vol;
        diag.volume_ratio = vol / diag.rest_volume_m3;
    } else {
        diag.volume_ratio = 1.0;
    }

    // Clearance & penetration diagnostics against all colliders
    const bool has_colliders = !world.planes.empty() || !world.spheres.empty() ||
                               !world.capsules.empty() || !world.boxes.empty() ||
                               !world.meshes.empty();
    if (!has_colliders) {
        diag.min_clearance_m = 0.0;
        diag.max_penetration_m = 0.0;
        return diag;
    }

    double min_clear = std::numeric_limits<double>::infinity();
    const double contact_tol = state.params.thickness_m + std::max(2e-4, 0.05 * state.params.thickness_m);

    for (std::size_t i = 0; i < state.positions.size(); ++i) {
        const Vec3 p = state.positions[i];
        double v_min = std::numeric_limits<double>::infinity();

        for (const auto& pl : world.planes) {
            const Vec3 nrm = vec_unit(pl.normal, {0.0, 1.0, 0.0});
            v_min = std::min(v_min, dot(p - pl.point, nrm));
        }
        for (const auto& sp : world.spheres) {
            v_min = std::min(v_min, vec_len(p - sp.center) - sp.radius);
        }
        for (const auto& cap : world.capsules) {
            const Vec3 ab = cap.b - cap.a;
            const double ab_sq = vec_len_sq(ab);
            const double t = ab_sq > 1e-18 ? std::clamp(dot(p - cap.a, ab) / ab_sq, 0.0, 1.0) : 0.0;
            v_min = std::min(v_min, vec_len(p - (cap.a + ab * t)) - cap.radius);
        }
        for (const auto& box : world.boxes) {
            v_min = std::min(v_min, box_sdf(p, box).signed_dist);
        }
        for (const auto& mc : world.meshes) {
            const ClosestTriHit hit = bvh_nearest_triangle(mc, p);
            if (!hit.found) continue;
            const auto& tri = mc.triangles[hit.tri_idx];
            const Vec3 n_p = triangle_feature_normal(tri, hit.feature);
            const double d = std::sqrt(hit.dist_sq);
            const double side = dot(p - hit.closest_point, n_p);
            const double sd = (mc.component_closed[tri.component] && side < 0.0) ? -d : d;
            v_min = std::min(v_min, sd);
        }
        if (v_min <= contact_tol) ++diag.active_contacts;
        min_clear = std::min(min_clear, v_min);
    }

    if (state.params.enable_edge_collision && !state.surface_indices.empty()) {
        const auto edges = extract_unique_surface_edges(state);
        const double search_pad = std::max(state.params.thickness_m + 0.02, 0.03);
        for (const auto& [u, v] : edges) {
            const Vec3 pu = state.positions[u];
            const Vec3 pv = state.positions[v];
            double e_min = std::numeric_limits<double>::infinity();

            for (const auto& sp : world.spheres) {
                const Vec3 d = pv - pu;
                const double len2 = vec_len_sq(d);
                const double s = len2 > 1e-18 ? std::clamp(dot(sp.center - pu, d) / len2, 0.0, 1.0) : 0.5;
                e_min = std::min(e_min, vec_len((pu + d * s) - sp.center) - sp.radius);
            }
            for (const auto& cap : world.capsules) {
                double s = 0.0, t = 0.0;
                Vec3 c1{}, c2{};
                closest_points_segments(pu, pv, cap.a, cap.b, s, t, c1, c2);
                e_min = std::min(e_min, vec_len(c1 - c2) - cap.radius);
            }
            for (const auto& box : world.boxes) {
                const Vec4 q = quat_unit_checked(box.rotation, "box rotation");
                const Vec4 qc = quat_conj(q);
                const Vec3 au = quat_rotate_vec(qc, pu - box.center);
                const Vec3 av = quat_rotate_vec(qc, pv - box.center);
                double t_mid = 0.0;
                if (segment_intersects_aabb(au, av, box.half_extents, t_mid)) {
                    const Vec3 c_world = pu + (pv - pu) * t_mid;
                    e_min = std::min(e_min, box_sdf(c_world, box).signed_dist);
                } else {
                    const Vec3 h = box.half_extents;
                    const std::array<Vec3, 8> corners = {
                        Vec3{-h.x,-h.y,-h.z}, Vec3{h.x,-h.y,-h.z}, Vec3{h.x,h.y,-h.z}, Vec3{-h.x,h.y,-h.z},
                        Vec3{-h.x,-h.y, h.z}, Vec3{h.x,-h.y, h.z}, Vec3{h.x,h.y, h.z}, Vec3{-h.x,h.y, h.z}
                    };
                    constexpr std::array<std::pair<int, int>, 12> be = {{
                        {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
                    }};
                    for (const auto& [bi, bj] : be) {
                        double s = 0.0, t = 0.0;
                        Vec3 c1{}, c2{};
                        closest_points_segments(au, av, corners[bi], corners[bj], s, t, c1, c2);
                        e_min = std::min(e_min, vec_len(c1 - c2));
                    }
                }
            }
            for (const auto& mc : world.meshes) {
                if (mc.bvh_nodes.empty()) continue;
                Bounds eb = empty_bounds();
                expand_bounds(eb, pu);
                expand_bounds(eb, pv);
                eb = pad_bounds(eb, search_pad);
                if (!bounds_overlap(eb, mc.bvh_nodes[0].bounds)) continue;

                struct DiagComp {
                    std::uint32_t component{0};
                    bool intersected{false};
                    double dist_sq{std::numeric_limits<double>::infinity()};
                    Vec3 c1{}, c2{}, n_p{};
                };
                std::vector<DiagComp> comp_hits;
                bvh_query_aabb(mc, eb, [&](std::uint32_t ti) {
                    const auto& tri = mc.triangles[ti];
                    const Vec3 va = mc.vertices[tri.a];
                    const Vec3 vb = mc.vertices[tri.b];
                    const Vec3 vc = mc.vertices[tri.c];

                    auto it = std::find_if(comp_hits.begin(), comp_hits.end(),
                                           [&](const DiagComp& d) { return d.component == tri.component; });
                    if (it == comp_hits.end()) {
                        comp_hits.push_back(DiagComp{tri.component});
                        it = std::prev(comp_hits.end());
                    }
                    double t_hit = 0.0;
                    Vec3 hit{};
                    if (segment_intersects_triangle(pu, pv, va, vb, vc, t_hit, hit)) {
                        it->intersected = true;
                    }
                    for (int ep = 0; ep < 2; ++ep) {
                        const Vec3 p_ep = ep == 0 ? pu : pv;
                        TriFeature feat = TriFeature::Face;
                        const Vec3 q = closest_point_triangle(p_ep, va, vb, vc, feat);
                        const double d2 = vec_len_sq(p_ep - q);
                        if (d2 < it->dist_sq) {
                            it->dist_sq = d2;
                            it->c1 = p_ep;
                            it->c2 = q;
                            it->n_p = triangle_feature_normal(tri, feat);
                        }
                    }
                    const std::array<std::tuple<Vec3, Vec3, Vec3, Vec3, Vec3>, 3> tri_edges = {
                        std::tuple{va, vb, tri.edge_normal_ab, tri.pseudo_a, tri.pseudo_b},
                        std::tuple{vb, vc, tri.edge_normal_bc, tri.pseudo_b, tri.pseudo_c},
                        std::tuple{vc, va, tri.edge_normal_ca, tri.pseudo_c, tri.pseudo_a}
                    };
                    for (const auto& [ea, eb_p, e_nrm, pa_n, pb_n] : tri_edges) {
                        double s = 0.0, t = 0.0;
                        Vec3 c1{}, c2{};
                        closest_points_segments(pu, pv, ea, eb_p, s, t, c1, c2);
                        const double d2 = vec_len_sq(c1 - c2);
                        if (d2 < it->dist_sq) {
                            it->dist_sq = d2;
                            it->c1 = c1;
                            it->c2 = c2;
                            Vec3 n_p = e_nrm;
                            if (t <= 1e-4) n_p = pa_n;
                            else if (t >= 1.0 - 1e-4) n_p = pb_n;
                            it->n_p = n_p;
                        }
                    }
                });
                for (const auto& dc : comp_hits) {
                    if (dc.intersected) {
                        e_min = std::min(e_min, -1e-6);
                    }
                    if (std::isfinite(dc.dist_sq)) {
                        const double d = std::sqrt(dc.dist_sq);
                        const double side = dot(dc.c1 - dc.c2, dc.n_p);
                        const double sd = (mc.component_closed[dc.component] && side < 0.0) ? -d : d;
                        e_min = std::min(e_min, sd);
                    }
                }
            }
            if (e_min <= contact_tol) ++diag.edge_contacts;
            min_clear = std::min(min_clear, e_min);
        }
    }

    diag.min_clearance_m = std::isfinite(min_clear) ? min_clear : 0.0;
    diag.max_penetration_m = std::max(0.0, -diag.min_clearance_m);
    return diag;
}

ClothDiagnostics step(ClothState& state, const CollisionWorld& world, const SolverConfig& config) {
    state.validate();
    world.validate();
    validate_config(config);

    const std::size_t np = state.positions.size();
    const double dt_sub = config.dt / static_cast<double>(config.substeps);
    const double inv_dt2 = 1.0 / (dt_sub * dt_sub);

    const auto surface_edges =
        (state.params.enable_edge_collision && !state.surface_indices.empty())
            ? extract_unique_surface_edges(state)
            : std::vector<std::pair<std::uint32_t, std::uint32_t>>{};

    std::vector<Vec3> aero_forces(np, Vec3{});
    std::vector<Vec3> friction_accum(np, Vec3{});
    std::vector<double> lambda_dist(state.distance_constraints.size(), 0.0);
    std::vector<double> lambda_bend(state.bending_constraints.size(), 0.0);
    std::vector<double> lambda_tet(state.tetrahedra.size(), 0.0);
    std::vector<Vec3> vol_grads;
    if (state.has_closed_surface_volume && state.tetrahedra.empty()) {
        vol_grads.resize(np);
    }

    const bool use_aero = state.params.air_drag > 0.0 &&
                          state.params.air_density_kg_m3 > 0.0 &&
                          !state.surface_indices.empty();

    for (unsigned sub = 0; sub < config.substeps; ++sub) {
        // 1. Aerodynamic drag & wind per surface triangle
        if (use_aero) {
            std::fill(aero_forces.begin(), aero_forces.end(), Vec3{});
            const double k_n = 0.5 * state.params.air_density_kg_m3 * state.params.air_drag;
            const double k_t = 0.25 * k_n;
            for (std::size_t k = 0; k < state.surface_indices.size(); k += 3) {
                const std::uint32_t i0 = state.surface_to_particle[state.surface_indices[k]];
                const std::uint32_t i1 = state.surface_to_particle[state.surface_indices[k + 1]];
                const std::uint32_t i2 = state.surface_to_particle[state.surface_indices[k + 2]];
                const Vec3 v_tri = (state.velocities[i0] + state.velocities[i1] + state.velocities[i2]) * (1.0 / 3.0);
                const Vec3 v_rel = v_tri - config.wind;
                const double speed = vec_len(v_rel);
                if (speed <= 1e-12) continue;

                const Vec3 n_raw = cross(
                    state.positions[i1] - state.positions[i0],
                    state.positions[i2] - state.positions[i0]);
                const double two_area = vec_len(n_raw);
                if (two_area <= 1e-12) continue;
                const double area = 0.5 * two_area;
                const Vec3 n = n_raw * (1.0 / two_area);
                const double vn = dot(v_rel, n);
                const Vec3 vt = v_rel - n * vn;
                const Vec3 f_total = (n * (-k_n * area * vn * speed) - vt * (k_t * area * speed)) * (1.0 / 3.0);
                aero_forces[i0] = aero_forces[i0] + f_total;
                aero_forces[i1] = aero_forces[i1] + f_total;
                aero_forces[i2] = aero_forces[i2] + f_total;
            }
        }

        // 2. Symplectic prediction
        const double damp_factor = std::max(0.0, 1.0 - state.params.damping * dt_sub);
        for (std::size_t i = 0; i < np; ++i) {
            state.prev_positions[i] = state.positions[i];
            if (state.pinned[i] || state.inv_masses[i] == 0.0) {
                state.velocities[i] = {};
                continue;
            }
            const Vec3 accel = config.gravity + (use_aero ? aero_forces[i] * state.inv_masses[i] : Vec3{});
            state.velocities[i] = (state.velocities[i] + accel * dt_sub) * damp_factor;
            state.positions[i] = state.positions[i] + state.velocities[i] * dt_sub;
        }

        // 3. Reset XPBD Lagrange multipliers & substep contact friction impulse
        std::fill(lambda_dist.begin(), lambda_dist.end(), 0.0);
        std::fill(lambda_bend.begin(), lambda_bend.end(), 0.0);
        std::fill(lambda_tet.begin(), lambda_tet.end(), 0.0);
        std::fill(friction_accum.begin(), friction_accum.end(), Vec3{});
        double lambda_global_vol = 0.0;

        // 4. XPBD constraint solver iterations
        for (unsigned iter = 0; iter < config.constraint_iterations; ++iter) {
            const bool reverse = (iter % 2) == 1;

            // 4a. Distance constraints (stretch & shear)
            const std::size_t nd = state.distance_constraints.size();
            for (std::size_t idx = 0; idx < nd; ++idx) {
                const std::size_t k = reverse ? (nd - 1 - idx) : idx;
                const auto& dc = state.distance_constraints[k];
                const double wi = state.pinned[dc.i] ? 0.0 : state.inv_masses[dc.i];
                const double wj = state.pinned[dc.j] ? 0.0 : state.inv_masses[dc.j];
                const double w_sum = wi + wj;
                if (w_sum <= 0.0) continue;

                const Vec3 diff = state.positions[dc.i] - state.positions[dc.j];
                const double len = vec_len(diff);
                if (len <= 1e-12) continue;

                const double C = len - dc.rest_length;
                const double alpha_tilde = dc.compliance * inv_dt2;
                const double denom = w_sum + alpha_tilde;
                if (denom <= 1e-18) continue;

                const double dl = (-C - alpha_tilde * lambda_dist[k]) / denom;
                lambda_dist[k] += dl;
                const Vec3 n = diff * (1.0 / len);
                state.positions[dc.i] = state.positions[dc.i] + n * (dl * wi);
                state.positions[dc.j] = state.positions[dc.j] - n * (dl * wj);
            }

            // 4b. Dihedral bending constraints (exact analytical Jacobian)
            const std::size_t nb = state.bending_constraints.size();
            for (std::size_t idx = 0; idx < nb; ++idx) {
                const std::size_t k = reverse ? (nb - 1 - idx) : idx;
                const auto& bc = state.bending_constraints[k];
                const double wa = state.pinned[bc.a] ? 0.0 : state.inv_masses[bc.a];
                const double wb = state.pinned[bc.b] ? 0.0 : state.inv_masses[bc.b];
                const double wc = state.pinned[bc.c] ? 0.0 : state.inv_masses[bc.c];
                const double wd = state.pinned[bc.d] ? 0.0 : state.inv_masses[bc.d];
                if (wa + wb + wc + wd <= 0.0) continue;

                const Vec3 pa = state.positions[bc.a];
                const Vec3 pb = state.positions[bc.b];
                const Vec3 pc = state.positions[bc.c];
                const Vec3 pd = state.positions[bc.d];

                const Vec3 e = pb - pa;
                const double e_len = vec_len(e);
                if (e_len <= 1e-12) continue;
                const Vec3 e_hat = e * (1.0 / e_len);
                const Vec3 n1_raw = cross(e, pc - pa);
                const Vec3 n2_raw = cross(pd - pa, e);
                const double n1_len = vec_len(n1_raw);
                const double n2_len = vec_len(n2_raw);
                if (n1_len <= 1e-12 || n2_len <= 1e-12) continue;

                const Vec3 n1 = n1_raw * (1.0 / n1_len);
                const Vec3 n2 = n2_raw * (1.0 / n2_len);
                const double phi = std::atan2(dot(cross(n2, n1), e_hat), std::clamp(dot(n1, n2), -1.0, 1.0));
                const double C = wrap_angle(phi - bc.rest_angle);
                if (std::abs(C) <= 1e-15) continue;

                const double h1 = n1_len / e_len;
                const double h2 = n2_len / e_len;
                const double u1 = dot(pc - pa, e) / (e_len * e_len);
                const double u2 = dot(pd - pa, e) / (e_len * e_len);

                const Vec3 gc = n1 * (1.0 / h1);
                const Vec3 gd = n2 * (1.0 / h2);
                const Vec3 gb = n1 * (-u1 / h1) + n2 * (-u2 / h2);
                const Vec3 ga = n1 * ((u1 - 1.0) / h1) + n2 * ((u2 - 1.0) / h2);

                const double alpha_tilde =
                    bc.compliance * (bc.rest_area_sum / std::max(1e-12, bc.rest_edge_len_sq)) * inv_dt2;
                const double denom =
                    wa * vec_len_sq(ga) + wb * vec_len_sq(gb) +
                    wc * vec_len_sq(gc) + wd * vec_len_sq(gd) + alpha_tilde;
                if (denom <= 1e-18) continue;

                const double dl = (-C - alpha_tilde * lambda_bend[k]) / denom;
                lambda_bend[k] += dl;
                state.positions[bc.a] = state.positions[bc.a] + ga * (dl * wa);
                state.positions[bc.b] = state.positions[bc.b] + gb * (dl * wb);
                state.positions[bc.c] = state.positions[bc.c] + gc * (dl * wc);
                state.positions[bc.d] = state.positions[bc.d] + gd * (dl * wd);
            }

            // 4c. Tetrahedral volume constraints (soft-body mode)
            const std::size_t nt = state.tetrahedra.size();
            for (std::size_t idx = 0; idx < nt; ++idx) {
                const std::size_t k = reverse ? (nt - 1 - idx) : idx;
                const auto& tet = state.tetrahedra[k];
                const double w0 = state.pinned[tet.i0] ? 0.0 : state.inv_masses[tet.i0];
                const double w1 = state.pinned[tet.i1] ? 0.0 : state.inv_masses[tet.i1];
                const double w2 = state.pinned[tet.i2] ? 0.0 : state.inv_masses[tet.i2];
                const double w3 = state.pinned[tet.i3] ? 0.0 : state.inv_masses[tet.i3];
                if (w0 + w1 + w2 + w3 <= 0.0) continue;

                const Vec3 p0 = state.positions[tet.i0];
                const Vec3 p1 = state.positions[tet.i1];
                const Vec3 p2 = state.positions[tet.i2];
                const Vec3 p3 = state.positions[tet.i3];

                const Vec3 g3 = cross(p1 - p0, p2 - p0) * (1.0 / 6.0);
                const Vec3 g2 = cross(p3 - p0, p1 - p0) * (1.0 / 6.0);
                const Vec3 g1 = cross(p2 - p0, p3 - p0) * (1.0 / 6.0);
                const Vec3 g0 = (g1 + g2 + g3) * -1.0;

                const double V = dot(g3, p3 - p0);
                const double C = V - tet.rest_volume;
                const double alpha_tilde = (tet.compliance * tet.rest_volume) * inv_dt2;
                const double denom =
                    w0 * vec_len_sq(g0) + w1 * vec_len_sq(g1) +
                    w2 * vec_len_sq(g2) + w3 * vec_len_sq(g3) + alpha_tilde;
                if (denom <= 1e-24) continue;

                const double dl = (-C - alpha_tilde * lambda_tet[k]) / denom;
                lambda_tet[k] += dl;
                state.positions[tet.i0] = state.positions[tet.i0] + g0 * (dl * w0);
                state.positions[tet.i1] = state.positions[tet.i1] + g1 * (dl * w1);
                state.positions[tet.i2] = state.positions[tet.i2] + g2 * (dl * w2);
                state.positions[tet.i3] = state.positions[tet.i3] + g3 * (dl * w3);
            }

            // 4d. Closed-surface global volume constraint (when soft body has no tets)
            if (state.has_closed_surface_volume && state.tetrahedra.empty() && state.rest_surface_volume_m3 > 1e-12) {
                std::fill(vol_grads.begin(), vol_grads.end(), Vec3{});
                const Vec3 origin = state.positions[state.surface_to_particle[state.surface_indices[0]]];
                long double vol6 = 0.0L;
                for (std::size_t k = 0; k < state.surface_indices.size(); k += 3) {
                    const std::uint32_t ia = state.surface_to_particle[state.surface_indices[k]];
                    const std::uint32_t ib = state.surface_to_particle[state.surface_indices[k + 1]];
                    const std::uint32_t ic = state.surface_to_particle[state.surface_indices[k + 2]];
                    const Vec3 a = state.positions[ia] - origin;
                    const Vec3 b = state.positions[ib] - origin;
                    const Vec3 c = state.positions[ic] - origin;
                    vol6 += static_cast<long double>(dot(a, cross(b, c)));
                    vol_grads[ia] = vol_grads[ia] + cross(b, c) * (1.0 / 6.0);
                    vol_grads[ib] = vol_grads[ib] + cross(c, a) * (1.0 / 6.0);
                    vol_grads[ic] = vol_grads[ic] + cross(a, b) * (1.0 / 6.0);
                }
                const double V = static_cast<double>(vol6 / 6.0L);
                const double C = V - state.rest_surface_volume_m3;
                const double alpha_tilde = (state.params.volume_compliance * state.rest_surface_volume_m3) * inv_dt2;
                double denom = alpha_tilde;
                for (std::size_t i = 0; i < np; ++i) {
                    if (!state.pinned[i] && state.inv_masses[i] > 0.0) {
                        denom += state.inv_masses[i] * vec_len_sq(vol_grads[i]);
                    }
                }
                if (denom > 1e-24) {
                    const double dl = (-C - alpha_tilde * lambda_global_vol) / denom;
                    lambda_global_vol += dl;
                    for (std::size_t i = 0; i < np; ++i) {
                        if (!state.pinned[i] && state.inv_masses[i] > 0.0) {
                            state.positions[i] = state.positions[i] + vol_grads[i] * (dl * state.inv_masses[i]);
                        }
                    }
                }
            }

            // 4e. Normal collision resolution inside constraint iterations (accumulates friction impulse)
            resolve_vertex_collisions(state, world, state.params.thickness_m, &friction_accum);
            if (state.params.enable_edge_collision && !surface_edges.empty()) {
                resolve_edge_collisions(state, world, surface_edges, state.params.thickness_m, &friction_accum);
            }
        }

        // 5. Strain limiting pass
        if (state.params.enable_strain_limiting) {
            const std::size_t nd = state.distance_constraints.size();
            for (unsigned pass = 0; pass < state.params.strain_iterations; ++pass) {
                const bool reverse = (pass % 2) == 1;
                for (std::size_t idx = 0; idx < nd; ++idx) {
                    const std::size_t k = reverse ? (nd - 1 - idx) : idx;
                    const auto& dc = state.distance_constraints[k];
                    if (dc.is_shear || dc.rest_length <= 1e-12) continue;
                    const double wi = state.pinned[dc.i] ? 0.0 : state.inv_masses[dc.i];
                    const double wj = state.pinned[dc.j] ? 0.0 : state.inv_masses[dc.j];
                    const double w_sum = wi + wj;
                    if (w_sum <= 0.0) continue;

                    const Vec3 diff = state.positions[dc.i] - state.positions[dc.j];
                    const double len = vec_len(diff);
                    if (len <= 1e-12) continue;

                    const double max_len = state.params.max_edge_stretch * dc.rest_length;
                    const double min_len = state.params.min_edge_compress * dc.rest_length;
                    const double target = std::clamp(len, min_len, max_len);
                    if (target != len) {
                        const Vec3 corr = diff * ((target - len) / len);
                        state.positions[dc.i] = state.positions[dc.i] + corr * (wi / w_sum);
                        state.positions[dc.j] = state.positions[dc.j] - corr * (wj / w_sum);
                    }
                }
            }
        }

        // 6. Optional self-collision
        if (state.params.enable_self_collision) {
            resolve_self_collisions(state, state.params.thickness_m);
        }

        // 7. Final collision projection + accumulated Coulomb friction pass
        resolve_vertex_collisions(state, world, state.params.thickness_m, &friction_accum);
        if (state.params.enable_edge_collision && !surface_edges.empty()) {
            resolve_edge_collisions(state, world, surface_edges, state.params.thickness_m, &friction_accum);
        }
        for (std::size_t i = 0; i < np; ++i) {
            if (!state.pinned[i] && state.inv_masses[i] > 0.0) {
                apply_accumulated_friction(state.positions[i], state.prev_positions[i], friction_accum[i]);
            }
        }
        resolve_vertex_collisions(state, world, state.params.thickness_m, nullptr);
        if (state.params.enable_edge_collision && !surface_edges.empty()) {
            resolve_edge_collisions(state, world, surface_edges, state.params.thickness_m, nullptr);
            resolve_vertex_collisions(state, world, state.params.thickness_m, nullptr);
        }

        // 8. XPBD velocity derivation
        const double inv_dt_sub = 1.0 / dt_sub;
        for (std::size_t i = 0; i < np; ++i) {
            if (state.pinned[i] || state.inv_masses[i] == 0.0) {
                state.velocities[i] = {};
            } else {
                state.velocities[i] = (state.positions[i] - state.prev_positions[i]) * inv_dt_sub;
                require(finite_vec3(state.velocities[i]), "simulation velocity overflow");
            }
        }
    }

    return compute_diagnostics(state, world);
}

ClothDiagnostics simulate(
    ClothState& state, const CollisionWorld& world, const SolverConfig& config, std::size_t steps) {
    require(steps > 0 && steps <= 100'000, "simulate step count must be in [1, 100000]");
    ClothDiagnostics diag{};
    for (std::size_t s = 0; s < steps; ++s) {
        diag = step(state, world, config);
    }
    return diag;
}

Mesh export_mesh(const ClothState& state) {
    state.validate();
    Mesh out;
    out.name = state.name;
    out.material = state.material;

    if (state.surface_indices.empty()) {
        out.vertices.reserve(state.positions.size());
        for (const Vec3& p : state.positions) {
            out.vertices.push_back({p, {0.0, 1.0, 0.0}, {0.0, 0.0}, std::nullopt});
        }
        return out;
    }

    const std::size_t sv = state.surface_to_particle.size();
    out.vertices.reserve(sv);
    for (std::size_t i = 0; i < sv; ++i) {
        Vertex v;
        v.position = state.positions[state.surface_to_particle[i]];
        v.uv = state.uvs.empty() ? Vec2{0.0, 0.0} : state.uvs[i];
        if (!state.has_tangent.empty() && state.has_tangent[i]) {
            v.tangent = state.tangents[i];
        }
        out.vertices.push_back(v);
    }
    out.indices = state.surface_indices;

    // Accumulate smooth normals at particle level so welded seams share seamless shading.
    std::vector<Vec3> particle_normals(state.positions.size(), Vec3{});
    for (std::size_t k = 0; k < out.indices.size(); k += 3) {
        const std::uint32_t pi0 = state.surface_to_particle[out.indices[k]];
        const std::uint32_t pi1 = state.surface_to_particle[out.indices[k + 1]];
        const std::uint32_t pi2 = state.surface_to_particle[out.indices[k + 2]];
        const Vec3 n = cross(
            state.positions[pi1] - state.positions[pi0],
            state.positions[pi2] - state.positions[pi0]);
        particle_normals[pi0] = particle_normals[pi0] + n;
        particle_normals[pi1] = particle_normals[pi1] + n;
        particle_normals[pi2] = particle_normals[pi2] + n;
    }
    for (std::size_t i = 0; i < sv; ++i) {
        auto& v = out.vertices[i];
        v.normal = vec_unit(particle_normals[state.surface_to_particle[i]], {0.0, 1.0, 0.0});
        if (v.tangent) {
            auto& t = *v.tangent;
            Vec3 dir = vec_unit({t.x, t.y, t.z});
            dir = dir - v.normal * dot(v.normal, dir);
            if (vec_len(dir) < 1e-10) {
                const Vec3 ax = std::abs(v.normal.x) < 0.8 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
                dir = cross(ax, v.normal);
            }
            dir = vec_unit(dir, {1.0, 0.0, 0.0});
            t.x = dir.x;
            t.y = dir.y;
            t.z = dir.z;
        }
    }
    return out;
}

Scene export_scene(
    const ClothState& state,
    const Material& cloth_material,
    const Camera* camera,
    const Light* light) {
    state.validate();
    require(!state.surface_indices.empty(), "export_scene requires surface triangles");

    Scene s;
    s.materials.push_back(cloth_material);
    Mesh m = export_mesh(state);
    m.material = 0;
    s.meshes.push_back(std::move(m));
    s.nodes.push_back({state.name, -1, Mat4{}, {0}});
    if (light) s.light = *light;
    if (camera) s.camera = *camera;
    else auto_fit_camera(s);

    try {
        validate_scene(s);
    } catch (const std::exception& e) {
        fail(std::string("export_scene produced invalid scene: ") + e.what());
    }
    return s;
}

Scene export_scene_with_colliders(
    const ClothState& state,
    const CollisionWorld& world,
    const Material& cloth_material,
    const Material& collider_material,
    const Camera* camera,
    const Light* light) {
    state.validate();
    world.validate();
    require(!state.surface_indices.empty(), "export_scene_with_colliders requires surface triangles");

    Scene s;
    s.materials.push_back(cloth_material);
    s.materials.push_back(collider_material);

    Mesh cloth_mesh = export_mesh(state);
    cloth_mesh.material = 0;
    s.meshes.push_back(std::move(cloth_mesh));
    s.nodes.push_back({state.name, -1, Mat4{}, {0}});

    Bounds cloth_b = empty_bounds();
    for (const Vec3& p : state.positions) expand_bounds(cloth_b, p);
    const double extent = std::max(2.0, vec_len(cloth_b.max - cloth_b.min) * 1.5);

    auto add_collider_mesh = [&](Mesh m, const std::string& node_name) {
        m.material = 1;
        const std::size_t idx = s.meshes.size();
        s.meshes.push_back(std::move(m));
        s.nodes.push_back({node_name, -1, Mat4{}, {idx}});
    };

    for (std::size_t i = 0; i < world.planes.size(); ++i) {
        const auto& pl = world.planes[i];
        const Vec3 n = vec_unit(pl.normal, {0.0, 1.0, 0.0});
        const Vec3 ref = std::abs(n.x) < 0.8 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 0.0, 1.0};
        const Vec3 u = vec_unit(cross(n, ref)) * extent;
        const Vec3 v = cross(n, u);
        const Vec3 c = pl.point + u * 0.0; // centered on plane point
        Mesh pm;
        pm.name = "collider_plane_" + std::to_string(i);
        pm.vertices = {
            {c - u - v, n, {0, 0}, std::nullopt},
            {c + u - v, n, {1, 0}, std::nullopt},
            {c + u + v, n, {1, 1}, std::nullopt},
            {c - u + v, n, {0, 1}, std::nullopt}
        };
        pm.indices = {0, 1, 2, 0, 2, 3};
        add_collider_mesh(std::move(pm), pm.name);
    }

    for (std::size_t i = 0; i < world.spheres.size(); ++i) {
        const auto& sp = world.spheres[i];
        Mesh sm = make_unit_icosphere(2);
        sm.name = "collider_sphere_" + std::to_string(i);
        for (auto& vert : sm.vertices) {
            vert.position = sp.center + vert.position * sp.radius;
        }
        add_collider_mesh(std::move(sm), sm.name);
    }

    for (std::size_t i = 0; i < world.capsules.size(); ++i) {
        add_collider_mesh(make_collider_mesh_capsule(world.capsules[i], 1),
                          "collider_capsule_" + std::to_string(i));
    }

    for (std::size_t i = 0; i < world.boxes.size(); ++i) {
        const auto& bx = world.boxes[i];
        add_collider_mesh(make_collider_mesh_box(bx.center, bx.half_extents, bx.rotation, 1),
                          "collider_box_" + std::to_string(i));
    }

    for (std::size_t i = 0; i < world.meshes.size(); ++i) {
        const auto& mc = world.meshes[i];
        if (mc.has_source_scene) {
            const std::size_t mat_offset = s.materials.size();
            const std::size_t mesh_offset = s.meshes.size();
            const std::size_t node_offset = s.nodes.size();
            for (const auto& mat : mc.source_scene.materials) {
                s.materials.push_back(mat);
            }
            for (Mesh mm : mc.source_scene.meshes) {
                mm.material += mat_offset;
                s.meshes.push_back(std::move(mm));
            }
            for (Node nn : mc.source_scene.nodes) {
                if (nn.parent >= 0) nn.parent += static_cast<int>(node_offset);
                for (std::size_t& mid : nn.meshes) mid += mesh_offset;
                s.nodes.push_back(std::move(nn));
            }
        } else {
            Mesh mm;
            mm.name = "collider_mesh_" + std::to_string(i);
            mm.vertices.reserve(mc.vertices.size());
            for (const Vec3& p : mc.vertices) {
                mm.vertices.push_back({p, {0.0, 1.0, 0.0}, {0.0, 0.0}, std::nullopt});
            }
            mm.indices.reserve(mc.triangles.size() * 3);
            for (const auto& t : mc.triangles) {
                mm.indices.insert(mm.indices.end(), {t.a, t.b, t.c});
            }
            compute_smooth_normals(mm);
            add_collider_mesh(std::move(mm), mm.name);
        }
    }

    if (light) s.light = *light;
    if (camera) s.camera = *camera;
    else auto_fit_camera(s);

    try {
        validate_scene(s);
    } catch (const std::exception& e) {
        fail(std::string("export_scene_with_colliders produced invalid scene: ") + e.what());
    }
    return s;
}

} // namespace meshyni::physics::cloth
