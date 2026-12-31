#include "meshyni/physics_rigid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace meshyni::physics::rigid {

namespace {

[[noreturn]] void bad_arg(const std::string& msg) {
    throw std::invalid_argument("physics::rigid: " + msg);
}

void require(bool ok, const char* msg) {
    if (!ok) bad_arg(msg);
}

bool is_finite(double v) noexcept { return std::isfinite(v); }
bool is_finite(Vec3 v) noexcept { return is_finite(v.x) && is_finite(v.y) && is_finite(v.z); }
bool is_finite(Vec4 v) noexcept {
    return is_finite(v.x) && is_finite(v.y) && is_finite(v.z) && is_finite(v.w);
}

double dot4(Vec4 a, Vec4 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

double norm_sq(Vec3 v) noexcept { return dot(v, v); }
double norm(Vec3 v) noexcept { return std::hypot(v.x, v.y, v.z); }

Vec3 safe_normalize(Vec3 v, const char* err_msg) {
    require(is_finite(v), err_msg);
    const double s = std::max({std::abs(v.x), std::abs(v.y), std::abs(v.z)});
    require(s > 0.0, err_msg);
    const Vec3 scaled{v.x / s, v.y / s, v.z / s};
    const double len = std::sqrt(norm_sq(scaled));
    require(len > 0.0 && is_finite(len), err_msg);
    return scaled * (1.0 / len);
}

Vec4 normalize_quat_arg(Vec4 q, const char* err_msg) {
    require(is_finite(q), err_msg);
    const double n2 = dot4(q, q);
    require(n2 > 0.0 && is_finite(n2), err_msg);
    const double n = std::sqrt(n2);
    require(std::abs(n - 1.0) <= 1e-2, err_msg);
    return {q.x / n, q.y / n, q.z / n, q.w / n};
}

Vec4 quat_mul_fast(Vec4 a, Vec4 b) noexcept {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
        a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    };
}

Vec4 integrate_quat(Vec4 q, Vec3 w, double dt) noexcept {
    const double w_len = norm(w);
    const double theta = w_len * dt;
    Vec4 dq;
    if (theta > 1e-8) {
        const double half = 0.5 * theta;
        const double s = std::sin(half) / w_len;
        dq = {w.x * s, w.y * s, w.z * s, std::cos(half)};
    } else {
        const double half_dt = 0.5 * dt * (1.0 - theta * theta / 24.0);
        dq = {w.x * half_dt, w.y * half_dt, w.z * half_dt, 1.0 - theta * theta / 8.0};
    }
    Vec4 out = quat_mul_fast(dq, q);
    const double n = std::sqrt(dot4(out, out));
    if (n > 0.0 && is_finite(n)) {
        out = {out.x / n, out.y / n, out.z / n, out.w / n};
    } else {
        out = {0.0, 0.0, 0.0, 1.0};
    }
    return out;
}

void orthonormal_basis(Vec3 n, Vec3& t1, Vec3& t2) noexcept {
    const Vec3 ref = (std::abs(n.x) < 0.57) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    const Vec3 c = cross(n, ref);
    const double clen = norm(c);
    t1 = (clen > 1e-12) ? c * (1.0 / clen) : Vec3{0.0, 1.0, 0.0};
    t2 = cross(n, t1);
    const double t2len = norm(t2);
    if (t2len > 1e-12) t2 = t2 * (1.0 / t2len);
}

Vec3 orthogonal_unit(Vec3 axis) noexcept {
    Vec3 t1, t2;
    orthonormal_basis(axis, t1, t2);
    return t1;
}

Vec4 shortest_arc_quat(Vec3 from_u, Vec3 to_u) noexcept {
    const double d = std::clamp(dot(from_u, to_u), -1.0, 1.0);
    if (d > 1.0 - 1e-12) return {0.0, 0.0, 0.0, 1.0};
    if (d < -1.0 + 1e-12) {
        const Vec3 ortho = orthogonal_unit(from_u);
        return {ortho.x, ortho.y, ortho.z, 0.0};
    }
    const Vec3 c = cross(from_u, to_u);
    const double s = std::sqrt((1.0 + d) * 2.0);
    const double inv_s = 1.0 / s;
    Vec4 q{c.x * inv_s, c.y * inv_s, c.z * inv_s, 0.5 * s};
    const double n = std::sqrt(dot4(q, q));
    return {q.x / n, q.y / n, q.z / n, q.w / n};
}

Vec3 rotate_vec(const Mat3& r, Vec3 v) noexcept { return mul(r, v); }
Vec3 inv_rotate_vec(const Mat3& r, Vec3 v) noexcept {
    return {
        r.m[0] * v.x + r.m[1] * v.y + r.m[2] * v.z,
        r.m[3] * v.x + r.m[4] * v.y + r.m[5] * v.z,
        r.m[6] * v.x + r.m[7] * v.y + r.m[8] * v.z
    };
}

Mat3 skew(Vec3 v) noexcept {
    return {{
        0.0,  v.z, -v.y,
       -v.z,  0.0,  v.x,
        v.y, -v.x,  0.0
    }};
}

Mat3 add_mat3(const Mat3& a, const Mat3& b) noexcept {
    Mat3 out;
    for (std::size_t i = 0; i < 9; ++i) out.m[i] = a.m[i] + b.m[i];
    return out;
}

bool invert_mat3(const Mat3& a, Mat3& out) noexcept {
    const double a00 = a.m[0], a10 = a.m[1], a20 = a.m[2];
    const double a01 = a.m[3], a11 = a.m[4], a21 = a.m[5];
    const double a02 = a.m[6], a12 = a.m[7], a22 = a.m[8];

    const double c00 = a11 * a22 - a12 * a21;
    const double c01 = a12 * a20 - a10 * a22;
    const double c02 = a10 * a21 - a11 * a20;
    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!is_finite(det) || std::abs(det) <= 1e-18) return false;
    const double inv_det = 1.0 / det;

    out.m[0] = c00 * inv_det;
    out.m[1] = (a21 * a02 - a22 * a01) * inv_det;
    out.m[2] = (a01 * a12 - a02 * a11) * inv_det;
    out.m[3] = c01 * inv_det;
    out.m[4] = (a00 * a22 - a02 * a20) * inv_det;
    out.m[5] = (a02 * a10 - a00 * a12) * inv_det;
    out.m[6] = c02 * inv_det;
    out.m[7] = (a01 * a20 - a00 * a21) * inv_det;
    out.m[8] = (a00 * a11 - a01 * a10) * inv_det;
    return true;
}

double vec3_comp(Vec3 v, int i) noexcept {
    return (i == 0) ? v.x : (i == 1 ? v.y : v.z);
}

void set_vec3_comp(Vec3& v, int i, double val) noexcept {
    if (i == 0) v.x = val;
    else if (i == 1) v.y = val;
    else v.z = val;
}

Bounds empty_bounds() noexcept {
    const double inf = std::numeric_limits<double>::infinity();
    return {{inf, inf, inf}, {-inf, -inf, -inf}};
}

Bounds expand_bounds(Bounds b, Vec3 p) noexcept {
    b.min.x = std::min(b.min.x, p.x);
    b.min.y = std::min(b.min.y, p.y);
    b.min.z = std::min(b.min.z, p.z);
    b.max.x = std::max(b.max.x, p.x);
    b.max.y = std::max(b.max.y, p.y);
    b.max.z = std::max(b.max.z, p.z);
    return b;
}

Bounds merge_bounds(Bounds a, Bounds b) noexcept {
    return {
        {std::min(a.min.x, b.min.x), std::min(a.min.y, b.min.y), std::min(a.min.z, b.min.z)},
        {std::max(a.max.x, b.max.x), std::max(a.max.y, b.max.y), std::max(a.max.z, b.max.z)}
    };
}

bool bounds_overlap(const Bounds& a, const Bounds& b) noexcept {
    return a.min.x <= b.max.x && a.max.x >= b.min.x
        && a.min.y <= b.max.y && a.max.y >= b.min.y
        && a.min.z <= b.max.z && a.max.z >= b.min.z;
}

void validate_collider(const Collider& c, MotionType motion) {
    switch (c.type) {
    case ShapeType::Box:
        require(is_finite(c.half_extents), "non-finite box half_extents");
        require(c.half_extents.x >= kMinExtentM && c.half_extents.x <= kMaxExtentM
             && c.half_extents.y >= kMinExtentM && c.half_extents.y <= kMaxExtentM
             && c.half_extents.z >= kMinExtentM && c.half_extents.z <= kMaxExtentM,
             "box half_extents out of valid range");
        break;
    case ShapeType::Sphere:
        require(is_finite(c.radius) && c.radius >= kMinExtentM && c.radius <= kMaxExtentM,
                "sphere radius out of valid range");
        break;
    case ShapeType::Capsule:
        require(is_finite(c.radius) && c.radius >= kMinExtentM && c.radius <= kMaxExtentM,
                "capsule radius out of valid range");
        require(is_finite(c.half_height) && c.half_height >= 0.0 && c.half_height <= kMaxExtentM,
                "capsule half_height out of valid range");
        break;
    case ShapeType::StaticPlane:
        require(motion == MotionType::Static, "StaticPlane collider must use MotionType::Static");
        (void)safe_normalize(c.plane_normal, "invalid StaticPlane normal");
        require(is_finite(c.plane_offset), "non-finite StaticPlane offset");
        break;
    case ShapeType::StaticTriangleMesh: {
        require(motion == MotionType::Static, "StaticTriangleMesh collider must use MotionType::Static");
        const auto& m = c.triangle_mesh;
        require(!m.vertices.empty() && !m.indices.empty() && m.indices.size() % 3 == 0,
                "StaticTriangleMesh requires non-empty vertices and triangle indices");
        const std::size_t tri_count = m.indices.size() / 3;
        require(tri_count <= kMaxStaticTriangles, "StaticTriangleMesh exceeds triangle budget");
        for (const Vec3& v : m.vertices) {
            require(is_finite(v), "non-finite StaticTriangleMesh vertex");
            require(std::abs(v.x) <= kMaxExtentM && std::abs(v.y) <= kMaxExtentM
                 && std::abs(v.z) <= kMaxExtentM, "StaticTriangleMesh vertex exceeds extent limit");
        }
        for (std::uint32_t idx : m.indices) {
            require(idx < m.vertices.size(), "StaticTriangleMesh index out of range");
        }
        break;
    }
    default:
        bad_arg("unknown Collider ShapeType");
    }
}

void compute_mass_properties_checked(RigidBody& b) {
    validate_collider(b.collider, b.motion);
    require(is_finite(b.mass), "non-finite mass");
    if (b.motion == MotionType::Dynamic) {
        require(b.mass >= kMinDynamicMassKg && b.mass <= kMaxDynamicMassKg,
                "dynamic mass must be finite and strictly positive within [1e-6, 1e9] kg");
        b.inv_mass = 1.0 / b.mass;
        switch (b.collider.type) {
        case ShapeType::Box:
            b.inertia_body = compute_box_inertia(b.mass, b.collider.half_extents);
            break;
        case ShapeType::Sphere:
            b.inertia_body = compute_sphere_inertia(b.mass, b.collider.radius);
            break;
        case ShapeType::Capsule:
            b.inertia_body = compute_capsule_inertia(b.mass, b.collider.radius, b.collider.half_height);
            break;
        default:
            bad_arg("static shape cannot be Dynamic");
        }
        require(is_finite(b.inertia_body)
             && b.inertia_body.x > 1e-18 && b.inertia_body.y > 1e-18 && b.inertia_body.z > 1e-18,
             "ill-conditioned inertia tensor");
        b.inv_inertia_body = {
            1.0 / b.inertia_body.x,
            1.0 / b.inertia_body.y,
            1.0 / b.inertia_body.z
        };
        require(is_finite(b.inv_inertia_body), "inverse inertia overflow");
    } else {
        require(b.mass >= 0.0 && b.mass <= kMaxDynamicMassKg, "non-dynamic mass invalid");
        b.inv_mass = 0.0;
        b.inertia_body = {0.0, 0.0, 0.0};
        b.inv_inertia_body = {0.0, 0.0, 0.0};
    }
}

void validate_body_state(const RigidBody& b) {
    require(b.motion == MotionType::Dynamic || b.motion == MotionType::Static
         || b.motion == MotionType::Kinematic, "unknown MotionType");
    validate_collider(b.collider, b.motion);
    require(is_finite(b.position) && is_finite(b.linear_velocity) && is_finite(b.angular_velocity)
         && is_finite(b.force) && is_finite(b.torque), "non-finite body kinematics/forces");
    (void)normalize_quat_arg(b.orientation, "invalid body orientation quaternion");
    require(is_finite(b.restitution) && b.restitution >= 0.0 && b.restitution <= 1.0,
            "restitution must be in [0, 1]");
    require(is_finite(b.friction) && b.friction >= 0.0 && b.friction <= 10.0,
            "friction must be in [0, 10]");
    require(is_finite(b.linear_damping) && b.linear_damping >= 0.0 && b.linear_damping <= 100.0,
            "linear_damping must be in [0, 100]");
    require(is_finite(b.angular_damping) && b.angular_damping >= 0.0 && b.angular_damping <= 100.0,
            "angular_damping must be in [0, 100]");
    require(is_finite(b.color) && b.color.x >= 0.0 && b.color.x <= 1.0
         && b.color.y >= 0.0 && b.color.y <= 1.0
         && b.color.z >= 0.0 && b.color.z <= 1.0, "body display color must be in [0, 1]");
    if (b.motion == MotionType::Dynamic) {
        require(is_finite(b.mass) && b.mass >= kMinDynamicMassKg && b.mass <= kMaxDynamicMassKg,
                "invalid dynamic body mass");
    } else {
        require(is_finite(b.mass) && b.mass >= 0.0 && b.mass <= kMaxDynamicMassKg,
                "invalid non-dynamic body mass");
    }
}

} // namespace

// ============================================================================
// Public math & inertia helpers
// ============================================================================

Mat3 quat_to_mat3(Vec4 q) {
    q = normalize_quat_arg(q, "invalid quaternion in quat_to_mat3");
    const double x = q.x, y = q.y, z = q.z, w = q.w;
    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, xz = x * z, yz = y * z;
    const double xw = x * w, yw = y * w, zw = z * w;
    return {{
        1.0 - 2.0 * (yy + zz), 2.0 * (xy + zw),       2.0 * (xz - yw),
        2.0 * (xy - zw),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + xw),
        2.0 * (xz + yw),       2.0 * (yz - xw),       1.0 - 2.0 * (xx + yy)
    }};
}

Vec3 mul(const Mat3& a, Vec3 v) {
    return {
        a.m[0] * v.x + a.m[3] * v.y + a.m[6] * v.z,
        a.m[1] * v.x + a.m[4] * v.y + a.m[7] * v.z,
        a.m[2] * v.x + a.m[5] * v.y + a.m[8] * v.z
    };
}

Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 out{};
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            out.m[3 * col + row] = a.m[0 + row] * b.m[3 * col + 0]
                                 + a.m[3 + row] * b.m[3 * col + 1]
                                 + a.m[6 + row] * b.m[3 * col + 2];
        }
    }
    return out;
}

Mat3 transpose(const Mat3& a) {
    return {{
        a.m[0], a.m[3], a.m[6],
        a.m[1], a.m[4], a.m[7],
        a.m[2], a.m[5], a.m[8]
    }};
}

Vec3 compute_box_inertia(double mass, Vec3 h) {
    require(is_finite(mass) && mass > 0.0, "compute_box_inertia requires positive finite mass");
    require(is_finite(h) && h.x > 0.0 && h.y > 0.0 && h.z > 0.0,
            "compute_box_inertia requires positive finite half_extents");
    const double c = mass / 3.0;
    return {
        c * (h.y * h.y + h.z * h.z),
        c * (h.x * h.x + h.z * h.z),
        c * (h.x * h.x + h.y * h.y)
    };
}

Vec3 compute_sphere_inertia(double mass, double radius) {
    require(is_finite(mass) && mass > 0.0, "compute_sphere_inertia requires positive finite mass");
    require(is_finite(radius) && radius > 0.0, "compute_sphere_inertia requires positive finite radius");
    const double i = 0.4 * mass * radius * radius;
    return {i, i, i};
}

Vec3 compute_capsule_inertia(double mass, double radius, double half_height) {
    require(is_finite(mass) && mass > 0.0, "compute_capsule_inertia requires positive finite mass");
    require(is_finite(radius) && radius > 0.0, "compute_capsule_inertia requires positive finite radius");
    require(is_finite(half_height) && half_height >= 0.0,
            "compute_capsule_inertia requires non-negative finite half_height");
    const double pi = std::numbers::pi;
    const double r2 = radius * radius;
    const double L = 2.0 * half_height;
    const double vc = pi * r2 * L;
    const double vs = (4.0 / 3.0) * pi * r2 * radius;
    const double vtot = vc + vs;
    const double mc = mass * (vc / vtot);
    const double ms = mass * (vs / vtot);

    const double iyy = 0.5 * mc * r2 + 0.4 * ms * r2;
    const double ixx_c = mc * (0.25 * r2 + (1.0 / 3.0) * half_height * half_height);
    const double ixx_s = ms * (0.4 * r2 + half_height * half_height + 0.75 * half_height * radius);
    const double ixx = ixx_c + ixx_s;
    return {ixx, iyy, ixx};
}

// ============================================================================
// Collider & RigidBody builders
// ============================================================================

Collider Collider::box(Vec3 half_extents) {
    Collider c;
    c.type = ShapeType::Box;
    c.half_extents = half_extents;
    validate_collider(c, MotionType::Dynamic);
    return c;
}

Collider Collider::sphere(double radius) {
    Collider c;
    c.type = ShapeType::Sphere;
    c.radius = radius;
    validate_collider(c, MotionType::Dynamic);
    return c;
}

Collider Collider::capsule(double radius, double half_height) {
    Collider c;
    c.type = ShapeType::Capsule;
    c.radius = radius;
    c.half_height = half_height;
    validate_collider(c, MotionType::Dynamic);
    return c;
}

Collider Collider::static_plane(Vec3 normal, double offset) {
    Collider c;
    c.type = ShapeType::StaticPlane;
    c.plane_normal = safe_normalize(normal, "invalid StaticPlane normal");
    c.plane_offset = offset;
    validate_collider(c, MotionType::Static);
    return c;
}

Collider Collider::static_triangle_mesh(std::vector<Vec3> vertices,
                                      std::vector<std::uint32_t> indices,
                                      bool double_sided) {
    Collider c;
    c.type = ShapeType::StaticTriangleMesh;
    c.triangle_mesh.vertices = std::move(vertices);
    c.triangle_mesh.indices = std::move(indices);
    c.triangle_mesh.double_sided = double_sided;
    validate_collider(c, MotionType::Static);
    return c;
}

Collider Collider::static_triangle_mesh(const Mesh& mesh, bool double_sided) {
    std::vector<Vec3> verts;
    verts.reserve(mesh.vertices.size());
    for (const auto& v : mesh.vertices) verts.push_back(v.position);
    return static_triangle_mesh(std::move(verts), mesh.indices, double_sided);
}

void RigidBody::recompute_mass_properties() {
    orientation = normalize_quat_arg(orientation, "invalid body orientation quaternion");
    if (collider.type == ShapeType::StaticPlane) {
        collider.plane_normal = safe_normalize(collider.plane_normal, "invalid StaticPlane normal");
    }
    compute_mass_properties_checked(*this);
    validate_body_state(*this);
}

Mat3 RigidBody::world_inverse_inertia() const {
    if (motion != MotionType::Dynamic) return Mat3{{0, 0, 0, 0, 0, 0, 0, 0, 0}};
    const Mat3 r = quat_to_mat3(orientation);
    // R * diag(inv_inertia_body) * R^T
    Mat3 scaled_r;
    scaled_r.m[0] = r.m[0] * inv_inertia_body.x;
    scaled_r.m[1] = r.m[1] * inv_inertia_body.x;
    scaled_r.m[2] = r.m[2] * inv_inertia_body.x;
    scaled_r.m[3] = r.m[3] * inv_inertia_body.y;
    scaled_r.m[4] = r.m[4] * inv_inertia_body.y;
    scaled_r.m[5] = r.m[5] * inv_inertia_body.y;
    scaled_r.m[6] = r.m[6] * inv_inertia_body.z;
    scaled_r.m[7] = r.m[7] * inv_inertia_body.z;
    scaled_r.m[8] = r.m[8] * inv_inertia_body.z;
    return mul(scaled_r, transpose(r));
}

RigidBody RigidBody::make_box(Vec3 half_extents, double mass, Vec3 pos, MotionType motion) {
    RigidBody b;
    b.collider = Collider::box(half_extents);
    b.motion = motion;
    b.mass = mass;
    b.position = pos;
    b.recompute_mass_properties();
    return b;
}

RigidBody RigidBody::make_sphere(double radius, double mass, Vec3 pos, MotionType motion) {
    RigidBody b;
    b.collider = Collider::sphere(radius);
    b.motion = motion;
    b.mass = mass;
    b.position = pos;
    b.recompute_mass_properties();
    return b;
}

RigidBody RigidBody::make_capsule(double radius, double half_height, double mass, Vec3 pos,
                                  MotionType motion) {
    RigidBody b;
    b.collider = Collider::capsule(radius, half_height);
    b.motion = motion;
    b.mass = mass;
    b.position = pos;
    b.recompute_mass_properties();
    return b;
}

RigidBody RigidBody::make_static_plane(Vec3 normal, double offset, Vec3 pos) {
    RigidBody b;
    b.collider = Collider::static_plane(normal, offset);
    b.motion = MotionType::Static;
    b.mass = 0.0;
    b.position = pos;
    b.recompute_mass_properties();
    return b;
}

RigidBody RigidBody::make_static_mesh(TriangleMeshData mesh, Vec3 pos, Vec4 orientation) {
    RigidBody b;
    b.collider.type = ShapeType::StaticTriangleMesh;
    b.collider.triangle_mesh = std::move(mesh);
    b.motion = MotionType::Static;
    b.mass = 0.0;
    b.position = pos;
    b.orientation = orientation;
    b.recompute_mass_properties();
    return b;
}

void validate_config(const WorldConfig& config) {
    require(is_finite(config.gravity), "non-finite gravity");
    require(config.substeps >= 1 && config.substeps <= kMaxSubsteps,
            "substeps must be in [1, kMaxSubsteps]");
    require(config.velocity_iterations >= 1 && config.velocity_iterations <= kMaxVelocityIterations,
            "velocity_iterations must be in [1, kMaxVelocityIterations]");
    require(config.position_iterations <= kMaxPositionIterations,
            "position_iterations exceeds kMaxPositionIterations");
    require(is_finite(config.baumgarte_factor) && config.baumgarte_factor >= 0.0
         && config.baumgarte_factor <= 1.0, "baumgarte_factor must be in [0, 1]");
    require(is_finite(config.joint_stabilization_factor)
         && config.joint_stabilization_factor >= 0.0 && config.joint_stabilization_factor <= 1.0,
         "joint_stabilization_factor must be in [0, 1]");
    require(is_finite(config.penetration_slop_m) && config.penetration_slop_m >= 0.0
         && config.penetration_slop_m <= 0.1, "penetration_slop_m must be in [0, 0.1]");
    require(is_finite(config.restitution_velocity_threshold)
         && config.restitution_velocity_threshold >= 0.0,
         "restitution_velocity_threshold must be non-negative and finite");
    require(is_finite(config.warm_start_factor) && config.warm_start_factor >= 0.0
         && config.warm_start_factor <= 1.0, "warm_start_factor must be in [0, 1]");
}

void validate_body(const RigidBody& body) {
    validate_body_state(body);
}

Bounds compute_body_aabb(const RigidBody& body) {
    validate_body_state(body);
    const Mat3 r = quat_to_mat3(body.orientation);
    switch (body.collider.type) {
    case ShapeType::Sphere: {
        const double rad = body.collider.radius;
        return {body.position - Vec3{rad, rad, rad}, body.position + Vec3{rad, rad, rad}};
    }
    case ShapeType::Box: {
        const Vec3 h = body.collider.half_extents;
        const Vec3 ext{
            std::abs(r.m[0]) * h.x + std::abs(r.m[3]) * h.y + std::abs(r.m[6]) * h.z,
            std::abs(r.m[1]) * h.x + std::abs(r.m[4]) * h.y + std::abs(r.m[7]) * h.z,
            std::abs(r.m[2]) * h.x + std::abs(r.m[5]) * h.y + std::abs(r.m[8]) * h.z
        };
        return {body.position - ext, body.position + ext};
    }
    case ShapeType::Capsule: {
        const Vec3 axis_y{r.m[3], r.m[4], r.m[5]};
        const Vec3 p0 = body.position - axis_y * body.collider.half_height;
        const Vec3 p1 = body.position + axis_y * body.collider.half_height;
        const double rad = body.collider.radius;
        return {
            {std::min(p0.x, p1.x) - rad, std::min(p0.y, p1.y) - rad, std::min(p0.z, p1.z) - rad},
            {std::max(p0.x, p1.x) + rad, std::max(p0.y, p1.y) + rad, std::max(p0.z, p1.z) + rad}
        };
    }
    case ShapeType::StaticTriangleMesh: {
        Bounds b = empty_bounds();
        for (const Vec3& lv : body.collider.triangle_mesh.vertices) {
            b = expand_bounds(b, body.position + rotate_vec(r, lv));
        }
        return b;
    }
    case ShapeType::StaticPlane:
        bad_arg("StaticPlane has unbounded AABB");
    }
    bad_arg("unknown ShapeType");
}

// ============================================================================
// StaticTriangleMesh BVH & Edge Adjacency Cache
// ============================================================================

struct MeshTri {
    Vec3 v0, v1, v2;
    Vec3 normal;
    Bounds bounds;
    std::array<bool, 3> has_adj{false, false, false};
    std::array<bool, 3> flat_edge{false, false, false};
    std::array<bool, 3> flat_vertex{false, false, false};
    std::array<Vec3, 3> adj_normal{};
};

struct BVHNode {
    Bounds bounds{};
    std::uint32_t left{0};
    std::uint32_t right{0};
    std::uint32_t first{0};
    std::uint32_t count{0};
};

struct detail::MeshCache {
    std::size_t vertex_count{0};
    std::size_t index_count{0};
    bool double_sided{false};
    Bounds local_bounds{};
    std::vector<MeshTri> tris;
    std::vector<std::uint32_t> tri_order;
    std::vector<BVHNode> nodes;
};

namespace {

std::shared_ptr<const detail::MeshCache> build_mesh_cache(const TriangleMeshData& mesh) {
    auto cache = std::make_shared<detail::MeshCache>();
    cache->vertex_count = mesh.vertices.size();
    cache->index_count = mesh.indices.size();
    cache->double_sided = mesh.double_sided;

    const std::size_t n_tris = mesh.indices.size() / 3;
    cache->tris.resize(n_tris);
    cache->tri_order.resize(n_tris);
    cache->local_bounds = empty_bounds();

    struct EdgeEntry {
        std::uint32_t v_lo, v_hi;
        std::uint32_t tri_idx;
        std::uint8_t edge_idx;
    };
    std::vector<EdgeEntry> edges;
    edges.reserve(n_tris * 3);

    for (std::size_t t = 0; t < n_tris; ++t) {
        const std::uint32_t i0 = mesh.indices[3 * t + 0];
        const std::uint32_t i1 = mesh.indices[3 * t + 1];
        const std::uint32_t i2 = mesh.indices[3 * t + 2];
        const Vec3 v0 = mesh.vertices[i0];
        const Vec3 v1 = mesh.vertices[i1];
        const Vec3 v2 = mesh.vertices[i2];
        const Vec3 cr = cross(v1 - v0, v2 - v0);
        const double area_sq = norm_sq(cr);
        MeshTri& mt = cache->tris[t];
        mt.v0 = v0;
        mt.v1 = v1;
        mt.v2 = v2;
        mt.normal = (area_sq > 1e-24) ? cr * (1.0 / std::sqrt(area_sq)) : Vec3{0.0, 0.0, 0.0};
        mt.bounds = expand_bounds(expand_bounds(expand_bounds(empty_bounds(), v0), v1), v2);
        cache->local_bounds = merge_bounds(cache->local_bounds, mt.bounds);
        cache->tri_order[t] = static_cast<std::uint32_t>(t);

        const std::uint32_t vs[3] = {i0, i1, i2};
        for (int e = 0; e < 3; ++e) {
            const std::uint32_t a = vs[e];
            const std::uint32_t b = vs[(e + 1) % 3];
            if (a != b) {
                edges.push_back({std::min(a, b), std::max(a, b), static_cast<std::uint32_t>(t),
                                 static_cast<std::uint8_t>(e)});
            }
        }
    }

    // Build edge adjacency for flat-seam snag removal.
    std::sort(edges.begin(), edges.end(), [](const EdgeEntry& x, const EdgeEntry& y) {
        if (x.v_lo != y.v_lo) return x.v_lo < y.v_lo;
        if (x.v_hi != y.v_hi) return x.v_hi < y.v_hi;
        return x.tri_idx < y.tri_idx;
    });
    for (std::size_t i = 0; i < edges.size();) {
        std::size_t j = i + 1;
        while (j < edges.size() && edges[j].v_lo == edges[i].v_lo && edges[j].v_hi == edges[i].v_hi) {
            ++j;
        }
        if (j - i == 2) {
            const auto& e0 = edges[i];
            const auto& e1 = edges[i + 1];
            const Vec3 n0 = cache->tris[e0.tri_idx].normal;
            const Vec3 n1 = cache->tris[e1.tri_idx].normal;
            if (norm_sq(n0) > 0.5 && norm_sq(n1) > 0.5) {
                const double d = dot(n0, n1);
                cache->tris[e0.tri_idx].has_adj[e0.edge_idx] = true;
                cache->tris[e0.tri_idx].adj_normal[e0.edge_idx] = n1;
                cache->tris[e1.tri_idx].has_adj[e1.edge_idx] = true;
                cache->tris[e1.tri_idx].adj_normal[e1.edge_idx] = n0;
                if (d > 0.999) {
                    cache->tris[e0.tri_idx].flat_edge[e0.edge_idx] = true;
                    cache->tris[e1.tri_idx].flat_edge[e1.edge_idx] = true;
                }
            }
        }
        i = j;
    }

    // Detect interior flat vertices where all incident triangles are coplanar and closed.
    std::vector<Vec3> vert_ref_normal(mesh.vertices.size(), Vec3{0, 0, 0});
    std::vector<bool> vert_coplanar(mesh.vertices.size(), true);
    std::vector<std::uint32_t> vert_tri_count(mesh.vertices.size(), 0);
    std::vector<std::uint32_t> vert_flat_edges(mesh.vertices.size(), 0);
    for (std::size_t t = 0; t < n_tris; ++t) {
        const Vec3 n = cache->tris[t].normal;
        if (norm_sq(n) < 0.5) continue;
        for (int c = 0; c < 3; ++c) {
            const std::uint32_t v = mesh.indices[3 * t + c];
            if (vert_tri_count[v] == 0) {
                vert_ref_normal[v] = n;
            } else if (dot(vert_ref_normal[v], n) <= 0.999) {
                vert_coplanar[v] = false;
            }
            vert_tri_count[v]++;
            if (cache->tris[t].flat_edge[c]) vert_flat_edges[v]++;
            if (cache->tris[t].flat_edge[(c + 2) % 3]) vert_flat_edges[v]++;
        }
    }
    for (std::size_t t = 0; t < n_tris; ++t) {
        for (int c = 0; c < 3; ++c) {
            const std::uint32_t v = mesh.indices[3 * t + c];
            if (vert_coplanar[v] && vert_tri_count[v] >= 2
                && vert_flat_edges[v] == 2 * vert_tri_count[v]) {
                cache->tris[t].flat_vertex[c] = true;
            }
        }
    }

    // Build deterministic median-split BVH iteratively.
    if (n_tris == 0) return cache;
    cache->nodes.reserve(n_tris * 2);
    struct BuildTask {
        std::uint32_t node_idx;
        std::uint32_t first;
        std::uint32_t count;
    };
    cache->nodes.push_back(BVHNode{});
    std::vector<BuildTask> stack{{0, 0, static_cast<std::uint32_t>(n_tris)}};
    while (!stack.empty()) {
        const BuildTask task = stack.back();
        stack.pop_back();

        Bounds b = empty_bounds();
        Bounds cb = empty_bounds();
        for (std::uint32_t k = 0; k < task.count; ++k) {
            const auto& tri = cache->tris[cache->tri_order[task.first + k]];
            b = merge_bounds(b, tri.bounds);
            const Vec3 centroid = (tri.v0 + tri.v1 + tri.v2) * (1.0 / 3.0);
            cb = expand_bounds(cb, centroid);
        }
        cache->nodes[task.node_idx].bounds = b;
        if (task.count <= 4) {
            cache->nodes[task.node_idx].first = task.first;
            cache->nodes[task.node_idx].count = task.count;
            continue;
        }
        const Vec3 ext = cb.max - cb.min;
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

        if (vec3_comp(ext, axis) <= 1e-12) {
            cache->nodes[task.node_idx].first = task.first;
            cache->nodes[task.node_idx].count = task.count;
            continue;
        }
        const std::uint32_t mid = task.first + task.count / 2;
        std::nth_element(
            cache->tri_order.begin() + task.first,
            cache->tri_order.begin() + mid,
            cache->tri_order.begin() + task.first + task.count,
            [&](std::uint32_t ia, std::uint32_t ib) {
                const auto& ta = cache->tris[ia];
                const auto& tb = cache->tris[ib];
                const double ca = vec3_comp(ta.v0 + ta.v1 + ta.v2, axis);
                const double cb_v = vec3_comp(tb.v0 + tb.v1 + tb.v2, axis);
                if (ca != cb_v) return ca < cb_v;
                return ia < ib;
            });

        const std::uint32_t left_idx = static_cast<std::uint32_t>(cache->nodes.size());
        cache->nodes.push_back(BVHNode{});
        const std::uint32_t right_idx = static_cast<std::uint32_t>(cache->nodes.size());
        cache->nodes.push_back(BVHNode{});

        cache->nodes[task.node_idx].left = left_idx;
        cache->nodes[task.node_idx].right = right_idx;
        cache->nodes[task.node_idx].count = 0;
        stack.push_back({right_idx, mid, task.first + task.count - mid});
        stack.push_back({left_idx, task.first, mid - task.first});
    }
    return cache;
}

void query_bvh(const detail::MeshCache& cache, const Bounds& local_query,
               std::vector<std::uint32_t>& out_tris) {
    out_tris.clear();
    if (cache.nodes.empty()) return;
    std::array<std::uint32_t, 128> stack{};
    std::size_t sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const BVHNode& node = cache.nodes[stack[--sp]];
        if (!bounds_overlap(node.bounds, local_query)) continue;
        if (node.count > 0) {
            for (std::uint32_t k = 0; k < node.count; ++k) {
                out_tris.push_back(cache.tri_order[node.first + k]);
            }
        } else {
            if (sp + 2 <= stack.size()) {
                stack[sp++] = node.right;
                stack[sp++] = node.left;
            }
        }
    }
    std::sort(out_tris.begin(), out_tris.end());
}

// ============================================================================
// Geometry primitives & narrowphase helpers
// ============================================================================

// Voronoi regions: 0 = face, 1..3 = edge (0..2), 4..6 = vertex (0..2).
Vec3 closest_point_on_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c, int& region) noexcept {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const double d1 = dot(ab, ap);
    const double d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { region = 4; return a; }

    const Vec3 bp = p - b;
    const double d3 = dot(ab, bp);
    const double d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { region = 5; return b; }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double v = d1 / (d1 - d3);
        region = 1;
        return a + ab * v;
    }

    const Vec3 cp = p - c;
    const double d5 = dot(ab, cp);
    const double d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { region = 6; return c; }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double w = d2 / (d2 - d6);
        region = 3;
        return a + ac * w;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        region = 2;
        return b + (c - b) * w;
    }

    const double denom = 1.0 / (va + vb + vc);
    const double v = vb * denom;
    const double w = vc * denom;
    region = 0;
    return a + ab * v + ac * w;
}

double closest_points_segments(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2,
                               double& s, double& t, Vec3& c1, Vec3& c2) noexcept {
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const double a = dot(d1, d1);
    const double e = dot(d2, d2);
    const double f = dot(d2, r);

    if (a <= 1e-18 && e <= 1e-18) {
        s = t = 0.0;
        c1 = p1;
        c2 = p2;
        return norm_sq(c1 - c2);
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
    return norm_sq(c1 - c2);
}

bool point_in_triangle_prism(Vec3 p, Vec3 a, Vec3 b, Vec3 c, Vec3 n) noexcept {
    if (dot(cross(b - a, p - a), n) < -1e-9) return false;
    if (dot(cross(c - b, p - b), n) < -1e-9) return false;
    if (dot(cross(a - c, p - c), n) < -1e-9) return false;
    return true;
}

double closest_points_segment_triangle(Vec3 p0, Vec3 p1, Vec3 a, Vec3 b, Vec3 c, Vec3 n_tri,
                                       Vec3& out_seg, Vec3& out_tri, int& out_region) noexcept {
    int reg0 = 0, reg1 = 0;
    const Vec3 q0 = closest_point_on_triangle(p0, a, b, c, reg0);
    double best_sq = norm_sq(p0 - q0);
    out_seg = p0;
    out_tri = q0;
    out_region = reg0;

    const Vec3 q1 = closest_point_on_triangle(p1, a, b, c, reg1);
    const double sq1 = norm_sq(p1 - q1);
    if (sq1 < best_sq) {
        best_sq = sq1;
        out_seg = p1;
        out_tri = q1;
        out_region = reg1;
    }

    // Check segment-plane intersection inside triangle interior.
    const Vec3 d = p1 - p0;
    const double denom = dot(n_tri, d);
    if (std::abs(denom) > 1e-12) {
        const double s = dot(n_tri, a - p0) / denom;
        if (s >= 0.0 && s <= 1.0) {
            const Vec3 hit = p0 + d * s;
            if (point_in_triangle_prism(hit, a, b, c, n_tri)) {
                out_seg = hit;
                out_tri = hit;
                out_region = 0;
                return 0.0;
            }
        }
    }

    // Check segment against the 3 triangle edges.
    const Vec3 verts[3] = {a, b, c};
    for (int e = 0; e < 3; ++e) {
        const Vec3 ea = verts[e];
        const Vec3 eb = verts[(e + 1) % 3];
        double s = 0.0, t = 0.0;
        Vec3 cs, ct;
        const double sq = closest_points_segments(p0, p1, ea, eb, s, t, cs, ct);
        if (sq < best_sq) {
            best_sq = sq;
            out_seg = cs;
            out_tri = ct;
            out_region = e + 1;
        }
    }
    return best_sq;
}

void swap_contacts(std::vector<ContactPoint>& pts, std::size_t start_idx) noexcept {
    for (std::size_t i = start_idx; i < pts.size(); ++i) {
        pts[i].normal = pts[i].normal * (-1.0);
    }
}

void deduplicate_and_reduce_contacts(std::vector<ContactPoint>& pts, std::size_t start_idx) {
    if (pts.size() <= start_idx + 1) return;
    // Remove spatial duplicates within 1e-4 m (preserving deepest penetration).
    std::vector<ContactPoint> unique;
    unique.reserve(pts.size() - start_idx);
    for (std::size_t i = start_idx; i < pts.size(); ++i) {
        bool merged = false;
        for (auto& u : unique) {
            if (norm_sq(u.point - pts[i].point) < 1e-8) {
                if (pts[i].penetration > u.penetration) u = pts[i];
                merged = true;
                break;
            }
        }
        if (!merged) unique.push_back(pts[i]);
    }
    if (unique.size() > 4) {
        // Reduce to 4 well-spread points while keeping the deepest point.
        std::array<std::size_t, 4> chosen{};
        std::size_t i0 = 0;
        for (std::size_t i = 1; i < unique.size(); ++i) {
            if (unique[i].penetration > unique[i0].penetration) i0 = i;
        }
        chosen[0] = i0;

        std::size_t i1 = i0;
        double max_d2 = -1.0;
        for (std::size_t i = 0; i < unique.size(); ++i) {
            if (i == i0) continue;
            const double d2 = norm_sq(unique[i].point - unique[i0].point);
            if (d2 > max_d2) { max_d2 = d2; i1 = i; }
        }
        chosen[1] = i1;

        // Orient (p0, p1, p2) CCW around n0 so exterior edges have negative signed area.
        const Vec3 n0 = unique[i0].normal;
        std::size_t i2 = i1;
        double best_signed = 0.0;
        for (std::size_t i = 0; i < unique.size(); ++i) {
            if (i == i0 || i == i1) continue;
            const double sa = dot(n0, cross(unique[i1].point - unique[i0].point,
                                            unique[i].point - unique[i0].point));
            if (std::abs(sa) > std::abs(best_signed)) {
                best_signed = sa;
                i2 = i;
            }
        }
        chosen[2] = i2;

        std::size_t tri_a = i0, tri_b = i1, tri_c = i2;
        if (best_signed < 0.0) std::swap(tri_b, tri_c);

        std::size_t i3 = i2;
        double best_ext_area = -1.0;
        for (std::size_t i = 0; i < unique.size(); ++i) {
            if (i == i0 || i == i1 || i == i2) continue;
            const Vec3& q = unique[i].point;
            const double s01 = -dot(n0, cross(unique[tri_b].point - unique[tri_a].point,
                                              q - unique[tri_a].point));
            const double s12 = -dot(n0, cross(unique[tri_c].point - unique[tri_b].point,
                                              q - unique[tri_b].point));
            const double s20 = -dot(n0, cross(unique[tri_a].point - unique[tri_c].point,
                                              q - unique[tri_c].point));
            const double ext = std::max({s01, s12, s20});
            if (ext > best_ext_area) {
                best_ext_area = ext;
                i3 = i;
            }
        }
        chosen[3] = i3;

        std::vector<ContactPoint> reduced;
        reduced.reserve(4);
        for (int k = 0; k < 4; ++k) {
            bool dup = false;
            for (int m = 0; m < k; ++m) {
                if (chosen[m] == chosen[k]) { dup = true; break; }
            }
            if (!dup) reduced.push_back(unique[chosen[k]]);
        }
        unique = std::move(reduced);
    }
    pts.resize(start_idx);
    pts.insert(pts.end(), unique.begin(), unique.end());
}

// ============================================================================
// Pairwise Narrowphase Implementations (normal points from A -> B)
// ============================================================================

void collide_sphere_sphere(Vec3 pos_a, double rad_a, Vec3 pos_b, double rad_b,
                           std::vector<ContactPoint>& out, std::uint64_t fid = 1) {
    const Vec3 d = pos_b - pos_a;
    const double r_sum = rad_a + rad_b;
    const double dist_sq = norm_sq(d);
    if (dist_sq >= r_sum * r_sum) return;
    const double dist = std::sqrt(dist_sq);
    const Vec3 n = (dist > 1e-12) ? (d * (1.0 / dist)) : Vec3{0.0, 1.0, 0.0};
    const double pen = r_sum - dist;
    const Vec3 pt = pos_a + n * (rad_a - 0.5 * pen);
    out.push_back({pt, n, pen, fid});
}

void collide_sphere_plane(Vec3 pos_s, double rad, Vec3 plane_n, double plane_d,
                          std::vector<ContactPoint>& out, std::uint64_t fid = 1) {
    const double signed_dist = dot(pos_s, plane_n) - plane_d;
    if (signed_dist >= rad) return;
    const double pen = rad - signed_dist;
    // Normal points from Sphere (A) toward Plane (B) -> opposite plane_n.
    const Vec3 n_ab = plane_n * (-1.0);
    const Vec3 pt = pos_s - plane_n * (signed_dist + 0.5 * pen);
    out.push_back({pt, n_ab, pen, fid});
}

void collide_sphere_box(Vec3 pos_s, double rad, Vec3 pos_b, const Mat3& rot_b, Vec3 half_b,
                        std::vector<ContactPoint>& out, std::uint64_t fid = 1) {
    const Vec3 local_c = inv_rotate_vec(rot_b, pos_s - pos_b);
    const Vec3 clamped{
        std::clamp(local_c.x, -half_b.x, half_b.x),
        std::clamp(local_c.y, -half_b.y, half_b.y),
        std::clamp(local_c.z, -half_b.z, half_b.z)
    };
    const Vec3 diff = local_c - clamped;
    const double dist_sq = norm_sq(diff);
    if (dist_sq >= rad * rad) return;

    if (dist_sq > 1e-18) {
        const double dist = std::sqrt(dist_sq);
        const Vec3 n_local_b_to_s = diff * (1.0 / dist);
        const Vec3 n_ab = rotate_vec(rot_b, n_local_b_to_s * (-1.0));
        const double pen = rad - dist;
        const Vec3 box_pt = pos_b + rotate_vec(rot_b, clamped);
        const Vec3 pt = box_pt + n_ab * (-0.5 * pen);
        out.push_back({pt, n_ab, pen, fid});
    } else {
        // Sphere center is inside the box; push out via closest face.
        int best_axis = 0;
        double min_face_dist = half_b.x - std::abs(local_c.x);
        for (int axis = 1; axis < 3; ++axis) {
            const double fd = vec3_comp(half_b, axis) - std::abs(vec3_comp(local_c, axis));
            if (fd < min_face_dist) {
                min_face_dist = fd;
                best_axis = axis;
            }
        }
        Vec3 out_local{0.0, 0.0, 0.0};
        set_vec3_comp(out_local, best_axis,
                      (vec3_comp(local_c, best_axis) >= 0.0) ? 1.0 : -1.0);
        const Vec3 face_out_world = rotate_vec(rot_b, out_local);
        const Vec3 n_ab = face_out_world * (-1.0);
        const double pen = rad + min_face_dist;
        const Vec3 pt = pos_s + face_out_world * (min_face_dist - 0.5 * pen);
        out.push_back({pt, n_ab, pen, fid});
    }
}

void collide_sphere_capsule(Vec3 pos_s, double rad_s,
                            Vec3 cap_p0, Vec3 cap_p1, double rad_c,
                            std::vector<ContactPoint>& out) {
    const Vec3 ab = cap_p1 - cap_p0;
    const double len2 = norm_sq(ab);
    const double t = (len2 > 1e-18) ? std::clamp(dot(pos_s - cap_p0, ab) / len2, 0.0, 1.0) : 0.0;
    const Vec3 closest = cap_p0 + ab * t;
    collide_sphere_sphere(pos_s, rad_s, closest, rad_c, out, 1);
}

void collide_capsule_plane(Vec3 p0, Vec3 p1, double rad, Vec3 plane_n, double plane_d,
                           std::vector<ContactPoint>& out) {
    collide_sphere_plane(p0, rad, plane_n, plane_d, out, 1);
    if (norm_sq(p1 - p0) > 1e-12) {
        collide_sphere_plane(p1, rad, plane_n, plane_d, out, 2);
    }
}

void collide_capsule_capsule(Vec3 a0, Vec3 a1, double rad_a,
                             Vec3 b0, Vec3 b1, double rad_b,
                             std::vector<ContactPoint>& out) {
    double s = 0.0, t = 0.0;
    Vec3 ca, cb;
    const double d2 = closest_points_segments(a0, a1, b0, b1, s, t, ca, cb);
    const double r_sum = rad_a + rad_b;
    if (d2 >= r_sum * r_sum) return;
    collide_sphere_sphere(ca, rad_a, cb, rad_b, out, 1);

    // If nearly parallel, also check endpoints projected onto the other segment so
    // lying capsules maintain a stable two-point support line.
    const Vec3 da = a1 - a0;
    const Vec3 db = b1 - b0;
    const double la2 = norm_sq(da);
    const double lb2 = norm_sq(db);
    if (la2 > 1e-12 && lb2 > 1e-12) {
        const double cos_a = std::abs(dot(da, db)) / std::sqrt(la2 * lb2);
        if (cos_a > 0.995) {
            const double t0 = std::clamp(dot(a0 - b0, db) / lb2, 0.0, 1.0);
            const double t1 = std::clamp(dot(a1 - b0, db) / lb2, 0.0, 1.0);
            const Vec3 qb0 = b0 + db * t0;
            const Vec3 qb1 = b0 + db * t1;
            if (norm_sq(a0 - ca) > 1e-8) collide_sphere_sphere(a0, rad_a, qb0, rad_b, out, 2);
            if (norm_sq(a1 - ca) > 1e-8) collide_sphere_sphere(a1, rad_a, qb1, rad_b, out, 3);
        }
    }
}

void collide_box_plane(Vec3 pos_b, const Mat3& rot_b, Vec3 half_b,
                       Vec3 plane_n, double plane_d, std::vector<ContactPoint>& out) {
    const std::size_t start = out.size();
    // Normal must point from Box (A) toward Plane (B); plane_n points out of plane.
    const Vec3 n_box_to_plane = plane_n * (-1.0);

    for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
            for (int sz : {-1, 1}) {
                const Vec3 corner_local{sx * half_b.x, sy * half_b.y, sz * half_b.z};
                const Vec3 corner_world = pos_b + rotate_vec(rot_b, corner_local);
                const double signed_dist = dot(corner_world, plane_n) - plane_d;
                if (signed_dist < 0.0) {
                    const double pen = -signed_dist;
                    const Vec3 pt = corner_world + plane_n * (0.5 * pen);
                    const std::uint64_t fid = static_cast<std::uint64_t>(
                        ((sx > 0) ? 1 : 0) | ((sy > 0) ? 2 : 0) | ((sz > 0) ? 4 : 0)) + 1;
                    out.push_back({pt, n_box_to_plane, pen, fid});
                }
            }
        }
    }
    deduplicate_and_reduce_contacts(out, start);
}

void clip_polygon_against_plane(std::vector<Vec3>& poly, Vec3 plane_n, double plane_d) {
    if (poly.empty()) return;
    std::vector<Vec3> out;
    out.reserve(poly.size() + 2);
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3& a = poly[i];
        const Vec3& b = poly[(i + 1) % n];
        const double da = dot(a, plane_n) - plane_d;
        const double db = dot(b, plane_n) - plane_d;
        const bool in_a = (da <= 1e-12);
        const bool in_b = (db <= 1e-12);
        if (in_a) {
            out.push_back(a);
            if (!in_b) {
                const double t = da / (da - db);
                out.push_back(a + (b - a) * std::clamp(t, 0.0, 1.0));
            }
        } else if (in_b) {
            const double t = da / (da - db);
            out.push_back(a + (b - a) * std::clamp(t, 0.0, 1.0));
        }
    }
    poly = std::move(out);
}

void collide_box_box(Vec3 pos_a, const Mat3& rot_a, Vec3 ha,
                     Vec3 pos_b, const Mat3& rot_b, Vec3 hb,
                     std::vector<ContactPoint>& out) {
    const Vec3 u[3] = {
        {rot_a.m[0], rot_a.m[1], rot_a.m[2]},
        {rot_a.m[3], rot_a.m[4], rot_a.m[5]},
        {rot_a.m[6], rot_a.m[7], rot_a.m[8]}
    };
    const Vec3 v[3] = {
        {rot_b.m[0], rot_b.m[1], rot_b.m[2]},
        {rot_b.m[3], rot_b.m[4], rot_b.m[5]},
        {rot_b.m[6], rot_b.m[7], rot_b.m[8]}
    };
    const double ext_a[3] = {ha.x, ha.y, ha.z};
    const double ext_b[3] = {hb.x, hb.y, hb.z};

    double C[3][3]{};
    double abs_C[3][3]{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i][j] = dot(u[i], v[j]);
            abs_C[i][j] = std::abs(C[i][j]) + 1e-7;
        }
    }

    const Vec3 t_ab = pos_b - pos_a;
    int best_face_code = -1;
    double best_face_pen = std::numeric_limits<double>::infinity();
    Vec3 best_face_axis{};

    // 3 face axes of A (codes 0..2).
    for (int i = 0; i < 3; ++i) {
        const double ra = ext_a[i];
        const double rb = ext_b[0] * abs_C[i][0] + ext_b[1] * abs_C[i][1] + ext_b[2] * abs_C[i][2];
        const double dist = std::abs(dot(t_ab, u[i]));
        const double pen = ra + rb - dist;
        if (pen <= 0.0) return;
        if (pen < best_face_pen) {
            best_face_pen = pen;
            best_face_code = i;
            best_face_axis = (dot(t_ab, u[i]) >= 0.0) ? u[i] : u[i] * (-1.0);
        }
    }

    // 3 face axes of B (codes 3..5).
    for (int j = 0; j < 3; ++j) {
        const double ra = ext_a[0] * abs_C[0][j] + ext_a[1] * abs_C[1][j] + ext_a[2] * abs_C[2][j];
        const double rb = ext_b[j];
        const double dist = std::abs(dot(t_ab, v[j]));
        const double pen = ra + rb - dist;
        if (pen <= 0.0) return;
        if (pen < best_face_pen) {
            best_face_pen = pen;
            best_face_code = 3 + j;
            best_face_axis = (dot(t_ab, v[j]) >= 0.0) ? v[j] : v[j] * (-1.0);
        }
    }

    // 9 edge-edge axes (codes 6..14).
    int best_edge_code = -1;
    double best_edge_pen = std::numeric_limits<double>::infinity();
    Vec3 best_edge_axis{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const Vec3 axis_raw = cross(u[i], v[j]);
            const double len2 = norm_sq(axis_raw);
            if (len2 < 1e-10) continue;
            const Vec3 axis = axis_raw * (1.0 / std::sqrt(len2));
            const double ra = ext_a[0] * std::abs(dot(axis, u[0]))
                            + ext_a[1] * std::abs(dot(axis, u[1]))
                            + ext_a[2] * std::abs(dot(axis, u[2]));
            const double rb = ext_b[0] * std::abs(dot(axis, v[0]))
                            + ext_b[1] * std::abs(dot(axis, v[1]))
                            + ext_b[2] * std::abs(dot(axis, v[2]));
            const double dist = std::abs(dot(t_ab, axis));
            const double pen = ra + rb - dist;
            if (pen <= 0.0) return;
            if (pen < best_edge_pen) {
                best_edge_pen = pen;
                best_edge_code = 6 + 3 * i + j;
                best_edge_axis = (dot(t_ab, axis) >= 0.0) ? axis : axis * (-1.0);
            }
        }
    }

    // Prefer face contact over nearly-tied edge-edge axis for stack stability.
    const bool use_edge = (best_edge_code >= 0)
                       && (best_edge_pen + 1e-4 < best_face_pen * 0.95);
    const Vec3 n_ab = use_edge ? best_edge_axis : best_face_axis;

    if (use_edge) {
        const int ec = best_edge_code - 6;
        const int i = ec / 3;
        const int j = ec % 3;
        Vec3 pa = pos_a;
        for (int k = 0; k < 3; ++k) {
            if (k == i) continue;
            const double s = (dot(u[k], n_ab) >= 0.0) ? 1.0 : -1.0;
            pa = pa + u[k] * (s * ext_a[k]);
        }
        Vec3 pb = pos_b;
        for (int k = 0; k < 3; ++k) {
            if (k == j) continue;
            const double s = (dot(v[k], n_ab) <= 0.0) ? 1.0 : -1.0;
            pb = pb + v[k] * (s * ext_b[k]);
        }
        double s = 0.0, t = 0.0;
        Vec3 ca, cb;
        closest_points_segments(pa - u[i] * ext_a[i], pa + u[i] * ext_a[i],
                                pb - v[j] * ext_b[j], pb + v[j] * ext_b[j],
                                s, t, ca, cb);
        out.push_back({(ca + cb) * 0.5, n_ab, best_edge_pen,
                       static_cast<std::uint64_t>(best_edge_code) + 1});
        return;
    }

    // Face-to-face clipping.
    const bool ref_is_a = (best_face_code < 3);
    const int ref_axis = ref_is_a ? best_face_code : (best_face_code - 3);
    const Vec3 pos_ref = ref_is_a ? pos_a : pos_b;
    const Vec3 pos_inc = ref_is_a ? pos_b : pos_a;
    const Vec3* r_axes = ref_is_a ? u : v;
    const Vec3* i_axes = ref_is_a ? v : u;
    const double* r_ext = ref_is_a ? ext_a : ext_b;
    const double* i_ext = ref_is_a ? ext_b : ext_a;
    // Outward normal of reference face points toward incident box.
    const Vec3 n_ref = ref_is_a ? n_ab : n_ab * (-1.0);

    const Vec3 c_ref = pos_ref + n_ref * r_ext[ref_axis];
    const int t1_idx = (ref_axis + 1) % 3;
    const int t2_idx = (ref_axis + 2) % 3;
    const Vec3 tu = r_axes[t1_idx];
    const Vec3 tv = r_axes[t2_idx];
    const double eu = r_ext[t1_idx];
    const double ev = r_ext[t2_idx];

    // Find most anti-parallel incident face.
    int inc_axis = 0;
    double best_abs = -1.0;
    for (int k = 0; k < 3; ++k) {
        const double a = std::abs(dot(i_axes[k], n_ref));
        if (a > best_abs) { best_abs = a; inc_axis = k; }
    }
    const double inc_sign = (dot(i_axes[inc_axis], n_ref) > 0.0) ? -1.0 : 1.0;
    const Vec3 c_inc = pos_inc + i_axes[inc_axis] * (inc_sign * i_ext[inc_axis]);
    const int j1 = (inc_axis + 1) % 3;
    const int j2 = (inc_axis + 2) % 3;

    std::vector<Vec3> poly{
        c_inc - i_axes[j1] * i_ext[j1] - i_axes[j2] * i_ext[j2],
        c_inc + i_axes[j1] * i_ext[j1] - i_axes[j2] * i_ext[j2],
        c_inc + i_axes[j1] * i_ext[j1] + i_axes[j2] * i_ext[j2],
        c_inc - i_axes[j1] * i_ext[j1] + i_axes[j2] * i_ext[j2]
    };

    clip_polygon_against_plane(poly, tu, dot(c_ref, tu) + eu);
    clip_polygon_against_plane(poly, tu * (-1.0), -dot(c_ref, tu) + eu);
    clip_polygon_against_plane(poly, tv, dot(c_ref, tv) + ev);
    clip_polygon_against_plane(poly, tv * (-1.0), -dot(c_ref, tv) + ev);

    const std::size_t start = out.size();
    for (std::size_t k = 0; k < poly.size(); ++k) {
        const double pen = dot(c_ref - poly[k], n_ref);
        if (pen > 0.0) {
            const Vec3 pt = poly[k] + n_ref * (0.5 * pen);
            const std::uint64_t fid = static_cast<std::uint64_t>((best_face_code + 1) * 16 + k);
            out.push_back({pt, n_ab, pen, fid});
        }
    }
    deduplicate_and_reduce_contacts(out, start);
}

void sort_small_doubles(double* arr, std::size_t n) noexcept {
    for (std::size_t i = 1; i < n; ++i) {
        const double key = arr[i];
        std::size_t j = i;
        while (j > 0 && arr[j - 1] > key) {
            arr[j] = arr[j - 1];
            --j;
        }
        arr[j] = key;
    }
}

void collide_capsule_box(Vec3 p0, Vec3 p1, double rad,
                         Vec3 pos_b, const Mat3& rot_b, Vec3 half_b,
                         std::vector<ContactPoint>& out) {
    // Parameterize capsule segment in box-local frame: p(t) = a + t * d, t in [0, 1].
    const Vec3 a = inv_rotate_vec(rot_b, p0 - pos_b);
    const Vec3 b = inv_rotate_vec(rot_b, p1 - pos_b);
    const Vec3 d = b - a;

    // Collect slab breakpoints along t in [0, 1] for piecewise exact distance^2(t) to AABB.
    std::array<double, 8> breaks{};
    std::size_t nb = 0;
    breaks[nb++] = 0.0;
    breaks[nb++] = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
        const double da = vec3_comp(d, axis);
        if (std::abs(da) <= 1e-14) continue;
        const double a_k = vec3_comp(a, axis);
        const double h_k = vec3_comp(half_b, axis);
        for (double bound : {-h_k, h_k}) {
            const double t = (bound - a_k) / da;
            if (t > 1e-12 && t < 1.0 - 1e-12 && nb < breaks.size()) breaks[nb++] = t;
        }
    }
    sort_small_doubles(breaks.data(), nb);

    std::array<double, 32> cand_t{};
    std::size_t nc = 0;
    auto push_cand = [&](double t) {
        if (nc < cand_t.size()) cand_t[nc++] = t;
    };
    push_cand(0.0);
    push_cand(1.0);

    for (std::size_t k = 0; k + 1 < nb; ++k) {
        const double t0 = breaks[k];
        const double t1 = breaks[k + 1];
        if (t1 - t0 <= 1e-12) continue;
        const double tm = 0.5 * (t0 + t1);
        const Vec3 pm = a + d * tm;

        // Quadratic coefficients for sum_i (p_i(t) - clamped_i)^2 on [t0, t1].
        double qa = 0.0, qb = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
            const double p_m = vec3_comp(pm, axis);
            const double h_k = vec3_comp(half_b, axis);
            if (p_m < -h_k || p_m > h_k) {
                const double bound = (p_m < -h_k) ? -h_k : h_k;
                const double a_k = vec3_comp(a, axis);
                const double d_k = vec3_comp(d, axis);
                qa += d_k * d_k;
                qb += 2.0 * (a_k - bound) * d_k;
            }
        }
        if (qa > 1e-18) {
            push_cand(std::clamp(-qb / (2.0 * qa), t0, t1));
        } else {
            // Segment is parallel to clamped box face on [t0, t1]; include interval ends.
            push_cand(t0);
            push_cand(t1);
        }
    }

    // Also add interior box-clipped endpoints + midpoint if segment intersects box.
    double t_enter = 0.0, t_exit = 1.0;
    bool enters = true;
    for (int axis = 0; axis < 3; ++axis) {
        const double a_k = vec3_comp(a, axis);
        const double d_k = vec3_comp(d, axis);
        const double h_k = vec3_comp(half_b, axis);
        if (std::abs(d_k) <= 1e-14) {
            if (a_k < -h_k || a_k > h_k) { enters = false; break; }
        } else {
            double t0 = (-h_k - a_k) / d_k;
            double t1 = (h_k - a_k) / d_k;
            if (t0 > t1) std::swap(t0, t1);
            t_enter = std::max(t_enter, t0);
            t_exit = std::min(t_exit, t1);
            if (t_enter > t_exit) { enters = false; break; }
        }
    }
    if (enters) {
        push_cand(t_enter);
        push_cand(t_exit);
        push_cand(0.5 * (t_enter + t_exit));
    }

    sort_small_doubles(cand_t.data(), nc);
    const std::size_t start = out.size();
    double last_t = -10.0;
    for (std::size_t k = 0; k < nc; ++k) {
        const double t = cand_t[k];
        if (t - last_t < 1e-4) continue;
        last_t = t;
        const Vec3 pt_world = p0 + (p1 - p0) * t;
        collide_sphere_box(pt_world, rad, pos_b, rot_b, half_b, out, k + 1);
    }
    deduplicate_and_reduce_contacts(out, start);
}

// ============================================================================
// Triangle Mesh Narrowphase (Sphere, Capsule, Box)
// ============================================================================

Vec3 clamp_edge_normal(const MeshTri& tri, int region, Vec3 raw_normal, Vec3 p, Vec3 closest) {
    if (norm_sq(tri.normal) < 0.5) return raw_normal;
    if (region >= 1 && region <= 3) {
        const int e = region - 1;
        if (tri.flat_edge[e]) {
            return tri.normal;
        }
        if (tri.has_adj[e]) {
            const Vec3 n1 = tri.normal;
            const Vec3 n2 = tri.adj_normal[e];
            // If raw_normal lies outside the dihedral wedge [n1, n2], clamp toward n1/n2.
            const Vec3 edge_verts[3] = {tri.v0, tri.v1, tri.v2};
            const Vec3 edge_dir = safe_normalize(edge_verts[(e + 1) % 3] - edge_verts[e], "edge");
            const Vec3 out1 = cross(edge_dir, n1);
            if (dot(p - closest, out1) < 0.0) {
                return n1;
            }
            const double d1 = dot(raw_normal, n1);
            const double d2 = dot(raw_normal, n2);
            if (d1 < 0.0 && d2 < 0.0) {
                return (d1 >= d2) ? n1 : n2;
            }
        }
    }
    return raw_normal;
}

void collide_sphere_triangle_local(Vec3 center_local, double rad, const MeshTri& tri,
                                   bool double_sided, std::uint32_t tri_idx,
                                   std::vector<ContactPoint>& out) {
    if (norm_sq(tri.normal) < 0.5) return;
    int region = 0;
    const Vec3 closest = closest_point_on_triangle(center_local, tri.v0, tri.v1, tri.v2, region);
    const Vec3 diff = center_local - closest;
    const double dist_sq = norm_sq(diff);
    const double signed_plane_dist = dot(center_local - tri.v0, tri.normal);

    if (!double_sided) {
        // Reject hits on the backside beyond a small fraction of radius so thin slabs never misfire.
        const double backface_tol = std::min(0.25 * rad, 0.05);
        if (signed_plane_dist < -backface_tol) return;
    }

    if (signed_plane_dist < 0.0 && !double_sided) {
        // Shallow penetration past the front plane: push out along +tri.normal.
        if (dist_sq >= rad * rad && region != 0) return;
        const double pen = rad - signed_plane_dist;
        if (pen <= 0.0) return;
        const Vec3 n_ab = tri.normal * (-1.0); // Sphere (A) -> Mesh (B)
        const Vec3 pt = center_local - tri.normal * (signed_plane_dist + 0.5 * pen);
        out.push_back({pt, n_ab, pen, static_cast<std::uint64_t>(tri_idx) * 8 + 1});
        return;
    }

    if (dist_sq >= rad * rad) return;
    const double dist = std::sqrt(dist_sq);
    Vec3 push_out;
    if (dist > 1e-12) {
        push_out = diff * (1.0 / dist);
    } else {
        push_out = (signed_plane_dist >= 0.0 || !double_sided) ? tri.normal : tri.normal * (-1.0);
    }
    if (!double_sided) {
        push_out = clamp_edge_normal(tri, region, push_out, center_local, closest);
        if (region >= 4 && region <= 6 && tri.flat_vertex[region - 4]) {
            push_out = tri.normal;
        }
        if (dot(push_out, tri.normal) <= 0.0) return;
    } else if (signed_plane_dist < 0.0 && dot(push_out, tri.normal) > 0.0) {
        push_out = push_out * (-1.0);
    }

    const bool is_flat_boundary = !double_sided
        && ((region >= 1 && region <= 3 && tri.flat_edge[region - 1])
            || (region >= 4 && region <= 6 && tri.flat_vertex[region - 4]));
    const double pen = is_flat_boundary ? (rad - signed_plane_dist) : (rad - dist);
    if (pen <= 0.0) return;
    const Vec3 n_ab = push_out * (-1.0);
    const Vec3 pt = closest + push_out * (0.5 * pen);
    out.push_back({pt, n_ab, pen, static_cast<std::uint64_t>(tri_idx) * 8 + 1});
}

void transform_local_contacts_to_world(std::vector<ContactPoint>& pts, std::size_t start,
                                       Vec3 mesh_pos, const Mat3& mesh_rot) {
    for (std::size_t i = start; i < pts.size(); ++i) {
        pts[i].point = mesh_pos + rotate_vec(mesh_rot, pts[i].point);
        pts[i].normal = rotate_vec(mesh_rot, pts[i].normal);
    }
}

void collide_sphere_trimesh(Vec3 pos_s, double rad,
                            Vec3 pos_m, const Mat3& rot_m,
                            const detail::MeshCache& cache,
                            std::vector<ContactPoint>& out) {
    const Vec3 c_local = inv_rotate_vec(rot_m, pos_s - pos_m);
    const Bounds query{c_local - Vec3{rad, rad, rad}, c_local + Vec3{rad, rad, rad}};
    std::vector<std::uint32_t> tris;
    query_bvh(cache, query, tris);
    const std::size_t start = out.size();
    for (std::uint32_t tid : tris) {
        collide_sphere_triangle_local(c_local, rad, cache.tris[tid], cache.double_sided, tid, out);
    }
    deduplicate_and_reduce_contacts(out, start);
    transform_local_contacts_to_world(out, start, pos_m, rot_m);
}

void collide_capsule_triangle_local(Vec3 p0, Vec3 p1, double rad, const MeshTri& tri,
                                    bool double_sided, std::uint32_t tri_idx,
                                    std::vector<ContactPoint>& out) {
    if (norm_sq(tri.normal) < 0.5) return;
    Vec3 q_seg{}, q_tri{};
    int region = 0;
    const double d2 = closest_points_segment_triangle(
        p0, p1, tri.v0, tri.v1, tri.v2, tri.normal, q_seg, q_tri, region);
    if (d2 < rad * rad) {
        collide_sphere_triangle_local(q_seg, rad, tri, double_sided, tri_idx, out);
    }
    // Check endpoints + prism-clipped interior endpoints for lying capsule stability.
    if (norm_sq(p1 - p0) > 1e-12) {
        if (norm_sq(p0 - q_seg) > 1e-8) {
            collide_sphere_triangle_local(p0, rad, tri, double_sided, tri_idx, out);
        }
        if (norm_sq(p1 - q_seg) > 1e-8) {
            collide_sphere_triangle_local(p1, rad, tri, double_sided, tri_idx, out);
        }
        // Clip segment against the 3 inward edge planes of tri so long horizontal capsules
        // get two contacts across the triangle span even if p0/p1 extend outside.
        double s0 = 0.0, s1 = 1.0;
        const Vec3 verts[3] = {tri.v0, tri.v1, tri.v2};
        bool inside = true;
        for (int e = 0; e < 3; ++e) {
            const Vec3 ea = verts[e];
            const Vec3 eb = verts[(e + 1) % 3];
            const Vec3 inward = cross(tri.normal, eb - ea);
            const double num = dot(inward, p0 - ea);
            const double den = dot(inward, p1 - p0);
            if (std::abs(den) <= 1e-14) {
                if (num < -1e-9) { inside = false; break; }
            } else {
                const double s = -num / den;
                if (den > 0.0) s0 = std::max(s0, s);
                else s1 = std::min(s1, s);
                if (s0 > s1) { inside = false; break; }
            }
        }
        if (inside && s1 - s0 > 1e-4) {
            const Vec3 c0 = p0 + (p1 - p0) * s0;
            const Vec3 c1 = p0 + (p1 - p0) * s1;
            if (norm_sq(c0 - p0) > 1e-8 && norm_sq(c0 - q_seg) > 1e-8) {
                collide_sphere_triangle_local(c0, rad, tri, double_sided, tri_idx, out);
            }
            if (norm_sq(c1 - p1) > 1e-8 && norm_sq(c1 - q_seg) > 1e-8) {
                collide_sphere_triangle_local(c1, rad, tri, double_sided, tri_idx, out);
            }
        }
    }
}

void collide_capsule_trimesh(Vec3 p0_w, Vec3 p1_w, double rad,
                             Vec3 pos_m, const Mat3& rot_m,
                             const detail::MeshCache& cache,
                             std::vector<ContactPoint>& out) {
    const Vec3 p0 = inv_rotate_vec(rot_m, p0_w - pos_m);
    const Vec3 p1 = inv_rotate_vec(rot_m, p1_w - pos_m);
    const Bounds query{
        {std::min(p0.x, p1.x) - rad, std::min(p0.y, p1.y) - rad, std::min(p0.z, p1.z) - rad},
        {std::max(p0.x, p1.x) + rad, std::max(p0.y, p1.y) + rad, std::max(p0.z, p1.z) + rad}
    };
    std::vector<std::uint32_t> tris;
    query_bvh(cache, query, tris);
    const std::size_t start = out.size();
    for (std::uint32_t tid : tris) {
        collide_capsule_triangle_local(p0, p1, rad, cache.tris[tid], cache.double_sided, tid, out);
    }
    deduplicate_and_reduce_contacts(out, start);
    transform_local_contacts_to_world(out, start, pos_m, rot_m);
}

// Box (in box-local space: AABB [-h, +h]) vs Triangle (p0, p1, p2 in box-local space).
// Emits contacts in box-local space with normal pointing Box -> Triangle.
void collide_box_triangle_boxlocal(Vec3 h, const MeshTri& tri_in_mesh,
                                   Vec3 p0, Vec3 p1, Vec3 p2, Vec3 n_tri,
                                   bool double_sided, std::uint32_t tri_idx,
                                   std::vector<ContactPoint>& out) {
    if (norm_sq(n_tri) < 0.5) return;
    const Vec3 f[3] = {p1 - p0, p2 - p1, p0 - p2};
    const Vec3 p[3] = {p0, p1, p2};
    const double ext[3] = {h.x, h.y, h.z};

    // 1. Triangle face normal axis.
    const double r_box_n = h.x * std::abs(n_tri.x) + h.y * std::abs(n_tri.y) + h.z * std::abs(n_tri.z);
    const double d_tri = dot(n_tri, p0);
    double best_pen = std::numeric_limits<double>::infinity();
    Vec3 best_n_ab{}; // Box -> Triangle
    int best_code = -1;

    if (!double_sided) {
        const double pen = d_tri + r_box_n;
        if (pen <= 0.0) return;
        const double backface_tol = std::min({0.25 * h.x, 0.25 * h.y, 0.25 * h.z, 0.05});
        if (d_tri > backface_tol) return;
        best_pen = pen;
        best_n_ab = n_tri * (-1.0); // push box along +n_tri => Box->Tri is -n_tri
        best_code = 0;
    } else {
        const double pen_pos = r_box_n - d_tri;
        const double pen_neg = r_box_n + d_tri;
        if (pen_pos <= 0.0 || pen_neg <= 0.0) return;
        if (pen_pos <= pen_neg) {
            best_pen = pen_pos;
            best_n_ab = n_tri;
        } else {
            best_pen = pen_neg;
            best_n_ab = n_tri * (-1.0);
        }
        best_code = 0;
    }

    // 2. 3 Box face axes (codes 1..3).
    for (int i = 0; i < 3; ++i) {
        const double tmin = std::min({vec3_comp(p0, i), vec3_comp(p1, i), vec3_comp(p2, i)});
        const double tmax = std::max({vec3_comp(p0, i), vec3_comp(p1, i), vec3_comp(p2, i)});
        const double pen_pos = ext[i] - tmin; // Tri on + side of box center -> Box->Tri is +e_i
        const double pen_neg = tmax + ext[i]; // Tri on - side of box center -> Box->Tri is -e_i
        if (pen_pos <= 0.0 || pen_neg <= 0.0) return;
        const double pen = std::min(pen_pos, pen_neg);
        Vec3 cand_n{0.0, 0.0, 0.0};
        set_vec3_comp(cand_n, i, (pen_pos <= pen_neg) ? 1.0 : -1.0);
        if (!double_sided && dot(cand_n * (-1.0), n_tri) <= 0.0) continue;
        if (pen < best_pen) {
            best_pen = pen;
            best_n_ab = cand_n;
            best_code = 1 + i;
        }
    }

    // 3. 9 Edge-edge cross axes (codes 4..12), skipping flat internal edges.
    for (int i = 0; i < 3; ++i) {
        Vec3 e_box{0.0, 0.0, 0.0};
        set_vec3_comp(e_box, i, 1.0);
        for (int j = 0; j < 3; ++j) {
            if (!double_sided && tri_in_mesh.flat_edge[j]) continue;
            const Vec3 axis_raw = cross(e_box, f[j]);
            const double l2 = norm_sq(axis_raw);
            if (l2 < 1e-10) continue;
            const Vec3 axis = axis_raw * (1.0 / std::sqrt(l2));
            const double rb = h.x * std::abs(axis.x) + h.y * std::abs(axis.y) + h.z * std::abs(axis.z);
            const double q0 = dot(axis, p0);
            const double q1 = dot(axis, p1);
            const double q2 = dot(axis, p2);
            const double tmin = std::min({q0, q1, q2});
            const double tmax = std::max({q0, q1, q2});
            const double pen_pos = rb - tmin;
            const double pen_neg = tmax + rb;
            if (pen_pos <= 0.0 || pen_neg <= 0.0) return;

            const double pen = std::min(pen_pos, pen_neg);
            const Vec3 cand_n = (pen_pos <= pen_neg) ? axis : axis * (-1.0);
            if (!double_sided && dot(cand_n * (-1.0), n_tri) <= 0.0) continue;
            if (pen + 1e-4 < best_pen * 0.95) {
                best_pen = pen;
                best_n_ab = cand_n;
                best_code = 4 + 3 * i + j;
            }
        }
    }

    if (best_code < 0 || !is_finite(best_pen) || best_pen <= 0.0) return;

    // Generate contact points on the winning axis.
    if (best_code == 0) {
        // Triangle normal won: clip box supporting face against triangle edges,
        // and clip triangle against box side slabs.
        const Vec3 push_box = best_n_ab * (-1.0); // outward from triangle
        int main_axis = 0;
        double max_c = -1.0;
        for (int k = 0; k < 3; ++k) {
            const double ac = std::abs(vec3_comp(best_n_ab, k));
            if (ac > max_c) { max_c = ac; main_axis = k; }
        }
        const double sgn = (vec3_comp(best_n_ab, main_axis) >= 0.0) ? 1.0 : -1.0;
        const int a1 = (main_axis + 1) % 3;
        const int a2 = (main_axis + 2) % 3;
        Vec3 u1{0, 0, 0}, u2{0, 0, 0}, fc{0, 0, 0};
        set_vec3_comp(fc, main_axis, sgn * ext[main_axis]);
        set_vec3_comp(u1, a1, ext[a1]);
        set_vec3_comp(u2, a2, ext[a2]);

        std::vector<Vec3> box_poly{fc - u1 - u2, fc + u1 - u2, fc + u1 + u2, fc - u1 + u2};
        for (int e = 0; e < 3; ++e) {
            const Vec3 ea = p[e];
            const Vec3 eb = p[(e + 1) % 3];
            const Vec3 edge_out = safe_normalize(cross(eb - ea, n_tri), "tri edge");
            clip_polygon_against_plane(box_poly, edge_out, dot(ea, edge_out));
        }
        const double plane_d_ref = dot(p0, push_box);
        for (std::size_t k = 0; k < box_poly.size(); ++k) {
            const double pen = plane_d_ref - dot(box_poly[k], push_box);
            if (pen > 0.0) {
                const Vec3 pt = box_poly[k] + push_box * (0.5 * pen);
                out.push_back({pt, best_n_ab, pen, static_cast<std::uint64_t>(tri_idx) * 16 + k});
            }
        }
        // Also clip triangle against the 4 side slabs of the box for sharp ridges.
        std::vector<Vec3> tri_poly{p0, p1, p2};
        for (int k : {a1, a2}) {
            Vec3 ax{0, 0, 0};
            set_vec3_comp(ax, k, 1.0);
            clip_polygon_against_plane(tri_poly, ax, ext[k]);
            clip_polygon_against_plane(tri_poly, ax * (-1.0), ext[k]);
        }
        for (std::size_t k = 0; k < tri_poly.size(); ++k) {
            const Vec3& q = tri_poly[k];
            // Exit distance from q inside box along -push_box (= best_n_ab):
            double exit_d = std::numeric_limits<double>::infinity();
            for (int axis = 0; axis < 3; ++axis) {
                const double dir = vec3_comp(best_n_ab, axis);
                if (std::abs(dir) > 1e-12) {
                    const double qk = vec3_comp(q, axis);
                    const double bound = (dir > 0.0) ? ext[axis] : -ext[axis];
                    exit_d = std::min(exit_d, (bound - qk) / dir);
                }
            }
            if (exit_d > 0.0 && exit_d <= best_pen + 1e-6) {
                const Vec3 pt = q + best_n_ab * (0.5 * exit_d);
                out.push_back({pt, best_n_ab, exit_d,
                               static_cast<std::uint64_t>(tri_idx) * 16 + 8 + k});
            }
        }
        return;
    }

    if (best_code >= 1 && best_code <= 3) {
        const int axis = best_code - 1;
        const int a1 = (axis + 1) % 3;
        const int a2 = (axis + 2) % 3;
        const double sgn = (vec3_comp(best_n_ab, axis) >= 0.0) ? 1.0 : -1.0;
        std::vector<Vec3> tri_poly{p0, p1, p2};
        for (int k : {a1, a2}) {
            Vec3 ax{0, 0, 0};
            set_vec3_comp(ax, k, 1.0);
            clip_polygon_against_plane(tri_poly, ax, ext[k]);
            clip_polygon_against_plane(tri_poly, ax * (-1.0), ext[k]);
        }
        for (std::size_t k = 0; k < tri_poly.size(); ++k) {
            const double pen = ext[axis] - sgn * vec3_comp(tri_poly[k], axis);
            if (pen > 0.0) {
                const Vec3 pt = tri_poly[k] + best_n_ab * (0.5 * pen);
                out.push_back({pt, best_n_ab, pen,
                               static_cast<std::uint64_t>(tri_idx) * 16 + k});
            }
        }
        return;
    }

    // Edge-edge contact.
    const int ec = best_code - 4;
    const int i = ec / 3;
    const int j = ec % 3;
    Vec3 box_edge_c{0.0, 0.0, 0.0};
    for (int k = 0; k < 3; ++k) {
        if (k == i) continue;
        set_vec3_comp(box_edge_c, k, (vec3_comp(best_n_ab, k) >= 0.0) ? ext[k] : -ext[k]);
    }
    Vec3 e_dir{0.0, 0.0, 0.0};
    set_vec3_comp(e_dir, i, ext[i]);
    double s = 0.0, t = 0.0;
    Vec3 ca, cb;
    closest_points_segments(box_edge_c - e_dir, box_edge_c + e_dir,
                            p[j], p[(j + 1) % 3], s, t, ca, cb);
    out.push_back({(ca + cb) * 0.5, best_n_ab, best_pen,
                   static_cast<std::uint64_t>(tri_idx) * 16 + 15});
}

void collide_box_trimesh(Vec3 pos_b, const Mat3& rot_b, Vec3 half_b,
                         Vec3 pos_m, const Mat3& rot_m,
                         const detail::MeshCache& cache,
                         std::vector<ContactPoint>& out) {
    // Transform box AABB into mesh-local space to query BVH.
    const Mat3 box_to_mesh = mul(transpose(rot_m), rot_b);
    const Vec3 c_mesh = inv_rotate_vec(rot_m, pos_b - pos_m);
    const Vec3 ext_mesh{
        std::abs(box_to_mesh.m[0]) * half_b.x + std::abs(box_to_mesh.m[3]) * half_b.y
            + std::abs(box_to_mesh.m[6]) * half_b.z,
        std::abs(box_to_mesh.m[1]) * half_b.x + std::abs(box_to_mesh.m[4]) * half_b.y
            + std::abs(box_to_mesh.m[7]) * half_b.z,
        std::abs(box_to_mesh.m[2]) * half_b.x + std::abs(box_to_mesh.m[5]) * half_b.y
            + std::abs(box_to_mesh.m[8]) * half_b.z
    };
    const Bounds query{c_mesh - ext_mesh, c_mesh + ext_mesh};
    std::vector<std::uint32_t> tris;
    query_bvh(cache, query, tris);

    const Mat3 mesh_to_box = transpose(box_to_mesh);
    const std::size_t start = out.size();
    for (std::uint32_t tid : tris) {
        const auto& tri = cache.tris[tid];
        if (norm_sq(tri.normal) < 0.5) continue;
        const Vec3 p0 = inv_rotate_vec(rot_b, pos_m + rotate_vec(rot_m, tri.v0) - pos_b);
        const Vec3 p1 = inv_rotate_vec(rot_b, pos_m + rotate_vec(rot_m, tri.v1) - pos_b);
        const Vec3 p2 = inv_rotate_vec(rot_b, pos_m + rotate_vec(rot_m, tri.v2) - pos_b);
        const Vec3 n_box = rotate_vec(mesh_to_box, tri.normal);
        collide_box_triangle_boxlocal(half_b, tri, p0, p1, p2, n_box,
                                      cache.double_sided, tid, out);
    }
    deduplicate_and_reduce_contacts(out, start);
    for (std::size_t i = start; i < out.size(); ++i) {
        out[i].point = pos_b + rotate_vec(rot_b, out[i].point);
        out[i].normal = rotate_vec(rot_b, out[i].normal);
    }
}

bool collide_with_caches(const RigidBody& a, const detail::MeshCache* cache_a,
                         const RigidBody& b, const detail::MeshCache* cache_b,
                         std::vector<ContactPoint>& out) {
    const std::size_t start = out.size();
    const Mat3 rot_a = quat_to_mat3(a.orientation);
    const Mat3 rot_b = quat_to_mat3(b.orientation);

    auto plane_world = [](const RigidBody& p, const Mat3& r, Vec3& wn, double& wd) {
        wn = rotate_vec(r, safe_normalize(p.collider.plane_normal, "plane normal"));
        wd = dot(wn, p.position) + p.collider.plane_offset;
    };
    auto capsule_pts = [](const RigidBody& c, const Mat3& r, Vec3& p0, Vec3& p1) {
        const Vec3 ay{r.m[3], r.m[4], r.m[5]};
        p0 = c.position - ay * c.collider.half_height;
        p1 = c.position + ay * c.collider.half_height;
    };

    const ShapeType ta = a.collider.type;
    const ShapeType tb = b.collider.type;

    if (ta == ShapeType::Sphere && tb == ShapeType::Sphere) {
        collide_sphere_sphere(a.position, a.collider.radius, b.position, b.collider.radius, out);
    } else if (ta == ShapeType::Sphere && tb == ShapeType::StaticPlane) {
        Vec3 wn; double wd = 0.0;
        plane_world(b, rot_b, wn, wd);
        collide_sphere_plane(a.position, a.collider.radius, wn, wd, out);
    } else if (ta == ShapeType::StaticPlane && tb == ShapeType::Sphere) {
        Vec3 wn; double wd = 0.0;
        plane_world(a, rot_a, wn, wd);
        collide_sphere_plane(b.position, b.collider.radius, wn, wd, out);
        swap_contacts(out, start);
    } else if (ta == ShapeType::Sphere && tb == ShapeType::Box) {
        collide_sphere_box(a.position, a.collider.radius,
                           b.position, rot_b, b.collider.half_extents, out);
    } else if (ta == ShapeType::Box && tb == ShapeType::Sphere) {
        collide_sphere_box(b.position, b.collider.radius,
                           a.position, rot_a, a.collider.half_extents, out);
        swap_contacts(out, start);
    } else if (ta == ShapeType::Sphere && tb == ShapeType::Capsule) {
        Vec3 p0, p1; capsule_pts(b, rot_b, p0, p1);
        collide_sphere_capsule(a.position, a.collider.radius, p0, p1, b.collider.radius, out);
    } else if (ta == ShapeType::Capsule && tb == ShapeType::Sphere) {
        Vec3 p0, p1; capsule_pts(a, rot_a, p0, p1);
        collide_sphere_capsule(b.position, b.collider.radius, p0, p1, a.collider.radius, out);
        swap_contacts(out, start);
    } else if (ta == ShapeType::Box && tb == ShapeType::StaticPlane) {
        Vec3 wn; double wd = 0.0;
        plane_world(b, rot_b, wn, wd);
        collide_box_plane(a.position, rot_a, a.collider.half_extents, wn, wd, out);
    } else if (ta == ShapeType::StaticPlane && tb == ShapeType::Box) {
        Vec3 wn; double wd = 0.0;
        plane_world(a, rot_a, wn, wd);
        collide_box_plane(b.position, rot_b, b.collider.half_extents, wn, wd, out);
        swap_contacts(out, start);
    } else if (ta == ShapeType::Box && tb == ShapeType::Box) {
        collide_box_box(a.position, rot_a, a.collider.half_extents,
                        b.position, rot_b, b.collider.half_extents, out);
    } else if (ta == ShapeType::Capsule && tb == ShapeType::StaticPlane) {
        Vec3 p0, p1; capsule_pts(a, rot_a, p0, p1);
        Vec3 wn; double wd = 0.0;
        plane_world(b, rot_b, wn, wd);
        collide_capsule_plane(p0, p1, a.collider.radius, wn, wd, out);
    } else if (ta == ShapeType::StaticPlane && tb == ShapeType::Capsule) {
        Vec3 p0, p1; capsule_pts(b, rot_b, p0, p1);
        Vec3 wn; double wd = 0.0;
        plane_world(a, rot_a, wn, wd);
        collide_capsule_plane(p0, p1, b.collider.radius, wn, wd, out);
        swap_contacts(out, start);
    } else if (ta == ShapeType::Capsule && tb == ShapeType::Capsule) {
        Vec3 a0, a1, b0, b1;
        capsule_pts(a, rot_a, a0, a1);
        capsule_pts(b, rot_b, b0, b1);
        collide_capsule_capsule(a0, a1, a.collider.radius, b0, b1, b.collider.radius, out);
    } else if (ta == ShapeType::Capsule && tb == ShapeType::Box) {
        Vec3 p0, p1; capsule_pts(a, rot_a, p0, p1);
        collide_capsule_box(p0, p1, a.collider.radius,
                            b.position, rot_b, b.collider.half_extents, out);
    } else if (ta == ShapeType::Box && tb == ShapeType::Capsule) {
        Vec3 p0, p1; capsule_pts(b, rot_b, p0, p1);
        collide_capsule_box(p0, p1, b.collider.radius,
                            a.position, rot_a, a.collider.half_extents, out);
        swap_contacts(out, start);
    } else if (ta == ShapeType::Sphere && tb == ShapeType::StaticTriangleMesh && cache_b) {
        collide_sphere_trimesh(a.position, a.collider.radius, b.position, rot_b, *cache_b, out);
    } else if (ta == ShapeType::StaticTriangleMesh && tb == ShapeType::Sphere && cache_a) {
        collide_sphere_trimesh(b.position, b.collider.radius, a.position, rot_a, *cache_a, out);
        swap_contacts(out, start);
    } else if (ta == ShapeType::Capsule && tb == ShapeType::StaticTriangleMesh && cache_b) {
        Vec3 p0, p1; capsule_pts(a, rot_a, p0, p1);
        collide_capsule_trimesh(p0, p1, a.collider.radius, b.position, rot_b, *cache_b, out);
    } else if (ta == ShapeType::StaticTriangleMesh && tb == ShapeType::Capsule && cache_a) {
        Vec3 p0, p1; capsule_pts(b, rot_b, p0, p1);
        collide_capsule_trimesh(p0, p1, b.collider.radius, a.position, rot_a, *cache_a, out);
        swap_contacts(out, start);
    } else if (ta == ShapeType::Box && tb == ShapeType::StaticTriangleMesh && cache_b) {
        collide_box_trimesh(a.position, rot_a, a.collider.half_extents,
                            b.position, rot_b, *cache_b, out);
    } else if (ta == ShapeType::StaticTriangleMesh && tb == ShapeType::Box && cache_a) {
        collide_box_trimesh(b.position, rot_b, b.collider.half_extents,
                            a.position, rot_a, *cache_a, out);
        swap_contacts(out, start);
    }
    return out.size() > start;
}

} // namespace

bool collide_bodies(const RigidBody& a, const RigidBody& b, std::vector<ContactPoint>& out_points) {
    validate_body_state(a);
    validate_body_state(b);
    std::shared_ptr<const detail::MeshCache> ca, cb;
    if (a.collider.type == ShapeType::StaticTriangleMesh) {
        ca = build_mesh_cache(a.collider.triangle_mesh);
    }
    if (b.collider.type == ShapeType::StaticTriangleMesh) {
        cb = build_mesh_cache(b.collider.triangle_mesh);
    }
    return collide_with_caches(a, ca.get(), b, cb.get(), out_points);
}

// ============================================================================
// Scene Bridge Primitive Mesh Generation
// ============================================================================

Mesh build_collider_mesh(const Collider& collider, std::size_t material_index,
                         const SceneExportOptions& options) {
    validate_collider(collider,
                      (collider.type == ShapeType::StaticPlane
                       || collider.type == ShapeType::StaticTriangleMesh)
                          ? MotionType::Static
                          : MotionType::Dynamic);
    Mesh mesh;
    mesh.material = material_index;

    if (collider.type == ShapeType::Box) {
        mesh.name = "box";
        const Vec3 h = collider.half_extents;
        const Vec3 normals[6] = {
            { 1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0,-1, 0}, {0, 0, 1}, {0, 0,-1}
        };
        const Vec3 tangents[6] = {
            {0, 0,-1}, {0, 0, 1}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0}, {-1, 0, 0}
        };
        const Vec3 bitans[6] = {
            {0, 1, 0}, {0, 1, 0}, {0, 0,-1}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0}
        };
        for (int f = 0; f < 6; ++f) {
            const Vec3 n = normals[f];
            const Vec3 u = tangents[f];
            const Vec3 v = bitans[f];
            auto scale_h = [&](Vec3 d) -> Vec3 { return {d.x * h.x, d.y * h.y, d.z * h.z}; };
            const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
            const Vec3 c00 = scale_h(n - u - v);
            const Vec3 c10 = scale_h(n + u - v);
            const Vec3 c11 = scale_h(n + u + v);
            const Vec3 c01 = scale_h(n - u + v);
            mesh.vertices.push_back({c00, n, {0.0, 1.0}, std::nullopt});
            mesh.vertices.push_back({c10, n, {1.0, 1.0}, std::nullopt});
            mesh.vertices.push_back({c11, n, {1.0, 0.0}, std::nullopt});
            mesh.vertices.push_back({c01, n, {0.0, 0.0}, std::nullopt});
            mesh.indices.insert(mesh.indices.end(),
                                {base, base + 1, base + 2, base, base + 2, base + 3});
        }
        return mesh;
    }

    if (collider.type == ShapeType::Sphere) {
        mesh.name = "sphere";
        const unsigned subdiv = std::clamp(options.sphere_subdivisions, 0u, 4u);
        const double t_gold = (1.0 + std::sqrt(5.0)) * 0.5;
        std::vector<Vec3> pos{
            {-1,  t_gold, 0}, { 1,  t_gold, 0}, {-1, -t_gold, 0}, { 1, -t_gold, 0},
            { 0, -1,  t_gold}, { 0,  1,  t_gold}, { 0, -1, -t_gold}, { 0,  1, -t_gold},
            { t_gold, 0, -1}, { t_gold, 0,  1}, {-t_gold, 0, -1}, {-t_gold, 0,  1}
        };
        for (Vec3& p : pos) p = safe_normalize(p, "sphere");
        std::vector<std::array<std::uint32_t, 3>> tris{
            {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
            {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
            {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
            {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1}
        };
        for (unsigned s = 0; s < subdiv; ++s) {
            std::vector<std::array<std::uint32_t, 3>> next;
            next.reserve(tris.size() * 4);
            for (const auto& tri : tris) {
                auto mid = [&](std::uint32_t ia, std::uint32_t ib) -> std::uint32_t {
                    const Vec3 m = safe_normalize((pos[ia] + pos[ib]) * 0.5, "sphere mid");
                    const std::uint32_t id = static_cast<std::uint32_t>(pos.size());
                    pos.push_back(m);
                    return id;
                };
                const std::uint32_t a = mid(tri[0], tri[1]);
                const std::uint32_t b = mid(tri[1], tri[2]);
                const std::uint32_t c = mid(tri[2], tri[0]);
                next.push_back({tri[0], a, c});
                next.push_back({tri[1], b, a});
                next.push_back({tri[2], c, b});
                next.push_back({a, b, c});
            }
            tris = std::move(next);
        }
        const double r = collider.radius;
        mesh.vertices.reserve(pos.size());
        for (const Vec3& n : pos) {
            const double u = 0.5 + std::atan2(n.z, n.x) / (2.0 * std::numbers::pi);
            const double v = 0.5 - std::asin(std::clamp(n.y, -1.0, 1.0)) / std::numbers::pi;
            mesh.vertices.push_back({n * r, n, {u, v}, std::nullopt});
        }
        mesh.indices.reserve(tris.size() * 3);
        for (const auto& tri : tris) {
            mesh.indices.push_back(tri[0]);
            mesh.indices.push_back(tri[1]);
            mesh.indices.push_back(tri[2]);
        }
        return mesh;
    }

    if (collider.type == ShapeType::Capsule) {
        mesh.name = "capsule";
        const unsigned segs = std::clamp(options.capsule_segments, 8u, 48u);
        const unsigned hemi_rings = std::max(4u, segs / 4u);
        const double r = collider.radius;
        const double hh = collider.half_height;

        // Build latitude rings from bottom pole (-hh - r) to top pole (+hh + r).
        std::vector<double> ring_y;
        std::vector<double> ring_r;
        std::vector<double> ring_ny;
        std::vector<double> ring_nr;
        for (unsigned i = 0; i <= hemi_rings; ++i) {
            const double phi = -0.5 * std::numbers::pi
                             + (0.5 * std::numbers::pi) * (static_cast<double>(i) / hemi_rings);
            ring_y.push_back(-hh + r * std::sin(phi));
            ring_r.push_back(r * std::cos(phi));
            ring_ny.push_back(std::sin(phi));
            ring_nr.push_back(std::cos(phi));
        }
        for (unsigned i = 0; i <= hemi_rings; ++i) {
            const double phi = (0.5 * std::numbers::pi) * (static_cast<double>(i) / hemi_rings);
            ring_y.push_back(hh + r * std::sin(phi));
            ring_r.push_back(r * std::cos(phi));
            ring_ny.push_back(std::sin(phi));
            ring_nr.push_back(std::cos(phi));
        }
        const std::size_t nr = ring_y.size();
        for (std::size_t iy = 0; iy < nr; ++iy) {
            for (unsigned ix = 0; ix <= segs; ++ix) {
                const double theta = (2.0 * std::numbers::pi * ix) / segs;
                const double ct = std::cos(theta);
                const double st = std::sin(theta);
                const Vec3 pos{ring_r[iy] * ct, ring_y[iy], ring_r[iy] * st};
                Vec3 n{ring_nr[iy] * ct, ring_ny[iy], ring_nr[iy] * st};
                n = safe_normalize(n, "capsule normal");
                mesh.vertices.push_back({pos, n, {static_cast<double>(ix) / segs,
                                                  static_cast<double>(iy) / (nr - 1)}, std::nullopt});
            }
        }
        const unsigned stride = segs + 1;
        for (std::size_t iy = 0; iy + 1 < nr; ++iy) {
            for (unsigned ix = 0; ix < segs; ++ix) {
                const std::uint32_t a = static_cast<std::uint32_t>(iy * stride + ix);
                const std::uint32_t b = a + 1;
                const std::uint32_t c = static_cast<std::uint32_t>((iy + 1) * stride + ix);
                const std::uint32_t d = c + 1;
                if (iy > 0) mesh.indices.insert(mesh.indices.end(), {a, c, b});
                if (iy + 2 < nr) mesh.indices.insert(mesh.indices.end(), {b, c, d});
            }
        }
        return mesh;
    }

    if (collider.type == ShapeType::StaticPlane) {
        mesh.name = "plane";
        require(is_finite(options.plane_visual_half_extent) && options.plane_visual_half_extent > 0.0,
                "plane_visual_half_extent must be positive");
        const double s = options.plane_visual_half_extent;
        const Vec3 n = safe_normalize(collider.plane_normal, "plane normal");
        Vec3 t1, t2;
        orthonormal_basis(n, t1, t2);
        // Ensure (t1 x t2) == +n for outward CCW winding.
        if (dot(cross(t1, t2), n) < 0.0) t2 = t2 * (-1.0);
        const Vec3 c = n * collider.plane_offset;
        mesh.vertices = {
            {c - t1 * s - t2 * s, n, {0.0, 1.0}, std::nullopt},
            {c + t1 * s - t2 * s, n, {1.0, 1.0}, std::nullopt},
            {c + t1 * s + t2 * s, n, {1.0, 0.0}, std::nullopt},
            {c - t1 * s + t2 * s, n, {0.0, 0.0}, std::nullopt}
        };
        mesh.indices = {0, 1, 2, 0, 2, 3};
        return mesh;
    }

    // StaticTriangleMesh: copy vertices and compute area-weighted vertex normals.
    mesh.name = "triangle_mesh";
    const auto& tm = collider.triangle_mesh;
    std::vector<Vec3> acc_n(tm.vertices.size(), Vec3{0.0, 0.0, 0.0});
    for (std::size_t t = 0; t + 2 < tm.indices.size(); t += 3) {
        const std::uint32_t i0 = tm.indices[t + 0];
        const std::uint32_t i1 = tm.indices[t + 1];
        const std::uint32_t i2 = tm.indices[t + 2];
        const Vec3 fn = cross(tm.vertices[i1] - tm.vertices[i0], tm.vertices[i2] - tm.vertices[i0]);
        acc_n[i0] = acc_n[i0] + fn;
        acc_n[i1] = acc_n[i1] + fn;
        acc_n[i2] = acc_n[i2] + fn;
    }
    mesh.vertices.reserve(tm.vertices.size());
    for (std::size_t i = 0; i < tm.vertices.size(); ++i) {
        const double l2 = norm_sq(acc_n[i]);
        const Vec3 n = (l2 > 1e-24) ? acc_n[i] * (1.0 / std::sqrt(l2)) : Vec3{0.0, 1.0, 0.0};
        mesh.vertices.push_back({tm.vertices[i], n, {0.0, 0.0}, std::nullopt});
    }
    mesh.indices = tm.indices;
    return mesh;
}

// ============================================================================
// RigidWorld Lifecycle, Validation & Constraint Solvers
// ============================================================================

RigidWorld::RigidWorld(const WorldConfig& config) : config_(config) {
    validate_config(config_);
}

RigidWorld::~RigidWorld() = default;
RigidWorld::RigidWorld(const RigidWorld&) = default;
RigidWorld& RigidWorld::operator=(const RigidWorld&) = default;
RigidWorld::RigidWorld(RigidWorld&&) noexcept = default;
RigidWorld& RigidWorld::operator=(RigidWorld&&) noexcept = default;

void RigidWorld::set_config(const WorldConfig& config) {
    validate_config(config);
    config_ = config;
}

std::size_t RigidWorld::add_body(RigidBody body) {
    require(bodies_.size() < kMaxBodies, "body count exceeds kMaxBodies");
    body.recompute_mass_properties();
    std::shared_ptr<const detail::MeshCache> cache;
    if (body.collider.type == ShapeType::StaticTriangleMesh) {
        const std::size_t tri_count = body.collider.triangle_mesh.indices.size() / 3;
        require(total_static_triangles_ + tri_count <= kMaxStaticTriangles,
                "total static triangles exceed kMaxStaticTriangles");
        total_static_triangles_ += tri_count;
        cache = build_mesh_cache(body.collider.triangle_mesh);
    }
    const std::size_t id = bodies_.size();
    bodies_.push_back(std::move(body));
    mesh_caches_.push_back(std::move(cache));
    return id;
}

void RigidWorld::rebuild_mesh_cache_if_needed(std::size_t id) {
    const auto& b = bodies_[id];
    if (b.collider.type != ShapeType::StaticTriangleMesh) {
        mesh_caches_[id].reset();
        return;
    }
    const auto& tm = b.collider.triangle_mesh;
    if (!mesh_caches_[id] || mesh_caches_[id]->vertex_count != tm.vertices.size()
        || mesh_caches_[id]->index_count != tm.indices.size()
        || mesh_caches_[id]->double_sided != tm.double_sided) {
        mesh_caches_[id] = build_mesh_cache(tm);
    }
}

std::size_t RigidWorld::add_distance_constraint(DistanceConstraint c) {
    const std::size_t total = distance_constraints_.size() + ball_socket_constraints_.size()
                            + hinge_constraints_.size();
    require(total < kMaxConstraints, "constraint count exceeds kMaxConstraints");
    require(c.body_a < bodies_.size(), "DistanceConstraint body_a out of range");
    if (c.body_b.has_value()) {
        require(*c.body_b < bodies_.size(), "DistanceConstraint body_b out of range");
        require(*c.body_b != c.body_a, "DistanceConstraint body_a == body_b");
    }
    require(is_finite(c.local_anchor_a) && is_finite(c.local_anchor_b),
            "non-finite DistanceConstraint anchor");
    require(is_finite(c.rest_length) && c.rest_length >= 0.0 && c.rest_length <= kMaxExtentM * 2.0,
            "DistanceConstraint rest_length must be non-negative and finite");
    require(is_finite(c.compliance) && c.compliance >= 0.0,
            "DistanceConstraint compliance must be non-negative and finite");
    const std::size_t idx = distance_constraints_.size();
    distance_constraints_.push_back(c);
    return idx;
}

std::size_t RigidWorld::add_ball_socket_constraint(BallSocketConstraint c) {
    const std::size_t total = distance_constraints_.size() + ball_socket_constraints_.size()
                            + hinge_constraints_.size();
    require(total < kMaxConstraints, "constraint count exceeds kMaxConstraints");
    require(c.body_a < bodies_.size(), "BallSocketConstraint body_a out of range");
    if (c.body_b.has_value()) {
        require(*c.body_b < bodies_.size(), "BallSocketConstraint body_b out of range");
        require(*c.body_b != c.body_a, "BallSocketConstraint body_a == body_b");
    }
    require(is_finite(c.local_anchor_a) && is_finite(c.local_anchor_b),
            "non-finite BallSocketConstraint anchor");
    const std::size_t idx = ball_socket_constraints_.size();
    ball_socket_constraints_.push_back(c);
    return idx;
}

std::size_t RigidWorld::add_hinge_constraint(HingeConstraint c) {
    const std::size_t total = distance_constraints_.size() + ball_socket_constraints_.size()
                            + hinge_constraints_.size();
    require(total < kMaxConstraints, "constraint count exceeds kMaxConstraints");
    require(c.body_a < bodies_.size(), "HingeConstraint body_a out of range");
    if (c.body_b.has_value()) {
        require(*c.body_b < bodies_.size(), "HingeConstraint body_b out of range");
        require(*c.body_b != c.body_a, "HingeConstraint body_a == body_b");
    }
    require(is_finite(c.local_anchor_a) && is_finite(c.local_anchor_b),
            "non-finite HingeConstraint anchor");
    c.local_axis_a = safe_normalize(c.local_axis_a, "HingeConstraint local_axis_a zero/non-finite");
    c.local_axis_b = safe_normalize(c.local_axis_b, "HingeConstraint local_axis_b zero/non-finite");
    if (c.enable_limits) {
        require(is_finite(c.lower_angle_rad) && is_finite(c.upper_angle_rad)
             && c.lower_angle_rad <= c.upper_angle_rad,
             "HingeConstraint angle limits invalid");
    }
    if (c.enable_motor) {
        require(is_finite(c.target_angular_velocity) && is_finite(c.max_motor_torque)
             && c.max_motor_torque >= 0.0,
             "HingeConstraint motor parameters invalid");
    }
    const std::size_t idx = hinge_constraints_.size();
    hinge_constraints_.push_back(c);
    return idx;
}

const RigidBody& RigidWorld::body(std::size_t id) const {
    require(id < bodies_.size(), "body id out of range");
    return bodies_[id];
}

RigidBody& RigidWorld::mutable_body(std::size_t id) {
    require(id < bodies_.size(), "body id out of range");
    return bodies_[id];
}

void RigidWorld::apply_force(std::size_t body_id, Vec3 force_n) {
    require(body_id < bodies_.size(), "apply_force body_id out of range");
    require(is_finite(force_n), "non-finite force");
    if (bodies_[body_id].motion == MotionType::Dynamic) {
        bodies_[body_id].force = bodies_[body_id].force + force_n;
    }
}

void RigidWorld::apply_torque(std::size_t body_id, Vec3 torque_nm) {
    require(body_id < bodies_.size(), "apply_torque body_id out of range");
    require(is_finite(torque_nm), "non-finite torque");
    if (bodies_[body_id].motion == MotionType::Dynamic) {
        bodies_[body_id].torque = bodies_[body_id].torque + torque_nm;
    }
}

void RigidWorld::apply_impulse(std::size_t body_id, Vec3 impulse_ns, Vec3 world_point) {
    require(body_id < bodies_.size(), "apply_impulse body_id out of range");
    require(is_finite(impulse_ns) && is_finite(world_point), "non-finite impulse or point");
    RigidBody& b = bodies_[body_id];
    if (b.motion != MotionType::Dynamic) return;
    b.recompute_mass_properties();
    b.linear_velocity = b.linear_velocity + impulse_ns * b.inv_mass;
    const Mat3 inv_I = b.world_inverse_inertia();
    b.angular_velocity = b.angular_velocity + mul(inv_I, cross(world_point - b.position, impulse_ns));
}

void RigidWorld::set_body_transform(std::size_t body_id, Vec3 position, Vec4 orientation) {
    require(body_id < bodies_.size(), "set_body_transform body_id out of range");
    require(is_finite(position), "non-finite position");
    bodies_[body_id].position = position;
    bodies_[body_id].orientation = normalize_quat_arg(orientation, "invalid orientation quaternion");
}

void RigidWorld::set_body_velocity(std::size_t body_id, Vec3 linear_velocity, Vec3 angular_velocity) {
    require(body_id < bodies_.size(), "set_body_velocity body_id out of range");
    require(is_finite(linear_velocity) && is_finite(angular_velocity), "non-finite velocity");
    bodies_[body_id].linear_velocity = linear_velocity;
    bodies_[body_id].angular_velocity = angular_velocity;
}

void RigidWorld::validate_all_state() {
    validate_config(config_);
    std::size_t static_tris = 0;
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        bodies_[i].recompute_mass_properties();
        if (bodies_[i].collider.type == ShapeType::StaticTriangleMesh) {
            static_tris += bodies_[i].collider.triangle_mesh.indices.size() / 3;
            require(static_tris <= kMaxStaticTriangles, "total static triangles exceed budget");
        }
        rebuild_mesh_cache_if_needed(i);
    }
}

namespace {

struct SolverBodyCache {
    double inv_mass{0.0};
    Mat3 inv_inertia{};
    Mat3 rot{};
    Vec3 pseudo_v{};
    Vec3 pseudo_w{};
    bool had_impulse{false};
};

struct SolverContact {
    std::size_t a{};
    std::size_t b{};
    Vec3 point{};
    Vec3 n{};
    Vec3 t1{};
    Vec3 t2{};
    Vec3 rA{};
    Vec3 rB{};
    double penetration{0.0};
    double restitution_bias{0.0};
    double friction{0.5};
    double eff_mass_n{0.0};
    double eff_mass_t1{0.0};
    double eff_mass_t2{0.0};
    double lambda_n{0.0};
    double lambda_t1{0.0};
    double lambda_t2{0.0};
    double pseudo_lambda_n{0.0};
    std::uint64_t feature_id{0};
};

double compute_eff_mass(const SolverBodyCache& a, const SolverBodyCache& b,
                        Vec3 rA, Vec3 rB, Vec3 dir) noexcept {
    double k = a.inv_mass + b.inv_mass;
    if (a.inv_mass > 0.0) {
        k += dot(dir, cross(mul(a.inv_inertia, cross(rA, dir)), rA));
    }
    if (b.inv_mass > 0.0) {
        k += dot(dir, cross(mul(b.inv_inertia, cross(rB, dir)), rB));
    }
    return (k > 1e-14) ? (1.0 / k) : 0.0;
}

Vec3 point_velocity(const RigidBody& b, Vec3 r) noexcept {
    return b.linear_velocity + cross(b.angular_velocity, r);
}

void apply_world_impulse(RigidBody& b, SolverBodyCache& c, Vec3 r, Vec3 impulse) noexcept {
    if (c.inv_mass <= 0.0) return;
    b.linear_velocity = b.linear_velocity + impulse * c.inv_mass;
    b.angular_velocity = b.angular_velocity + mul(c.inv_inertia, cross(r, impulse));
    c.had_impulse = true;
}

void apply_pseudo_impulse(SolverBodyCache& c, Vec3 r, Vec3 impulse) noexcept {
    if (c.inv_mass <= 0.0) return;
    c.pseudo_v = c.pseudo_v + impulse * c.inv_mass;
    c.pseudo_w = c.pseudo_w + mul(c.inv_inertia, cross(r, impulse));
    c.had_impulse = true;
}

void apply_angular_impulse(RigidBody& b, SolverBodyCache& c, Vec3 ang_impulse) noexcept {
    if (c.inv_mass <= 0.0) return;
    b.angular_velocity = b.angular_velocity + mul(c.inv_inertia, ang_impulse);
    c.had_impulse = true;
}

void apply_pseudo_angular_impulse(SolverBodyCache& c, Vec3 ang_impulse) noexcept {
    if (c.inv_mass <= 0.0) return;
    c.pseudo_w = c.pseudo_w + mul(c.inv_inertia, ang_impulse);
    c.had_impulse = true;
}

Mat3 compute_point_k_matrix(const SolverBodyCache& ca, Vec3 rA,
                            const SolverBodyCache* cb, Vec3 rB) noexcept {
    double inv_m = ca.inv_mass + (cb ? cb->inv_mass : 0.0);
    Mat3 k{{inv_m, 0, 0, 0, inv_m, 0, 0, 0, inv_m}};
    if (ca.inv_mass > 0.0) {
        const Mat3 sA = skew(rA);
        // -S_A * I_A^{-1} * S_A = S_A^T * I_A^{-1} * S_A (SPD)
        const Mat3 termA = mul(transpose(sA), mul(ca.inv_inertia, sA));
        k = add_mat3(k, termA);
    }
    if (cb && cb->inv_mass > 0.0) {
        const Mat3 sB = skew(rB);
        const Mat3 termB = mul(transpose(sB), mul(cb->inv_inertia, sB));
        k = add_mat3(k, termB);
    }
    return k;
}

// 1-step implicit gyroscopic update in body-local space (Erin Catto GDC 2015).
void apply_implicit_gyroscopic(RigidBody& b, double dt) noexcept {
    if (b.motion != MotionType::Dynamic) return;
    const Mat3 r = quat_to_mat3(b.orientation);
    const Vec3 w_b = inv_rotate_vec(r, b.angular_velocity);
    const Vec3 I = b.inertia_body;
    const Vec3 Iw{I.x * w_b.x, I.y * w_b.y, I.z * w_b.z};
    const Vec3 f = cross(w_b, Iw) * dt;
    if (norm_sq(f) <= 1e-24) return;

    const Mat3 skew_w = skew(w_b);
    const Mat3 skew_Iw = skew(Iw);
    Mat3 diag_I{{I.x, 0, 0, 0, I.y, 0, 0, 0, I.z}};
    // J = diag_I + dt * (skew(w_b) * diag_I - skew(Iw))
    const Mat3 sw_I = mul(skew_w, diag_I);
    Mat3 J = diag_I;
    for (std::size_t k = 0; k < 9; ++k) J.m[k] += dt * (sw_I.m[k] - skew_Iw.m[k]);
    Mat3 J_inv;
    if (invert_mat3(J, J_inv)) {
        const Vec3 dw = mul(J_inv, f);
        const Vec3 w_next = w_b - dw;
        if (is_finite(w_next)) {
            b.angular_velocity = rotate_vec(r, w_next);
        }
    }
}

} // namespace

void RigidWorld::step_substep(double sub_dt, bool is_last_substep) {
    const std::size_t n = bodies_.size();
    std::vector<Vec3> v_pre(n);
    std::vector<SolverBodyCache> cache(n);

    // 1. Integrate external forces & damping; prepare solver caches.
    for (std::size_t i = 0; i < n; ++i) {
        RigidBody& b = bodies_[i];
        cache[i].rot = quat_to_mat3(b.orientation);
        if (b.motion == MotionType::Dynamic) {
            apply_implicit_gyroscopic(b, sub_dt);
            v_pre[i] = b.linear_velocity;
            cache[i].inv_mass = b.inv_mass;
            cache[i].inv_inertia = b.world_inverse_inertia();

            const Vec3 acc = config_.gravity + b.force * b.inv_mass;
            const Vec3 ang_acc = mul(cache[i].inv_inertia, b.torque);
            const double ld = std::exp(-b.linear_damping * sub_dt);
            const double ad = std::exp(-b.angular_damping * sub_dt);
            b.linear_velocity = (b.linear_velocity + acc * sub_dt) * ld;
            b.angular_velocity = (b.angular_velocity + ang_acc * sub_dt) * ad;
        }
    }

    // 2. Broadphase: Sorted AABB Sweep-and-Prune + StaticPlane checks.
    struct IndexedAABB {
        std::size_t body_id;
        Bounds bounds;
        double center_x, center_y, center_z;
    };
    std::vector<IndexedAABB> bounded;
    bounded.reserve(n);
    std::vector<std::size_t> planes;

    for (std::size_t i = 0; i < n; ++i) {
        if (bodies_[i].collider.type == ShapeType::StaticPlane) {
            planes.push_back(i);
        } else {
            Bounds aabb = compute_body_aabb(bodies_[i]);
            const Vec3 margin{1e-4, 1e-4, 1e-4};
            aabb.min = aabb.min - margin;
            aabb.max = aabb.max + margin;
            const Vec3 c = (aabb.min + aabb.max) * 0.5;
            bounded.push_back({i, aabb, c.x, c.y, c.z});
        }
    }

    std::vector<BroadphasePair> pairs;
    if (bounded.size() > 1) {
        // Choose sweep axis by maximum center variance.
        Vec3 mean{0.0, 0.0, 0.0};
        for (const auto& item : bounded) {
            mean.x += item.center_x;
            mean.y += item.center_y;
            mean.z += item.center_z;
        }
        mean = mean * (1.0 / static_cast<double>(bounded.size()));
        Vec3 var{0.0, 0.0, 0.0};
        for (const auto& item : bounded) {
            const double dx = item.center_x - mean.x;
            const double dy = item.center_y - mean.y;
            const double dz = item.center_z - mean.z;
            var.x += dx * dx;
            var.y += dy * dy;
            var.z += dz * dz;
        }
        int axis = 0;
        if (var.y > var.x && var.y >= var.z) axis = 1;
        else if (var.z > var.x && var.z > var.y) axis = 2;

        std::sort(bounded.begin(), bounded.end(), [axis](const IndexedAABB& a, const IndexedAABB& b) {
            const double amin = vec3_comp(a.bounds.min, axis);
            const double bmin = vec3_comp(b.bounds.min, axis);
            if (amin != bmin) return amin < bmin;
            return a.body_id < b.body_id;
        });

        for (std::size_t i = 0; i < bounded.size(); ++i) {
            const auto& A = bounded[i];
            const double a_max = vec3_comp(A.bounds.max, axis);
            for (std::size_t j = i + 1; j < bounded.size(); ++j) {
                const auto& B = bounded[j];
                if (vec3_comp(B.bounds.min, axis) > a_max) break;
                if (bodies_[A.body_id].motion != MotionType::Dynamic
                    && bodies_[B.body_id].motion != MotionType::Dynamic) {
                    continue;
                }
                if (bounds_overlap(A.bounds, B.bounds)) {
                    require(pairs.size() < kMaxBroadphasePairs, "broadphase pair budget exceeded");
                    pairs.push_back({std::min(A.body_id, B.body_id), std::max(A.body_id, B.body_id)});
                }
            }
        }
    }

    for (std::size_t p_id : planes) {
        const Vec3 pn = rotate_vec(cache[p_id].rot, bodies_[p_id].collider.plane_normal);
        const double pd = dot(pn, bodies_[p_id].position) + bodies_[p_id].collider.plane_offset;
        for (const auto& item : bounded) {
            if (bodies_[item.body_id].motion != MotionType::Dynamic) continue;
            // Support point of AABB along -pn:
            const Vec3 min_pt{
                (pn.x >= 0.0) ? item.bounds.min.x : item.bounds.max.x,
                (pn.y >= 0.0) ? item.bounds.min.y : item.bounds.max.y,
                (pn.z >= 0.0) ? item.bounds.min.z : item.bounds.max.z
            };
            if (dot(pn, min_pt) <= pd + 1e-4) {
                require(pairs.size() < kMaxBroadphasePairs, "broadphase pair budget exceeded");
                pairs.push_back({std::min(p_id, item.body_id), std::max(p_id, item.body_id)});
            }
        }
    }

    std::sort(pairs.begin(), pairs.end(), [](const BroadphasePair& x, const BroadphasePair& y) {
        if (x.body_a != y.body_a) return x.body_a < y.body_a;
        return x.body_b < y.body_b;
    });

    // Build sorted list of constraint-disabled collision pairs.
    std::vector<std::pair<std::size_t, std::size_t>> disabled_pairs;
    auto add_disabled = [&](std::size_t a, std::optional<std::size_t> b, bool collide) {
        if (!collide && b.has_value()) {
            disabled_pairs.emplace_back(std::min(a, *b), std::max(a, *b));
        }
    };
    for (const auto& dc : distance_constraints_) add_disabled(dc.body_a, dc.body_b, dc.collide_connected);
    for (const auto& bs : ball_socket_constraints_) add_disabled(bs.body_a, bs.body_b, bs.collide_connected);
    for (const auto& hc : hinge_constraints_) add_disabled(hc.body_a, hc.body_b, hc.collide_connected);
    std::sort(disabled_pairs.begin(), disabled_pairs.end());

    // 3. Narrowphase & SolverContact assembly.
    std::vector<ContactManifold> manifolds;
    std::vector<SolverContact> contacts;
    std::vector<ContactPoint> tmp_pts;
    double max_pen = 0.0;

    for (const auto& pair : pairs) {
        if (!disabled_pairs.empty()
            && std::binary_search(disabled_pairs.begin(), disabled_pairs.end(),
                                  std::pair{pair.body_a, pair.body_b})) {
            continue;
        }
        tmp_pts.clear();
        const bool hit = collide_with_caches(bodies_[pair.body_a], mesh_caches_[pair.body_a].get(),
                                             bodies_[pair.body_b], mesh_caches_[pair.body_b].get(),
                                             tmp_pts);
        if (!hit) continue;

        const RigidBody& bA = bodies_[pair.body_a];
        const RigidBody& bB = bodies_[pair.body_b];
        const double restit = std::max(bA.restitution, bB.restitution);
        const double fric = std::sqrt(bA.friction * bB.friction);

        ContactManifold mf;
        mf.body_a = pair.body_a;
        mf.body_b = pair.body_b;
        mf.points = tmp_pts;
        manifolds.push_back(mf);

        for (const auto& cp : tmp_pts) {
            require(contacts.size() < kMaxContacts, "active contact budget exceeded");
            max_pen = std::max(max_pen, cp.penetration);
            SolverContact sc;
            sc.a = pair.body_a;
            sc.b = pair.body_b;
            sc.point = cp.point;
            sc.n = cp.normal;
            orthonormal_basis(sc.n, sc.t1, sc.t2);
            sc.rA = cp.point - bA.position;
            sc.rB = cp.point - bB.position;
            sc.penetration = cp.penetration;
            sc.friction = fric;
            sc.feature_id = cp.feature_id;

            sc.eff_mass_n = compute_eff_mass(cache[sc.a], cache[sc.b], sc.rA, sc.rB, sc.n);
            sc.eff_mass_t1 = compute_eff_mass(cache[sc.a], cache[sc.b], sc.rA, sc.rB, sc.t1);
            sc.eff_mass_t2 = compute_eff_mass(cache[sc.a], cache[sc.b], sc.rA, sc.rB, sc.t2);

            const Vec3 v_rel = point_velocity(bB, sc.rB) - point_velocity(bA, sc.rA);
            const double vn = dot(v_rel, sc.n);
            if (vn < -config_.restitution_velocity_threshold) {
                sc.restitution_bias = -restit * vn;
            }
            if (!config_.use_split_impulse && sc.penetration > config_.penetration_slop_m) {
                sc.restitution_bias = std::max(
                    sc.restitution_bias,
                    (config_.baumgarte_factor / sub_dt) * (sc.penetration - config_.penetration_slop_m));
            }
            contacts.push_back(sc);
        }
    }

    // 4. Warm starting from previous substep/step.
    if (config_.warm_starting && !warm_impulses_.empty() && !contacts.empty()) {
        for (auto& sc : contacts) {
            const WarmImpulse* best = nullptr;
            double best_d2 = 0.025 * 0.025; // 2.5 cm match threshold
            for (const auto& wi : warm_impulses_) {
                if (wi.body_a != sc.a || wi.body_b != sc.b) continue;
                if (dot(wi.normal, sc.n) < 0.9) continue;
                const double d2 = norm_sq(wi.point - sc.point);
                if (d2 <= best_d2) {
                    best_d2 = d2;
                    best = &wi;
                }
            }
            if (best) {
                const Vec3 old_p = best->normal * best->lambda_n
                                 + best->t1 * best->lambda_t1
                                 + best->t2 * best->lambda_t2;
                const double f = config_.warm_start_factor;
                sc.lambda_n = std::max(0.0, dot(old_p, sc.n) * f);
                sc.lambda_t1 = dot(old_p, sc.t1) * f;
                sc.lambda_t2 = dot(old_p, sc.t2) * f;
                const double max_f = sc.friction * sc.lambda_n;
                const double ft_mag = std::hypot(sc.lambda_t1, sc.lambda_t2);
                if (ft_mag > max_f) {
                    const double scale = (ft_mag > 0.0) ? (max_f / ft_mag) : 0.0;
                    sc.lambda_t1 *= scale;
                    sc.lambda_t2 *= scale;
                }
                const Vec3 imp = sc.n * sc.lambda_n + sc.t1 * sc.lambda_t1 + sc.t2 * sc.lambda_t2;
                if (norm_sq(imp) > 0.0) {
                    apply_world_impulse(bodies_[sc.a], cache[sc.a], sc.rA, imp * (-1.0));
                    apply_world_impulse(bodies_[sc.b], cache[sc.b], sc.rB, imp);
                }
            }
        }
    }

    // Note: let's prepare joint runtime data for Distance, BallSocket, and Hinge constraints.
    struct DistState {
        std::size_t a;
        std::optional<std::size_t> b;
        Vec3 rA, rB, dir;
        double C{0.0};
        double eff_mass{0.0};
        double gamma{0.0};
        double lambda{0.0};
        double pseudo_lambda{0.0};
    };
    std::vector<DistState> dist_states;
    dist_states.reserve(distance_constraints_.size());
    for (const auto& dc : distance_constraints_) {
        const std::size_t ia = dc.body_a;
        const Vec3 rA = rotate_vec(cache[ia].rot, dc.local_anchor_a);
        const Vec3 pA = bodies_[ia].position + rA;
        Vec3 rB{}, pB = dc.local_anchor_b;
        const SolverBodyCache* cb = nullptr;
        if (dc.body_b.has_value()) {
            const std::size_t ib = *dc.body_b;
            cb = &cache[ib];
            rB = rotate_vec(cache[ib].rot, dc.local_anchor_b);
            pB = bodies_[ib].position + rB;
        }
        const Vec3 diff = pB - pA;
        const double len = norm(diff);
        const Vec3 dir = (len > 1e-12) ? (diff * (1.0 / len)) : Vec3{0.0, 1.0, 0.0};
        double k = cache[ia].inv_mass + (cb ? cb->inv_mass : 0.0);
        if (cache[ia].inv_mass > 0.0) {
            k += dot(dir, cross(mul(cache[ia].inv_inertia, cross(rA, dir)), rA));
        }
        if (cb && cb->inv_mass > 0.0) {
            k += dot(dir, cross(mul(cb->inv_inertia, cross(rB, dir)), rB));
        }
        const double alpha = dc.compliance / (sub_dt * sub_dt);
        const double denom = k + alpha;
        const double eff_m = (denom > 1e-14) ? (1.0 / denom) : 0.0;
        const double gamma = alpha * eff_m;
        dist_states.push_back({ia, dc.body_b, rA, rB, dir, len - dc.rest_length,
                               eff_m, gamma, 0.0, 0.0});
    }

    struct BallState {
        std::size_t a;
        std::optional<std::size_t> b;
        Vec3 rA, rB, err;
        Mat3 k_inv;
    };
    std::vector<BallState> ball_states;
    ball_states.reserve(ball_socket_constraints_.size());
    for (const auto& bs : ball_socket_constraints_) {
        const std::size_t ia = bs.body_a;
        const Vec3 rA = rotate_vec(cache[ia].rot, bs.local_anchor_a);
        const Vec3 pA = bodies_[ia].position + rA;
        Vec3 rB{}, pB = bs.local_anchor_b;
        const SolverBodyCache* cb = nullptr;
        if (bs.body_b.has_value()) {
            const std::size_t ib = *bs.body_b;
            cb = &cache[ib];
            rB = rotate_vec(cache[ib].rot, bs.local_anchor_b);
            pB = bodies_[ib].position + rB;
        }
        const Mat3 k = compute_point_k_matrix(cache[ia], rA, cb, rB);
        Mat3 k_inv{};
        if (!invert_mat3(k, k_inv)) k_inv = Mat3{{0, 0, 0, 0, 0, 0, 0, 0, 0}};
        ball_states.push_back({ia, bs.body_b, rA, rB, pB - pA, k_inv});
    }

    struct HingeState {
        std::size_t a;
        std::optional<std::size_t> b;
        Vec3 rA, rB, pt_err;
        Mat3 pt_k_inv;
        Vec3 axis_w, u1, u2;
        double ang_k00{}, ang_k01{}, ang_k11{};
        double ang_err_1{}, ang_err_2{};
        bool has_ang_inv{false};
        double axis_eff_mass{0.0};
        bool enable_limits{false};
        double limit_err{0.0}; // < 0 below lower, > 0 above upper, 0 inside
        bool limit_active{false};
        bool limit_is_upper{false};
        double limit_lambda{0.0};
        bool enable_motor{false};
        double target_w{0.0};
        double max_motor_impulse{0.0};
        double motor_lambda{0.0};
    };
    std::vector<HingeState> hinge_states;
    hinge_states.reserve(hinge_constraints_.size());
    for (const auto& hc : hinge_constraints_) {
        HingeState hs;
        hs.a = hc.body_a;
        hs.b = hc.body_b;
        hs.rA = rotate_vec(cache[hs.a].rot, hc.local_anchor_a);
        const Vec3 pA = bodies_[hs.a].position + hs.rA;
        const Vec3 ax_a = rotate_vec(cache[hs.a].rot, hc.local_axis_a);

        Vec3 pB = hc.local_anchor_b;
        Vec3 ax_b = hc.local_axis_b;
        const SolverBodyCache* cb = nullptr;
        if (hs.b.has_value()) {
            const std::size_t ib = *hs.b;
            cb = &cache[ib];
            hs.rB = rotate_vec(cache[ib].rot, hc.local_anchor_b);
            pB = bodies_[ib].position + hs.rB;
            ax_b = rotate_vec(cache[ib].rot, hc.local_axis_b);
        }
        hs.pt_err = pB - pA;
        const Mat3 pk = compute_point_k_matrix(cache[hs.a], hs.rA, cb, hs.rB);
        if (!invert_mat3(pk, hs.pt_k_inv)) hs.pt_k_inv = Mat3{{0, 0, 0, 0, 0, 0, 0, 0, 0}};

        hs.axis_w = safe_normalize(ax_a, "hinge axis");
        orthonormal_basis(hs.axis_w, hs.u1, hs.u2);
        const Mat3 inv_I_sum = add_mat3(cache[hs.a].inv_inertia,
                                        cb ? cb->inv_inertia : Mat3{{0, 0, 0, 0, 0, 0, 0, 0, 0}});
        const Vec3 iu1 = mul(inv_I_sum, hs.u1);
        const Vec3 iu2 = mul(inv_I_sum, hs.u2);
        const double m00 = dot(hs.u1, iu1);
        const double m01 = dot(hs.u1, iu2);
        const double m11 = dot(hs.u2, iu2);
        const double det = m00 * m11 - m01 * m01;
        if (det > 1e-18) {
            hs.has_ang_inv = true;
            const double idet = 1.0 / det;
            hs.ang_k00 = m11 * idet;
            hs.ang_k01 = -m01 * idet;
            hs.ang_k11 = m00 * idet;
        }
        // Axis alignment error vector: rotation applied to B (rel to A) is cross(ax_b, ax_a).
        const Vec3 cross_ab = cross(ax_b, ax_a);
        const double clen = norm(cross_ab);
        Vec3 rot_err{};
        if (clen > 1e-12) {
            const double angle = std::atan2(clen, dot(ax_a, ax_b));
            rot_err = cross_ab * (angle / clen);
        }
        hs.ang_err_1 = dot(rot_err, hs.u1);
        hs.ang_err_2 = dot(rot_err, hs.u2);

        const double k_ax = dot(hs.axis_w, mul(inv_I_sum, hs.axis_w));
        hs.axis_eff_mass = (k_ax > 1e-14) ? (1.0 / k_ax) : 0.0;

        if (hc.enable_limits) {
            hs.enable_limits = true;
            const Vec3 ref_local_a = orthogonal_unit(hc.local_axis_a);
            const Vec4 align_ab = shortest_arc_quat(hc.local_axis_a, hc.local_axis_b);
            const Vec3 ref_local_b = quat_rotate(align_ab, ref_local_a);
            const Vec3 ref_wa = rotate_vec(cache[hs.a].rot, ref_local_a);
            const Vec3 ref_wb = cb ? rotate_vec(cb->rot, ref_local_b) : ref_local_b;
            // Project onto plane perpendicular to axis_w.
            const Vec3 p_wa = ref_wa - hs.axis_w * dot(ref_wa, hs.axis_w);
            const Vec3 p_wb = ref_wb - hs.axis_w * dot(ref_wb, hs.axis_w);
            const double cur_angle = std::atan2(dot(hs.axis_w, cross(p_wa, p_wb)), dot(p_wa, p_wb));
            if (cur_angle < hc.lower_angle_rad) {
                hs.limit_active = true;
                hs.limit_is_upper = false;
                hs.limit_err = cur_angle - hc.lower_angle_rad; // negative
            } else if (cur_angle > hc.upper_angle_rad) {
                hs.limit_active = true;
                hs.limit_is_upper = true;
                hs.limit_err = cur_angle - hc.upper_angle_rad; // positive
            }
        }
        if (hc.enable_motor) {
            hs.enable_motor = true;
            hs.target_w = hc.target_angular_velocity;
            hs.max_motor_impulse = hc.max_motor_torque * sub_dt;
        }
        hinge_states.push_back(hs);
    }

    // 5. PGS Velocity Solver Iterations.
    for (unsigned iter = 0; iter < config_.velocity_iterations; ++iter) {
        // 5a. Distance constraints.
        for (auto& ds : dist_states) {
            const Vec3 vA = point_velocity(bodies_[ds.a], ds.rA);
            const Vec3 vB = ds.b.has_value() ? point_velocity(bodies_[*ds.b], ds.rB) : Vec3{};
            const double jv = dot(vB - vA, ds.dir);
            const double bias = (!config_.use_split_impulse)
                                    ? (config_.joint_stabilization_factor / sub_dt) * ds.C
                                    : 0.0;
            const double dlam = -ds.eff_mass * (jv + bias + ds.gamma * ds.lambda);
            ds.lambda += dlam;
            const Vec3 imp = ds.dir * dlam;
            apply_world_impulse(bodies_[ds.a], cache[ds.a], ds.rA, imp * (-1.0));
            if (ds.b.has_value()) apply_world_impulse(bodies_[*ds.b], cache[*ds.b], ds.rB, imp);
        }

        // 5b. Ball-socket constraints.
        for (auto& bs : ball_states) {
            const Vec3 vA = point_velocity(bodies_[bs.a], bs.rA);
            const Vec3 vB = bs.b.has_value() ? point_velocity(bodies_[*bs.b], bs.rB) : Vec3{};
            const Vec3 bias = (!config_.use_split_impulse)
                                  ? bs.err * (config_.joint_stabilization_factor / sub_dt)
                                  : Vec3{};
            const Vec3 imp = mul(bs.k_inv, (vB - vA + bias) * (-1.0));
            apply_world_impulse(bodies_[bs.a], cache[bs.a], bs.rA, imp * (-1.0));
            if (bs.b.has_value()) apply_world_impulse(bodies_[*bs.b], cache[*bs.b], bs.rB, imp);
        }

        // 5c. Hinge constraints (point + angular alignment + motor + limits).
        for (auto& hs : hinge_states) {
            const Vec3 vA = point_velocity(bodies_[hs.a], hs.rA);
            const Vec3 vB = hs.b.has_value() ? point_velocity(bodies_[*hs.b], hs.rB) : Vec3{};
            const Vec3 pt_bias = (!config_.use_split_impulse)
                                     ? hs.pt_err * (config_.joint_stabilization_factor / sub_dt)
                                     : Vec3{};
            const Vec3 imp = mul(hs.pt_k_inv, (vB - vA + pt_bias) * (-1.0));
            apply_world_impulse(bodies_[hs.a], cache[hs.a], hs.rA, imp * (-1.0));
            if (hs.b.has_value()) apply_world_impulse(bodies_[*hs.b], cache[*hs.b], hs.rB, imp);

            if (hs.has_ang_inv) {
                const Vec3 wA = bodies_[hs.a].angular_velocity;
                const Vec3 wB = hs.b.has_value() ? bodies_[*hs.b].angular_velocity : Vec3{};
                const Vec3 dw = wB - wA;
                const double j1 = dot(dw, hs.u1)
                    - ((!config_.use_split_impulse)
                           ? (config_.joint_stabilization_factor / sub_dt) * hs.ang_err_1
                           : 0.0);
                const double j2 = dot(dw, hs.u2)
                    - ((!config_.use_split_impulse)
                           ? (config_.joint_stabilization_factor / sub_dt) * hs.ang_err_2
                           : 0.0);
                const double l1 = -(hs.ang_k00 * j1 + hs.ang_k01 * j2);
                const double l2 = -(hs.ang_k01 * j1 + hs.ang_k11 * j2);
                const Vec3 ang_imp = hs.u1 * l1 + hs.u2 * l2;
                apply_angular_impulse(bodies_[hs.a], cache[hs.a], ang_imp * (-1.0));
                if (hs.b.has_value()) apply_angular_impulse(bodies_[*hs.b], cache[*hs.b], ang_imp);
            }

            if (hs.enable_motor && hs.axis_eff_mass > 0.0) {
                const Vec3 wA = bodies_[hs.a].angular_velocity;
                const Vec3 wB = hs.b.has_value() ? bodies_[*hs.b].angular_velocity : Vec3{};
                const double cur_w = dot(wB - wA, hs.axis_w);
                const double d_lam = hs.axis_eff_mass * (hs.target_w - cur_w);
                const double old_lam = hs.motor_lambda;
                hs.motor_lambda = std::clamp(old_lam + d_lam, -hs.max_motor_impulse, hs.max_motor_impulse);
                const double applied = hs.motor_lambda - old_lam;
                const Vec3 ang_imp = hs.axis_w * applied;
                apply_angular_impulse(bodies_[hs.a], cache[hs.a], ang_imp * (-1.0));
                if (hs.b.has_value()) apply_angular_impulse(bodies_[*hs.b], cache[*hs.b], ang_imp);
            }

            if (hs.limit_active && hs.axis_eff_mass > 0.0) {
                const Vec3 wA = bodies_[hs.a].angular_velocity;
                const Vec3 wB = hs.b.has_value() ? bodies_[*hs.b].angular_velocity : Vec3{};
                const double cur_w = dot(wB - wA, hs.axis_w);
                const double bias = (!config_.use_split_impulse)
                                        ? (config_.joint_stabilization_factor / sub_dt) * hs.limit_err
                                        : 0.0;
                const double d_lam = -hs.axis_eff_mass * (cur_w + bias);
                const double old_lam = hs.limit_lambda;
                if (hs.limit_is_upper) {
                    hs.limit_lambda = std::min(0.0, old_lam + d_lam);
                } else {
                    hs.limit_lambda = std::max(0.0, old_lam + d_lam);
                }
                const double applied = hs.limit_lambda - old_lam;
                const Vec3 ang_imp = hs.axis_w * applied;
                apply_angular_impulse(bodies_[hs.a], cache[hs.a], ang_imp * (-1.0));
                if (hs.b.has_value()) apply_angular_impulse(bodies_[*hs.b], cache[*hs.b], ang_imp);
            }
        }

        // 5d. Contact constraints (Normal sweep before Friction sweep; Symmetric Gauss-Seidel).
        const std::size_t mc = contacts.size();
        for (std::size_t k = 0; k < mc; ++k) {
            const std::size_t idx = (iter % 2 == 0) ? k : (mc - 1 - k);
            SolverContact& sc = contacts[idx];
            const Vec3 v_rel = point_velocity(bodies_[sc.b], sc.rB)
                             - point_velocity(bodies_[sc.a], sc.rA);
            const double vn = dot(v_rel, sc.n);
            const double d_ln = sc.eff_mass_n * (sc.restitution_bias - vn);
            const double old_ln = sc.lambda_n;
            sc.lambda_n = std::max(0.0, old_ln + d_ln);
            const double applied = sc.lambda_n - old_ln;
            if (applied != 0.0) {
                const Vec3 imp_n = sc.n * applied;
                apply_world_impulse(bodies_[sc.a], cache[sc.a], sc.rA, imp_n * (-1.0));
                apply_world_impulse(bodies_[sc.b], cache[sc.b], sc.rB, imp_n);
            }
        }
        for (std::size_t k = 0; k < mc; ++k) {
            const std::size_t idx = (iter % 2 == 0) ? k : (mc - 1 - k);
            SolverContact& sc = contacts[idx];
            const Vec3 v_rel = point_velocity(bodies_[sc.b], sc.rB)
                             - point_velocity(bodies_[sc.a], sc.rA);
            double new_t1 = sc.lambda_t1 - sc.eff_mass_t1 * dot(v_rel, sc.t1);
            double new_t2 = sc.lambda_t2 - sc.eff_mass_t2 * dot(v_rel, sc.t2);
            const double max_f = sc.friction * sc.lambda_n;
            const double f_mag = std::hypot(new_t1, new_t2);
            if (f_mag > max_f) {
                const double s = (f_mag > 0.0) ? (max_f / f_mag) : 0.0;
                new_t1 *= s;
                new_t2 *= s;
            }
            const double dt1 = new_t1 - sc.lambda_t1;
            const double dt2 = new_t2 - sc.lambda_t2;
            sc.lambda_t1 = new_t1;
            sc.lambda_t2 = new_t2;
            if (dt1 != 0.0 || dt2 != 0.0) {
                const Vec3 imp_t = sc.t1 * dt1 + sc.t2 * dt2;
                apply_world_impulse(bodies_[sc.a], cache[sc.a], sc.rA, imp_t * (-1.0));
                apply_world_impulse(bodies_[sc.b], cache[sc.b], sc.rB, imp_t);
            }
        }
    }

    // 6. Split-Impulse Position Solver (resolves penetrations & joint drift without energy gain).
    if (config_.use_split_impulse) {
        const double inv_dt = 1.0 / sub_dt;
        for (unsigned iter = 0; iter < config_.position_iterations; ++iter) {
            for (auto& ds : dist_states) {
                const Vec3 pvA = cache[ds.a].pseudo_v + cross(cache[ds.a].pseudo_w, ds.rA);
                const Vec3 pvB = ds.b.has_value()
                                     ? (cache[*ds.b].pseudo_v + cross(cache[*ds.b].pseudo_w, ds.rB))
                                     : Vec3{};
                const double jv = dot(pvB - pvA, ds.dir);
                const double bias = (config_.joint_stabilization_factor * inv_dt) * ds.C;
                const double dlam = -ds.eff_mass * (jv + bias + ds.gamma * ds.pseudo_lambda);
                ds.pseudo_lambda += dlam;
                const Vec3 imp = ds.dir * dlam;
                apply_pseudo_impulse(cache[ds.a], ds.rA, imp * (-1.0));
                if (ds.b.has_value()) apply_pseudo_impulse(cache[*ds.b], ds.rB, imp);
            }

            for (auto& bs : ball_states) {
                const Vec3 pvA = cache[bs.a].pseudo_v + cross(cache[bs.a].pseudo_w, bs.rA);
                const Vec3 pvB = bs.b.has_value()
                                     ? (cache[*bs.b].pseudo_v + cross(cache[*bs.b].pseudo_w, bs.rB))
                                     : Vec3{};
                const Vec3 bias = bs.err * (config_.joint_stabilization_factor * inv_dt);
                const Vec3 imp = mul(bs.k_inv, (pvB - pvA + bias) * (-1.0));
                apply_pseudo_impulse(cache[bs.a], bs.rA, imp * (-1.0));
                if (bs.b.has_value()) apply_pseudo_impulse(cache[*bs.b], bs.rB, imp);
            }

            for (auto& hs : hinge_states) {
                const Vec3 pvA = cache[hs.a].pseudo_v + cross(cache[hs.a].pseudo_w, hs.rA);
                const Vec3 pvB = hs.b.has_value()
                                     ? (cache[*hs.b].pseudo_v + cross(cache[*hs.b].pseudo_w, hs.rB))
                                     : Vec3{};
                const Vec3 pt_bias = hs.pt_err * (config_.joint_stabilization_factor * inv_dt);
                const Vec3 imp = mul(hs.pt_k_inv, (pvB - pvA + pt_bias) * (-1.0));
                apply_pseudo_impulse(cache[hs.a], hs.rA, imp * (-1.0));
                if (hs.b.has_value()) apply_pseudo_impulse(cache[*hs.b], hs.rB, imp);

                if (hs.has_ang_inv) {
                    const Vec3 pwA = cache[hs.a].pseudo_w;
                    const Vec3 pwB = hs.b.has_value() ? cache[*hs.b].pseudo_w : Vec3{};
                    const Vec3 dpw = pwB - pwA;
                    const double j1 = dot(dpw, hs.u1)
                        - (config_.joint_stabilization_factor * inv_dt) * hs.ang_err_1;
                    const double j2 = dot(dpw, hs.u2)
                        - (config_.joint_stabilization_factor * inv_dt) * hs.ang_err_2;
                    const double l1 = -(hs.ang_k00 * j1 + hs.ang_k01 * j2);
                    const double l2 = -(hs.ang_k01 * j1 + hs.ang_k11 * j2);
                    const Vec3 ang_imp = hs.u1 * l1 + hs.u2 * l2;
                    apply_pseudo_angular_impulse(cache[hs.a], ang_imp * (-1.0));
                    if (hs.b.has_value()) apply_pseudo_angular_impulse(cache[*hs.b], ang_imp);
                }

                if (hs.limit_active && hs.axis_eff_mass > 0.0) {
                    const Vec3 pwA = cache[hs.a].pseudo_w;
                    const Vec3 pwB = hs.b.has_value() ? cache[*hs.b].pseudo_w : Vec3{};
                    const double cur_pw = dot(pwB - pwA, hs.axis_w);
                    const double bias = (config_.joint_stabilization_factor * inv_dt) * hs.limit_err;
                    const double d_lam = -hs.axis_eff_mass * (cur_pw + bias);
                    const Vec3 ang_imp = hs.axis_w * d_lam;
                    apply_pseudo_angular_impulse(cache[hs.a], ang_imp * (-1.0));
                    if (hs.b.has_value()) apply_pseudo_angular_impulse(cache[*hs.b], ang_imp);
                }
            }

            const std::size_t mc = contacts.size();
            for (std::size_t k = 0; k < mc; ++k) {
                const std::size_t idx = (iter % 2 == 0) ? k : (mc - 1 - k);
                SolverContact& sc = contacts[idx];
                const double excess = sc.penetration - config_.penetration_slop_m;
                if (excess <= 0.0) continue;
                const Vec3 pvA = cache[sc.a].pseudo_v + cross(cache[sc.a].pseudo_w, sc.rA);
                const Vec3 pvB = cache[sc.b].pseudo_v + cross(cache[sc.b].pseudo_w, sc.rB);
                const double pvn = dot(pvB - pvA, sc.n);
                const double target_v = (config_.baumgarte_factor * inv_dt) * excess;
                const double d_ln = sc.eff_mass_n * (target_v - pvn);
                const double old_ln = sc.pseudo_lambda_n;
                sc.pseudo_lambda_n = std::max(0.0, old_ln + d_ln);
                const double applied = sc.pseudo_lambda_n - old_ln;
                if (applied != 0.0) {
                    const Vec3 imp = sc.n * applied;
                    apply_pseudo_impulse(cache[sc.a], sc.rA, imp * (-1.0));
                    apply_pseudo_impulse(cache[sc.b], sc.rB, imp);
                }
            }
        }
    }

    // 7. Integrate positions and orientations.
    for (std::size_t i = 0; i < n; ++i) {
        RigidBody& b = bodies_[i];
        if (b.motion == MotionType::Static) continue;
        if (b.motion == MotionType::Kinematic) {
            b.position = b.position + b.linear_velocity * sub_dt;
            b.orientation = integrate_quat(b.orientation, b.angular_velocity, sub_dt);
            continue;
        }
        const Vec3 lin_vel = (!cache[i].had_impulse && b.linear_damping == 0.0)
                                 ? (v_pre[i] + b.linear_velocity) * 0.5
                                 : b.linear_velocity;
        b.position = b.position + (lin_vel + cache[i].pseudo_v) * sub_dt;
        b.orientation = integrate_quat(b.orientation, b.angular_velocity + cache[i].pseudo_w, sub_dt);
    }

    // Save warm-start impulses for next substep/step.
    warm_impulses_.clear();
    if (config_.warm_starting) {
        warm_impulses_.reserve(contacts.size());
        for (const auto& sc : contacts) {
            if (sc.lambda_n > 0.0 || sc.lambda_t1 != 0.0 || sc.lambda_t2 != 0.0) {
                warm_impulses_.push_back({sc.a, sc.b, sc.point, sc.n, sc.t1, sc.t2,
                                          sc.lambda_n, sc.lambda_t1, sc.lambda_t2});
            }
        }
    }

    if (is_last_substep) {
        last_broadphase_pairs_ = std::move(pairs);
        last_contacts_ = std::move(manifolds);
        last_metrics_.max_penetration_m = max_pen;
        last_metrics_.active_contacts = contacts.size();
        last_metrics_.broadphase_pairs = last_broadphase_pairs_.size();
    }
}

void RigidWorld::step(double dt) {
    require(is_finite(dt) && dt > 0.0 && dt <= kMaxDtSeconds,
            "step dt must be finite and in (0, 1.0]");
    validate_all_state();

    const double sub_dt = dt / static_cast<double>(config_.substeps);
    for (unsigned s = 0; s < config_.substeps; ++s) {
        const bool is_last = (s + 1 == config_.substeps);
        step_substep(sub_dt, is_last);
    }

    for (RigidBody& b : bodies_) {
        b.force = {0.0, 0.0, 0.0};
        b.torque = {0.0, 0.0, 0.0};
    }

    last_metrics_.simulation_time_s += dt;
    last_metrics_.step_count += 1;

    // Update energy diagnostics on the post-step state.
    double ke = 0.0;
    double pe = 0.0;
    for (const RigidBody& b : bodies_) {
        if (b.motion != MotionType::Dynamic) continue;
        ke += 0.5 * b.mass * norm_sq(b.linear_velocity);
        const Mat3 r = quat_to_mat3(b.orientation);
        const Vec3 w_loc = inv_rotate_vec(r, b.angular_velocity);
        ke += 0.5 * (b.inertia_body.x * w_loc.x * w_loc.x
                   + b.inertia_body.y * w_loc.y * w_loc.y
                   + b.inertia_body.z * w_loc.z * w_loc.z);
        pe += -b.mass * dot(config_.gravity, b.position);
    }
    last_metrics_.kinetic_energy_j = ke;
    last_metrics_.potential_energy_j = pe;
}

void RigidWorld::step_n(double dt, std::size_t steps) {
    require(is_finite(dt) && dt > 0.0 && dt <= kMaxDtSeconds,
            "step_n dt must be finite and in (0, 1.0]");
    for (std::size_t i = 0; i < steps; ++i) {
        step(dt);
    }
}

StepMetrics RigidWorld::metrics() const {
    StepMetrics m = last_metrics_;
    double ke = 0.0;
    double pe = 0.0;
    for (const RigidBody& b : bodies_) {
        if (b.motion != MotionType::Dynamic) continue;
        ke += 0.5 * b.mass * norm_sq(b.linear_velocity);
        const Mat3 r = quat_to_mat3(b.orientation);
        const Vec3 w_loc = inv_rotate_vec(r, b.angular_velocity);
        ke += 0.5 * (b.inertia_body.x * w_loc.x * w_loc.x
                   + b.inertia_body.y * w_loc.y * w_loc.y
                   + b.inertia_body.z * w_loc.z * w_loc.z);
        pe += -b.mass * dot(config_.gravity, b.position);
    }
    m.kinetic_energy_j = ke;
    m.potential_energy_j = pe;
    return m;
}

void RigidWorld::sync_scene(Scene& scene, bool preserve_scale) const {
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        const auto& b = bodies_[i];
        if (!b.scene_node.has_value()) continue;
        const std::size_t nid = *b.scene_node;
        require(nid < scene.nodes.size(), "body scene_node index out of range");
        Vec3 scale{1.0, 1.0, 1.0};
        if (preserve_scale) {
            scale = decompose_trs(scene.nodes[nid].local).scale;
        }
        scene.nodes[nid].local = trs_matrix({b.position, b.orientation, scale});
    }
}

void RigidWorld::sync_scene_nodes(Scene& scene, const std::vector<std::size_t>& body_to_node,
                                  bool preserve_scale) const {
    require(body_to_node.size() == bodies_.size(),
            "body_to_node mapping size must match bodies().size()");
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        const std::size_t nid = body_to_node[i];
        if (nid == std::numeric_limits<std::size_t>::max()) continue;
        require(nid < scene.nodes.size(), "body_to_node index out of range");
        Vec3 scale{1.0, 1.0, 1.0};
        if (preserve_scale) {
            scale = decompose_trs(scene.nodes[nid].local).scale;
        }
        scene.nodes[nid].local = trs_matrix({bodies_[i].position, bodies_[i].orientation, scale});
    }
}

Scene RigidWorld::export_scene(const SceneExportOptions& options,
                               std::vector<std::size_t>* out_body_to_node) const {
    Scene scene;
    scene.camera = options.camera;
    scene.light = options.light;
    if (out_body_to_node) {
        out_body_to_node->assign(bodies_.size(), std::numeric_limits<std::size_t>::max());
    }

    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        const RigidBody& b = bodies_[i];
        validate_body_state(b);
        if (!options.include_static_bodies && b.motion == MotionType::Static) continue;

        Material mat;
        mat.name = b.name.empty() ? ("body_mat_" + std::to_string(i)) : (b.name + "_mat");
        mat.base_color = b.color;
        mat.roughness = (b.motion == MotionType::Static) ? 0.75 : 0.45;
        mat.metallic = 0.05;
        const std::size_t mat_idx = scene.materials.size();
        scene.materials.push_back(std::move(mat));

        Mesh mesh = build_collider_mesh(b.collider, mat_idx, options);
        if (!b.name.empty()) mesh.name = b.name;
        const std::size_t mesh_idx = scene.meshes.size();
        scene.meshes.push_back(std::move(mesh));

        Node node;
        node.name = b.name.empty() ? ("body_" + std::to_string(i)) : b.name;
        node.parent = -1;
        node.local = trs_matrix({b.position, b.orientation, {1.0, 1.0, 1.0}});
        node.meshes.push_back(mesh_idx);
        const std::size_t node_idx = scene.nodes.size();
        scene.nodes.push_back(std::move(node));

        if (out_body_to_node) {
            (*out_body_to_node)[i] = node_idx;
        }
    }

    validate_scene(scene);
    return scene;
}

} // namespace meshyni::physics::rigid
