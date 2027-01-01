#include "meshyni/character_material.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <unordered_map>

namespace meshyni::character_material {
namespace {
using Reg = character_anatomy::SemanticRegion;
using Character = character_anatomy::CharacterMesh;
constexpr double tau = 2 * std::numbers::pi;
void need(bool ok, const char *msg) {
  if (!ok)
    throw std::invalid_argument(msg);
}
double norm(Vec3 a) { return std::sqrt(dot(a, a)); }
Vec3 unit(Vec3 a) {
  double n = norm(a);
  need(n > 1e-15 && std::isfinite(n), "invalid surface basis");
  return a * (1 / n);
}
bool rgb(Vec3 v) {
  return v.x >= 0 && v.x <= 1 && v.y >= 0 && v.y <= 1 && v.z >= 0 && v.z <= 1;
}
void validate(const Appearance &a) {
  need(rgb(a.skin_linear) && rgb(a.iris_linear) && a.melanin >= 0 &&
           a.melanin <= 1 && a.hemoglobin >= 0 && a.hemoglobin <= 1,
       "invalid appearance parameters");
}
enum Slot {
  Body,
  Oily,
  Lip,
  Ear,
  Lid,
  Oral,
  Sclera,
  Iris,
  IrisGold,
  IrisDeep,
  Pupil,
  Limbus,
  Cornea,
  Count
};
Slot slot(Reg r) {
  switch (r) {
  case Reg::Nose:
  case Reg::Forehead:
    return Oily;
  case Reg::LipUpper:
  case Reg::LipLower:
    return Lip;
  case Reg::EarLeft:
  case Reg::EarRight:
    return Ear;
  case Reg::EyelidUpperLeft:
  case Reg::EyelidLowerLeft:
  case Reg::EyelidUpperRight:
  case Reg::EyelidLowerRight:
    return Lid;
  case Reg::MouthCavity:
  case Reg::NostrilLeft:
  case Reg::NostrilRight:
    return Oral;
  default:
    return Body;
  }
}
void append(Scene &s, Mesh m) {
  if (m.indices.empty())
    return;
  auto id = s.meshes.size();
  s.nodes.push_back({m.name, -1, {}, {id}});
  s.meshes.push_back(std::move(m));
}
std::vector<Material> materials(const Appearance &a, const std::string &nm) {
  auto tissue = [&](std::string name, Vec3 c, double r, double mm, double t,
                    double blood) {
    Material m;
    m.name = std::move(name);
    m.base_color = c;
    m.roughness = r;
    m.normal_texture = nm;
    m.optical_model = 1;
    m.ior = 1.4;
    m.tissue_thickness_mm = mm;
    m.tissue_transmission = t;
    m.melanin = a.melanin;
    m.hemoglobin = std::min(1., a.hemoglobin + blood);
    return m;
  };
  auto tint = [&](double r, double g, double b) {
    return Vec3{std::min(1., a.skin_linear.x * r), a.skin_linear.y * g,
                a.skin_linear.z * b};
  };
  auto plain = [](std::string n, Vec3 c, double r) {
    Material m;
    m.name = std::move(n);
    m.base_color = c;
    m.roughness = r;
    return m;
  };
  std::vector<Material> m = {
      tissue("skin / cheek and body", a.skin_linear, .54, 1.25, .025, 0),
      tissue("skin / T-zone", a.skin_linear, .39, .9, .02, 0),
      tissue("lip / vermilion", tint(.98, .54, .64), .34, .78, .075, .10),
      tissue("ear / pinna", tint(1.04, .87, .90), .52, .68, .19, .07),
      tissue("eyelid / rim", tint(1., .84, .88), .37, .68, .085, .04),
      tissue("oral and nasal interior", tint(.32, .19, .24), .43, 1.8, .01,
             .12),
      plain("sclera", {.82, .81, .76}, .26),
      plain("iris / stroma", a.iris_linear, .55),
      plain("iris / collarette",
            {std::min(1., a.iris_linear.x * 1.55), a.iris_linear.y * .91,
             a.iris_linear.z * .62},
            .53),
      plain("iris / radial crypt", a.iris_linear * .61, .55),
      plain("pupil", {.002, .002, .002}, .65),
      plain("limbal ring", a.iris_linear * .27, .42),
      plain("cornea / dielectric", {1, 1, 1}, 0)};
  m[Cornea].optical_model = 2;
  m[Cornea].ior = 1.376;
  return m;
}
std::uint32_t hash(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
void optical(Scene &s, Vec3 center, double r, std::uint32_t seed,
             std::string tag) {
  need(r > .001 && r < .1, "invalid ocular scale");
  constexpr unsigned sectors = 64;
  // Iris is a separate shell just above the globe. Pupil, stochastic radial
  // fibers and limbal ring share exact boundary coordinates.
  std::array<double, 6> f{0, .16, .235, .34, .429, .463};
  auto p = [&](double rad, unsigned j, double dz) {
    double theta = tau * (j % sectors) / sectors;
    return Vec3{r * rad * std::cos(theta), r * rad * std::sin(theta),
                r * (std::sqrt(1. - rad * rad) + dz)};
  };
  std::array<Mesh, Count> groups;
  for (unsigned band = 0; band + 1 < f.size(); ++band)
    for (unsigned j = 0; j < sectors; ++j) {
      Slot id = (band == 0)                                   ? Pupil
                : (band == 4)                                 ? Limbus
                : (band == 1 && hash(seed + j) % 4 != 0)      ? IrisGold
                : (hash(seed + j + 11 * (band / 2)) % 4 == 0) ? IrisDeep
                                                              : Iris;
      auto &g = groups[id];
      g.material = id;
      g.name = tag + " " + s.materials[id].name;
      auto vertex = [&](double frac, unsigned k) {
        Vec3 q = p(frac, k, .003);
        g.vertices.push_back({center + q,
                              unit(q),
                              {.5 + q.x / (2 * r), .5 - q.y / (2 * r)},
                              {}});
      };
      auto i = static_cast<std::uint32_t>(g.vertices.size());
      vertex(f[band], j);
      vertex(f[band + 1], j);
      vertex(f[band + 1], j + 1);
      g.indices.insert(g.indices.end(), {i, i + 1, i + 2});
      if (band) {
        vertex(f[band], j + 1);
        g.indices.insert(g.indices.end(), {i, i + 2, i + 3});
      }
    }
  for (auto &g : groups)
    append(s, std::move(g));
  // Watertight lenticular shell, rim shared rather than two coincident discs.
  // Refraction is the native thin dielectric boundary model.
  Mesh m;
  m.material = Cornea;
  m.name = tag + " cornea";
  auto add = [&](double frac, unsigned k, double dz, bool inward) {
    auto q = p(frac, k, dz);
    auto n = unit(q);
    m.vertices.push_back({center + q,
                          inward ? n * (-1) : n,
                          {.5 + q.x / (2 * r), .5 - q.y / (2 * r)},
                          {}});
    return std::uint32_t(m.vertices.size() - 1);
  };
  constexpr int rings = 6;
  std::array<std::uint32_t, sectors> rim{};
  for (int side = 0; side < 2; ++side) {
    auto prev = std::array<std::uint32_t, sectors>{};
    auto pole = add(0, 0, side ? .014 : .065, side != 0);
    prev.fill(pole);
    for (int row = 1; row <= rings; ++row) {
      auto next = prev;
      double t = double(row) / rings,
             dz = .014 + (side ? 0. : .051) * (1. - t * t);
      for (unsigned j = 0; j < sectors; ++j)
        next[j] =
            (row == rings && side) ? rim[j] : add(.472 * t, j, dz, side != 0);
      if (row == rings && !side)
        rim = next;
      auto tri = [&](auto a, auto b, auto c) {
        if (side)
          std::swap(b, c);
        m.indices.insert(m.indices.end(), {a, b, c});
      };
      for (unsigned j = 0; j < sectors; ++j) {
        auto k = (j + 1) % sectors;
        tri(prev[j], next[j], next[k]);
        if (row > 1)
          tri(prev[j], next[k], prev[k]);
      }
      prev = next;
    }
  }
  append(s, std::move(m));
}
double ease(double t) { return t * t * (3. - 2. * t); }
double noise(Vec3 p, std::uint32_t seed) {
  int i[3] = {int(std::floor(p.x)), int(std::floor(p.y)), int(std::floor(p.z))};
  Vec3 d{ease(p.x - i[0]), ease(p.y - i[1]), ease(p.z - i[2])};
  double v = 0;
  for (int z = 0; z < 2; ++z)
    for (int y = 0; y < 2; ++y)
      for (int x = 0; x < 2; ++x) {
        auto h = hash(seed ^ hash(std::uint32_t(i[0] + x)) ^
                      (hash(std::uint32_t(i[1] + y)) * 37u) ^
                      (hash(std::uint32_t(i[2] + z)) * 131u));
        v += (x ? d.x : 1 - d.x) * (y ? d.y : 1 - d.y) * (z ? d.z : 1 - d.z) *
             (double(h) / 4294967295.);
      }
  return v;
}
} // namespace
Scene surface_scene(const Character &c, const Appearance &a, std::string nm) {
  validate(a);
  need(!std::filesystem::path(nm).has_parent_path() &&
           nm.find(':') == nm.npos && nm != ".." && nm.find('\\') == nm.npos,
       "expected single local normal texture filename");
  need(c.skin.indices.size() % 3 == 0 &&
           c.triangle_regions.size() == c.skin.indices.size() / 3,
       "invalid material region count");
  Scene s;
  s.materials = materials(a, nm);
  std::array<Mesh, 6> skin;
  std::array<std::unordered_map<std::uint32_t, std::uint32_t>, 6> ids;
  for (std::size_t it = 0; it < c.triangle_regions.size(); ++it) {
    auto k = slot(c.triangle_regions[it]);
    auto &m = skin[k];
    for (int j = 0; j < 3; ++j) {
      auto old = c.skin.indices[it * 3 + j];
      auto [i, newv] =
          ids[k].emplace(old, static_cast<std::uint32_t>(m.vertices.size()));
      if (newv)
        m.vertices.push_back(c.skin.vertices.at(old));
      m.indices.push_back(i->second);
    }
  }
  for (unsigned i = 0; i < skin.size(); ++i) {
    skin[i].material = i;
    skin[i].name = s.materials[i].name;
    append(s, std::move(skin[i]));
  }
  for (unsigned j = 0; j < 2; ++j) {
    Mesh m = c.eyes[j];
    need(!m.indices.empty(), "missing anatomical globe");
    m.material = Sclera;
    append(s, std::move(m));
    optical(s, c.eye_centers[j], c.eye_radius, a.seed + j,
            j ? "right" : "left");
  }
  set_diagnostic_view(s, c, 0, false);
  validate_scene(s);
  return s;
}
void set_diagnostic_view(Scene &s, const Character &c, unsigned view,
                         bool studio) {
  need(view < 4, "view must be 0 front, 1 profile, 2 rear or 3 three-quarter");
  Vec3 p = (c.eye_centers[0] + c.eye_centers[1]) * .5;
  double scale = c.eye_radius / .014;
  const Vec3 dirs[] = {{0, 0, 1}, {1, 0, 0}, {0, 0, -1}, {.63, .04, .78}};
  s.camera.target = p + Vec3{0, -.032 * scale, -.045 * scale};
  s.camera.position = s.camera.target + dirs[view] * (.59 * scale);
  s.camera.fov_y_degrees = 37;
  s.light.direction = studio ? Vec3{-.72, -.42, -.56} : Vec3{-.36, -.32, -.87};
  s.light.color = studio ? Vec3{1, .88, .77} : Vec3{1, 1, 1};
  s.light.intensity = studio ? 3.1 : 2.25;
  s.light.angular_radius_degrees = studio ? 6. : 3.;
}
Atlas bake_skin_microdetails(const Character &c, unsigned res,
                             const Appearance &a) {
  validate(a);
  need(res >= 16 && res <= 2048, "atlas budget 16..2048");
  auto &m = c.skin;
  need(m.indices.size() % 3 == 0 &&
           m.indices.size() / 3 == c.triangle_regions.size(),
       "invalid atlas source");
  Atlas o;
  o.resolution = res;
  o.rgb_linear.resize(3ull * res * res);
  std::vector<unsigned char> used(std::size_t(res) * res);
  for (std::size_t k = 0; k < used.size(); ++k) {
    o.rgb_linear[3 * k] = 128;
    o.rgb_linear[3 * k + 1] = 128;
    o.rgb_linear[3 * k + 2] = 255;
  }
  std::size_t work = 0;
  for (std::size_t it = 0; it < c.triangle_regions.size(); ++it) {
    auto &v0 = m.vertices.at(m.indices[it * 3]);
    auto &v1 = m.vertices.at(m.indices[it * 3 + 1]);
    auto &v2 = m.vertices.at(m.indices[it * 3 + 2]);
    auto uv = v0.uv;
    for (auto v : {&v0, &v1, &v2})
      need(v->uv.x >= 0 && v->uv.x <= 1 && v->uv.y >= 0 && v->uv.y <= 1 &&
               norm(v->position) < 100.,
           "invalid atlas coordinate");
    double x1 = v1.uv.x - uv.x, y1 = v1.uv.y - uv.y, x2 = v2.uv.x - uv.x,
           y2 = v2.uv.y - uv.y, det = x1 * y2 - x2 * y1;
    need(det > 1e-17, "positive, nondegenerate C UVs required");
    auto e1 = v1.position - v0.position, e2 = v2.position - v0.position;
    auto du = (e1 * y2 - e2 * y1) * (1 / det),
         dv = (e2 * x1 - e1 * x2) * (1 / det);
    double footprint = std::max(norm(du), norm(dv)) / res;
    auto t = unit(du), b = unit(dv - t * dot(dv, t));
    auto k = slot(c.triangle_regions[it]);
    int xmin = int(std::floor(res * std::min({uv.x, v1.uv.x, v2.uv.x}))),
        xmax =
            std::min(int(res) - 1,
                     int(std::floor(res * std::max({uv.x, v1.uv.x, v2.uv.x}))));
    int ymin = int(std::floor(res * std::min({uv.y, v1.uv.y, v2.uv.y}))),
        ymax =
            std::min(int(res) - 1,
                     int(std::floor(res * std::max({uv.y, v1.uv.y, v2.uv.y}))));
    for (int y = ymin; y <= ymax; ++y)
      for (int x = xmin; x <= xmax; ++x) {
        need(++work <= 90000000, "atlas raster work budget");
        double u = (x + .5) / res - uv.x, v = (y + .5) / res - uv.y,
               w1 = (u * y2 - x2 * v) / det, w2 = (x1 * v - u * y1) / det,
               w0 = 1. - w1 - w2;
        if (std::min({w0, w1, w2}) < -1e-10)
          continue;
        auto i = std::size_t(y) * res + x;
        if (used[i]) {
          if (std::min({w0, w1, w2}) > 1e-7 && used[i] == 2)
            ++o.overlapping;
          continue;
        }
        used[i] = std::min({w0, w1, w2}) > 1e-7 ? 2 : 1;
        ++o.covered;
        auto p = v0.position + e1 * w1 + e2 * w2;
        double f = k == Lip ? 1150. : 1800.;
        double cutoff = std::clamp(1. - 2 * f * footprint, 0., 1.);
        if (cutoff < .001)
          ++o.filtered;
        auto height = [&](Vec3 q) {
          double n = noise(q * f, a.seed);
          double broad = std::clamp(1. - 2. * 180 * footprint, 0., 1.);
          return -.000043 * cutoff * std::pow(n, 3) +
                 .000018 * broad * noise(q * 180., a.seed + 7);
        };
        double h = .000045;
        auto nn =
            unit({-(height(p + t * h) - height(p - t * h)) / (2 * h),
                  -(height(p + b * h) - height(p - b * h)) / (2 * h), 1.});
        auto enc = [](double g) {
          return static_cast<std::uint8_t>(std::lround((g * .5 + .5) * 255));
        };
        o.rgb_linear[3 * i] = enc(nn.x);
        o.rgb_linear[3 * i + 1] = enc(nn.y);
        o.rgb_linear[3 * i + 2] = enc(nn.z);
      }
  }
  need(o.covered && o.overlapping == 0, "UV atlas empty or overlapping");
  return o;
}
void write_microdetails(const Atlas &a, const std::filesystem::path &p) {
  need(a.resolution >= 16 && a.resolution <= 2048 &&
           a.rgb_linear.size() == 3ull * a.resolution * a.resolution,
       "invalid map payload");
  need(p.extension() == ".ppm" &&
           !std::filesystem::exists(std::filesystem::symlink_status(p)),
       "new PPM file required");
  std::ofstream f(p, std::ios::binary);
  f << "P6\n" << a.resolution << " " << a.resolution << "\n255\n";
  f.write(reinterpret_cast<const char *>(a.rgb_linear.data()),
          static_cast<std::streamsize>(a.rgb_linear.size()));
  f.close();
  if (!f)
    throw std::runtime_error("cannot save procedural normal atlas");
}
} // namespace meshyni::character_material
