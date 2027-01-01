#include "meshyni/character_rig.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace meshyni::character_rig {
namespace {
using J = nlohmann::json;
using B = std::vector<unsigned char>;
namespace fs = std::filesystem;
void req(bool v, const char *m) {
  if (!v)
    throw std::invalid_argument(m);
}
void put32(B &b, std::uint32_t x) {
  for (unsigned i = 0; i < 4; i++)
    b.push_back((x >> (8 * i)) & 255);
}
void pad(B &b, unsigned char c = 0) {
  while (b.size() % 4)
    b.push_back(c);
}
struct Writer {
  J doc = {
      {"asset",
       {{"version", "2.0"}, {"generator", "Meshyni semantic rig exporter"}}},
      {"scene", 0}};
  B bin;
  template <class F>
  std::size_t acc(std::size_t count, unsigned components, std::string type,
                  unsigned ct, F get, bool bounds = false) {
    constexpr std::size_t limit = 128u << 20;
    auto bytes = ct == 5123 ? 2u : 4u;
    req(count > 0 && components > 0 && bin.size() < limit - 4 &&
            count <= (limit - bin.size() - 4) / components / bytes,
        "GLB: bounded nonempty buffer required");
    pad(bin);
    auto off = bin.size();
    std::vector<double> low(components,
                            std::numeric_limits<double>::infinity()),
        high(components, -low[0]);
    for (std::size_t i = 0; i < count; i++)
      for (unsigned k = 0; k < components; k++) {
        double x = get(i, k);
        req(std::isfinite(x), "GLB: nonfinite component");
        if (ct == 5126) {
          float f = static_cast<float>(x);
          req(std::isfinite(f), "GLB: cannot represent float");
          x = f;
          put32(bin, std::bit_cast<std::uint32_t>(f));
        } else {
          double mx = ct == 5123 ? 65535. : 4294967295.;
          req(x >= 0 && x <= mx && x == std::floor(x),
              "GLB: unrepresentable joint/index");
          auto u = std::uint32_t(x);
          if (ct == 5123) {
            bin.push_back(u & 255);
            bin.push_back(u >> 8);
          } else
            put32(bin, u);
        }
        if (bounds) {
          low[k] = std::min(low[k], x);
          high[k] = std::max(high[k], x);
        }
      }
    auto vi = doc["bufferViews"].size();
    doc["bufferViews"].push_back(
        {{"buffer", 0}, {"byteOffset", off}, {"byteLength", bin.size() - off}});
    J a = {{"bufferView", vi},
           {"count", count},
           {"componentType", ct},
           {"type", std::move(type)}};
    if (bounds) {
      a["min"] = low;
      a["max"] = high;
    }
    auto id = doc["accessors"].size();
    doc["accessors"].push_back(a);
    return id;
  }
};
double el(Vec3 v, unsigned k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }
J v3(Vec3 v) { return J::array({v.x, v.y, v.z}); }
} // namespace
static void write_impl(const AnimatedAsset &a, const fs::path &dest,
                       const Rig *semantic) {
  validate_asset(a);
  req(!dest.empty() && dest.extension() == ".glb" && !fs::exists(dest),
      "GLB destination must be new .glb");
  Writer w;
  auto &d = w.doc;
  auto &s = a.scene;
  for (auto &m : s.materials) {
    req(m.base_color_texture.empty() && m.normal_texture.empty() &&
            m.optical_model == 0 && m.anisotropy == 0,
        "GLB does not export textured/optical/anisotropic materials");
    d["materials"].push_back(
        {{"name", m.name},
         {"pbrMetallicRoughness",
          {{"baseColorFactor",
            {m.base_color.x, m.base_color.y, m.base_color.z, 1.0}},
           {"metallicFactor", m.metallic},
           {"roughnessFactor", m.roughness}}}});
  }
  std::vector<const SkinBinding *> binds(s.meshes.size());
  for (auto &b : a.bindings) {
    req(!binds.at(b.mesh), "GLB: multiply bound meshes unsupported");
    binds[b.mesh] = &b;
  }
  std::vector<std::size_t> owners(s.meshes.size());
  std::vector<J> nodes(s.nodes.size());
  J roots = J::array();
  for (std::size_t i = 0; i < s.nodes.size(); i++) {
    auto &n = s.nodes[i];
    auto &t = a.rest_trs[i];
    auto &j = nodes[i];
    j["name"] = n.name;
    j["translation"] = v3(t.translation);
    j["rotation"] = {t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w};
    j["scale"] = v3(t.scale);
    if (n.parent < 0)
      roots.push_back(i);
    else
      nodes.at(n.parent)["children"].push_back(i);
    req(n.meshes.size() <= 1, "GLB: use one primitive per unique mesh node");
    if (!n.meshes.empty()) {
      auto mi = n.meshes.front();
      req(++owners.at(mi) == 1, "GLB: mesh instances unsupported");
      j["mesh"] = mi;
      if (auto b = binds[mi]) {
        req(b->node == i, "GLB: binding node mismatch");
        j["skin"] = b->skin;
      }
      if (!a.node_morph_weights[i].empty())
        j["weights"] = a.node_morph_weights[i];
    }
  }
  d["nodes"] = nodes;
  d["scenes"] = J::array({{{"nodes", roots}}});
  for (auto &sk : a.skins) {
    auto ai = w.acc(sk.inverse_bind.size(), 16, "MAT4", 5126,
                    [&](auto i, auto k) { return sk.inverse_bind[i].m[k]; });
    d["skins"].push_back({{"name", sk.name},
                          {"joints", sk.joints},
                          {"inverseBindMatrices", ai}});
  }
  std::vector<const MeshMorph *> morph(s.meshes.size());
  for (auto &m : a.morphs)
    morph[m.mesh] = &m;
  for (std::size_t i = 0; i < s.meshes.size(); i++) {
    auto &m = s.meshes[i];
    req(owners[i] == 1, "GLB: unused mesh unsupported");
    auto nv = m.vertices.size();
    J attr = J::object();
    attr["POSITION"] = w.acc(
        nv, 3, "VEC3", 5126,
        [&](auto i, auto k) { return el(m.vertices[i].position, k); }, true);
    attr["NORMAL"] = w.acc(nv, 3, "VEC3", 5126, [&](auto i, auto k) {
      return el(m.vertices[i].normal, k);
    });
    attr["TEXCOORD_0"] = w.acc(nv, 2, "VEC2", 5126, [&](auto i, auto k) {
      return k ? m.vertices[i].uv.y : m.vertices[i].uv.x;
    });
    auto nt = std::count_if(m.vertices.begin(), m.vertices.end(),
                            [](auto &v) { return v.tangent.has_value(); });
    req(!nt || std::size_t(nt) == nv, "GLB: mixed tangent availability");
    if (nt)
      attr["TANGENT"] = w.acc(nv, 4, "VEC4", 5126, [&](auto i, auto k) {
        auto t = *m.vertices[i].tangent;
        return k == 0 ? t.x : k == 1 ? t.y : k == 2 ? t.z : t.w;
      });
    if (auto b = binds[i]) {
      attr["JOINTS_0"] = w.acc(nv, 4, "VEC4", 5123, [&](auto v, auto k) {
        return b->vertices[v].joints[k];
      });
      attr["WEIGHTS_0"] = w.acc(nv, 4, "VEC4", 5126, [&](auto v, auto k) {
        return b->vertices[v].weights[k];
      });
    }
    J p = {{"attributes", attr},
           {"material", m.material},
           {"mode", 4},
           {"indices", w.acc(m.indices.size(), 1, "SCALAR", 5125,
                             [&](auto v, auto) { return m.indices[v]; })}};
    J mesh = {{"name", m.name}};
    if (auto mor = morph[i]) {
      mesh["weights"] = mor->default_weights;
      if (semantic && i == semantic->asset.scene.nodes.at(semantic->body_node)
                               .meshes.at(0)) {
        std::vector<std::string> names(mor->targets.size());
        for (auto &[name, k] : semantic->shapes)
          names.at(k) = name;
        req(std::all_of(names.begin(), names.end(),
                        [](auto &n) { return !n.empty(); }),
            "incomplete semantic shape names");
        mesh["extras"]["targetNames"] = std::move(names);
      }
      for (auto &t : mor->targets) {
        J target = J::object();
        if (!t.positions.empty())
          target["POSITION"] = w.acc(
              nv, 3, "VEC3", 5126,
              [&](auto i, auto k) { return el(t.positions[i], k); }, true);
        if (!t.normals.empty())
          target["NORMAL"] = w.acc(nv, 3, "VEC3", 5126, [&](auto i, auto k) {
            return el(t.normals[i], k);
          });
        req(!target.empty(), "GLB: empty morph channel unsupported");
        p["targets"].push_back(target);
      }
    }
    mesh["primitives"] = J::array({p});
    d["meshes"].push_back(mesh);
  }
  for (auto &clip : a.clips) {
    J anim = {{"name", clip.name}};
    for (auto &c : clip.channels) {
      auto input = w.acc(
          c.times.size(), 1, "SCALAR", 5126,
          [&](auto i, auto) { return c.times[i]; }, true);
      for (std::size_t k = 1; k < c.times.size(); k++)
        req(float(c.times[k]) > float(c.times[k - 1]),
            "GLB key times collapse at float32");
      unsigned n = c.path == ChannelPath::Weights    ? 1
                   : c.path == ChannelPath::Rotation ? 4
                                                     : 3;
      auto output =
          w.acc(c.values.size() / n, n,
                n == 1   ? "SCALAR"
                : n == 4 ? "VEC4"
                         : "VEC3",
                5126, [&](auto i, auto k) { return c.values[i * n + k]; });
      auto sample = anim["samplers"].size();
      anim["samplers"].push_back(
          {{"input", input},
           {"output", output},
           {"interpolation", c.interpolation == Interpolation::Step ? "STEP"
                             : c.interpolation == Interpolation::CubicSpline
                                 ? "CUBICSPLINE"
                                 : "LINEAR"}});
      anim["channels"].push_back(
          {{"sampler", sample},
           {"target",
            {{"node", c.node},
             {"path", c.path == ChannelPath::Weights       ? "weights"
                      : c.path == ChannelPath::Translation ? "translation"
                      : c.path == ChannelPath::Rotation    ? "rotation"
                                                           : "scale"}}}});
    }
    d["animations"].push_back(anim);
  }
  d["buffers"] = J::array({{{"byteLength", w.bin.size()}}});
  auto js = d.dump();
  while (js.size() % 4)
    js.push_back(' ');
  pad(w.bin);
  B header;
  put32(header, 0x46546c67);
  put32(header, 2);
  put32(header, 28 + js.size() + w.bin.size());
  put32(header, js.size());
  put32(header, 0x4e4f534a);
  B bh;
  put32(bh, w.bin.size());
  put32(bh, 0x004e4942);
  auto temp =
      dest.parent_path() /
      (".meshyni-p38e-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  req(fs::create_directory(temp), "GLB temp collision");
  struct Cleanup {
    fs::path p;
    ~Cleanup() {
      std::error_code e;
      fs::remove(p / "data", e);
      fs::remove(p, e);
    }
  } cleanup{temp};
  std::ofstream f(temp / "data", std::ios::binary);
  f.exceptions(std::ios::failbit | std::ios::badbit);
  f.write(reinterpret_cast<const char *>(header.data()), header.size());
  f.write(js.data(), js.size());
  f.write(reinterpret_cast<const char *>(bh.data()), bh.size());
  f.write(reinterpret_cast<const char *>(w.bin.data()), w.bin.size());
  f.close();
  fs::create_hard_link(temp / "data", dest);
}
void write_glb(const AnimatedAsset &a, const fs::path &d) {
  write_impl(a, d, nullptr);
}
void write_glb(const Rig &r, const fs::path &d) { write_impl(r.asset, d, &r); }
} // namespace meshyni::character_rig
