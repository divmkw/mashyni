#include "meshyni/gltf.hpp"
#include "meshyni/rig.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace meshyni {
namespace {
namespace fs = std::filesystem;
using J = nlohmann::json;
using Bytes = std::vector<std::uint8_t>;
using U = std::size_t;
constexpr U byte_limit = 64u * 1024 * 1024, vertex_limit = 1500000,
            index_limit = 6000000;
[[noreturn]] void fail(const std::string &msg) {
  throw std::runtime_error("glTF: " + msg);
}
void need(bool ok, const std::string &msg) {
  if (!ok)
    fail(msg);
}
U natural(const J &n, const char *label) {
  need(n.is_number_unsigned() ||
           (n.is_number_integer() && n.get<std::int64_t>() >= 0),
       std::string("expected nonnegative integer: ") + label);
  const auto v = n.get<std::uint64_t>();
  need(v <= std::numeric_limits<U>::max(), "integer too large");
  return static_cast<U>(v);
}
U number(const J &j, const char *key, U fallback = 0) {
  return j.contains(key) ? natural(j.at(key), key) : fallback;
}
U ref(const J &j, U count, const char *key) {
  const U i = natural(j, key);
  need(i < count, std::string("invalid index for ") + key);
  return i;
}
const J &arr(const J &j, const char *key) {
  static const J empty = J::array();
  if (!j.contains(key))
    return empty;
  const auto &a = j.at(key);
  need(a.is_array(), std::string("expected array: ") + key);
  return a;
}
double scalar(const J &n) {
  need(n.is_number(), "expected numeric component");
  double d = n.get<double>();
  need(std::isfinite(d), "non-finite numeric component");
  return d;
}
double factor(const J &n) {
  const auto d = scalar(n);
  need(d >= 0 && d <= 1, "material factor outside [0,1]");
  return d;
}
template <U N>
std::array<double, N> values(const J &j, const char *key,
                             std::array<double, N> result) {
  if (j.contains(key)) {
    const auto &a = arr(j, key);
    need(a.size() == N, std::string("wrong length for ") + key);
    for (U i = 0; i < N; ++i)
      result[i] = scalar(a[i]);
  }
  return result;
}
Bytes read_file(const fs::path &path, U limit = byte_limit) {
  need(fs::is_regular_file(path),
       "expected a regular file: " + path.filename().string());
  auto n = fs::file_size(path);
  need(n <= limit, "file exceeds supported byte budget");
  std::ifstream f(path, std::ios::binary);
  need(f.good(), "cannot open " + path.filename().string());
  Bytes b(static_cast<U>(n));
  if (n)
    f.read(reinterpret_cast<char *>(b.data()), static_cast<std::streamsize>(n));
  need(bool(f), "incomplete read");
  return b;
}
fs::path local_uri(const fs::path &root, std::string_view uri) {
  std::string s;
  need(!uri.empty(), "empty resource URI");
  for (U i = 0; i < uri.size(); ++i) {
    unsigned char c = static_cast<unsigned char>(uri[i]);
    if (c == '%') {
      const auto hex = [](char v) -> int {
        if (v >= '0' && v <= '9')
          return v - '0';
        if (v >= 'A' && v <= 'F')
          return v - 'A' + 10;
        if (v >= 'a' && v <= 'f')
          return v - 'a' + 10;
        return -1;
      };
      need(i + 2 < uri.size(), "invalid URI escape");
      int a = hex(uri[i + 1]), b = hex(uri[i + 2]);
      need(a >= 0 && b >= 0, "invalid URI escape");
      c = static_cast<unsigned char>(16 * a + b);
      i += 2;
    }
    need(c >= 32 && c != 127 && c != ':' && c != '\\' && c != '?' && c != '#',
         "nonlocal or unsupported URI");
    s.push_back(static_cast<char>(c));
  }
  const fs::path rel(s);
  need(!rel.has_root_path(), "absolute URI not allowed");
  for (const auto &part : rel)
    need(part != "..", "parent resource path not allowed");
  const auto real = fs::weakly_canonical(root / rel),
             within = real.lexically_relative(root);
  need(!within.empty() && *within.begin() != ".." && !within.is_absolute(),
       "resource outside asset directory");
  return real;
}
Bytes base64(std::string_view s, U expected) {
  constexpr std::string_view alphabet =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  need(s.size() == 4 * ((expected + 2) / 3), "base64 buffer length mismatch");
  Bytes out;
  out.reserve(expected);
  for (U i = 0; i < s.size(); i += 4) {
    const auto a = alphabet.find(s[i]), b = alphabet.find(s[i + 1]);
    const bool p = s[i + 2] == '=', q = s[i + 3] == '=';
    const auto c = p ? 0 : alphabet.find(s[i + 2]),
               d = q ? 0 : alphabet.find(s[i + 3]);
    need(a < 64 && b < 64 && c < 64 && d < 64 && (!p || q) &&
             (!(p || q) || i + 4 == s.size()),
         "invalid base64 encoding");
    need((!p || (b & 15) == 0) && (!q || p || (c & 3) == 0),
         "invalid base64 padding");
    out.push_back(static_cast<std::uint8_t>((a << 2) | (b >> 4)));
    if (!p)
      out.push_back(static_cast<std::uint8_t>((b << 4) | (c >> 2)));
    if (!q)
      out.push_back(static_cast<std::uint8_t>((c << 6) | d));
  }
  need(out.size() == expected, "decoded buffer length mismatch");
  return out;
}
std::uint32_t le(const std::uint8_t *p, U n = 4) {
  std::uint32_t v = 0;
  for (U i = 0; i < n; ++i)
    v |= std::uint32_t(p[i]) << (i * 8);
  return v;
}
struct Container {
  J doc;
  Bytes bin;
  bool has_bin = false;
};
Container load(const fs::path &path) {
  const auto file = read_file(path);
  U start = 0, len = file.size();
  Container c;
  if (file.size() >= 4 && le(file.data()) == 0x46546c67u) {
    need(file.size() >= 20 && le(file.data() + 4) == 2 &&
             le(file.data() + 8) == file.size(),
         "invalid GLB version or length");
    U pos = 12, ct = 0;
    while (pos < file.size()) {
      need(file.size() - pos >= 8, "truncated GLB chunk header");
      const U n = le(file.data() + pos);
      const auto kind = le(file.data() + pos + 4);
      pos += 8;
      need(n % 4 == 0 && n <= file.size() - pos, "invalid GLB chunk length");
      if (ct == 0) {
        need(kind == 0x4e4f534au && n > 0, "GLB first chunk must be JSON");
        start = pos;
        len = n;
      } else if (kind == 0x004e4942u) {
        need(ct == 1, "misplaced GLB BIN chunk");
        c.bin.assign(file.begin() + pos, file.begin() + pos + n);
        c.has_bin = true;
      } else
        need(kind != 0x4e4f534au, "duplicate GLB JSON chunk");
      pos += n;
      ++ct;
    }
  } else
    need(path.extension() != ".glb", "missing GLB header");
  need(len > 0 && len <= 16u * 1024 * 1024,
       "JSON exceeds 16 MiB limit or is empty");
  const auto begin = file.begin() + start, end = begin + len;
  need(std::find(begin, end, std::uint8_t{0}) == end, "NUL in JSON chunk");
  std::array<std::unordered_set<std::string>, 98> object_keys;
  c.doc = J::parse(begin, end, [&](int depth, J::parse_event_t event, J &v) {
    need(depth >= 0 && depth <= 96, "JSON nesting exceeds 96");
    if (event == J::parse_event_t::object_start)
      object_keys[depth + 1].clear();
    if (event == J::parse_event_t::key)
      need(object_keys[depth].insert(v.get<std::string>()).second,
           "duplicate JSON key");
    return true;
  });
  need(c.doc.is_object(), "expected JSON object");
  return c;
}
struct View {
  U buffer, offset, length, stride;
};
struct Access {
  U view, offset, count, component, comps, width, stride;
  bool normalized;
};
struct Data {
  std::vector<Bytes> buffers;
  std::vector<View> views;
  std::vector<Access> access;
  Data(const Container &c, const fs::path &root, bool animated = false) {
    U total = 0;
    for (const auto &b : arr(c.doc, "buffers")) {
      const U n = natural(b.at("byteLength"), "buffer.byteLength");
      need(n > 0 && n <= byte_limit - total, "buffer budget exceeded");
      total += n;
      Bytes bytes;
      if (!b.contains("uri")) {
        need(buffers.empty() && c.has_bin && c.bin.size() >= n &&
                 c.bin.size() - n <= 3,
             "missing or mismatched GLB BIN");
        need(std::all_of(c.bin.begin() + n, c.bin.end(),
                         [](auto ch) { return ch == 0; }),
             "nonzero GLB BIN padding");
        bytes.assign(c.bin.begin(), c.bin.begin() + n);
      } else {
        const auto uri = b.at("uri").get<std::string>();
        if (uri.starts_with("data:")) {
          auto comma = uri.find(',');
          need(comma != std::string::npos, "invalid data URI");
          auto prefix = uri.substr(0, comma);
          need(prefix == "data:application/octet-stream;base64" ||
                   prefix == "data:application/gltf-buffer;base64",
               "unsupported buffer data URI");
          bytes = base64(std::string_view(uri).substr(comma + 1), n);
        } else {
          bytes = read_file(local_uri(root, uri), byte_limit - total + n);
          need(bytes.size() >= n, "external buffer byteLength mismatch");
          bytes.resize(n);
        }
      }
      buffers.push_back(std::move(bytes));
    }
    if (c.has_bin)
      need(!buffers.empty() && !c.doc["buffers"][0].contains("uri"),
           "unreferenced GLB BIN chunk");
    for (const auto &v : arr(c.doc, "bufferViews")) {
      const U bi = ref(v.at("buffer"), buffers.size(), "buffer"),
              off = number(v, "byteOffset"),
              n = natural(v.at("byteLength"), "view.byteLength"),
              stride = number(v, "byteStride");
      need(n > 0 && off <= buffers[bi].size() && n <= buffers[bi].size() - off,
           "bufferView outside buffer");
      need(!v.contains("byteStride") ||
               (stride >= 4 && stride <= 252 && stride % 4 == 0),
           "unsupported byteStride");
      views.push_back({bi, off, n, stride});
    }
    for (const auto &a : arr(c.doc, "accessors")) {
      need(!a.contains("sparse") && a.contains("bufferView"),
           "sparse or implicit-zero accessors not supported");
      const U vi = ref(a.at("bufferView"), views.size(), "bufferView"),
              off = number(a, "byteOffset"),
              ct = natural(a.at("componentType"), "componentType"),
              n = natural(a.at("count"), "accessor.count");
      const auto typ = a.at("type").get<std::string>();
      const U nc = typ == "SCALAR"                             ? 1
                   : typ == "VEC2"                             ? 2
                   : typ == "VEC3"                             ? 3
                   : typ == "VEC4"                             ? 4
                   : (animated && typ == "MAT4" && ct == 5126) ? 16
                                                               : 0;
      const U w = (ct == 5120 || ct == 5121)   ? 1
                  : (ct == 5122 || ct == 5123) ? 2
                  : (ct == 5125 || ct == 5126) ? 4
                                               : 0;
      need(nc && w, "unsupported accessor element type");
      const auto &v = views[vi];
      const U packed = nc * w, step = v.stride ? v.stride : packed;
      need(n > 0 && n <= index_limit && off <= v.length && off % w == 0 &&
               (v.offset + off) % w == 0 && step >= packed,
           "invalid accessor count/alignment/stride");
      need(packed <= v.length - off &&
               n - 1 <= (v.length - off - packed) / step,
           "accessor outside bufferView");
      bool norm = a.value("normalized", false);
      need(!norm || (ct >= 5120 && ct <= 5123),
           "invalid normalized component type");
      access.push_back({vi, off, n, ct, nc, w, step, norm});
    }
  }
  const Access &get(const J &i) const {
    return access[ref(i, access.size(), "accessor")];
  }
  double at(const Access &a, U i, U k) const {
    const auto &v = views[a.view];
    const auto raw = le(buffers[v.buffer].data() + v.offset + a.offset +
                            i * a.stride + k * a.width,
                        a.width);
    if (a.component == 5126) {
      double x = std::bit_cast<float>(raw);
      need(std::isfinite(x), "non-finite vertex component");
      return x;
    }
    if (a.component == 5120 || a.component == 5122) {
      const int sign = 1 << (8 * a.width - 1);
      const int value = int(raw) >= sign ? int(raw) - 2 * sign : int(raw);
      return a.normalized ? std::max(-1.0, double(value) / (sign - 1)) : value;
    }
    return a.normalized ? double(raw) / (a.width == 1 ? 255. : 65535.)
                        : double(raw);
  }
  void attr(const Access &a, U n, U nc, bool uv = false) const {
    need(a.count == n && a.comps == nc &&
             ((a.component == 5126 && !a.normalized) ||
              (uv && a.normalized &&
               (a.component == 5121 || a.component == 5123))),
         "unsupported vertex attribute layout");
    need(a.offset % 4 == 0 && (a.count == 1 || a.stride % 4 == 0),
         "unaligned vertex attribute");
  }
};
Mat4 local_matrix(const J &n) {
  Mat4 m;
  if (n.contains("matrix")) {
    need(!n.contains("translation") && !n.contains("rotation") &&
             !n.contains("scale"),
         "matrix cannot coexist with TRS");
    m.m = values<16>(n, "matrix", m.m);
    need(m.m[3] == 0 && m.m[7] == 0 && m.m[11] == 0 && m.m[15] == 1,
         "expected affine node matrix");
    return m;
  }
  const auto t = values<3>(n, "translation", {0, 0, 0}),
             s = values<3>(n, "scale", {1, 1, 1});
  auto q = values<4>(n, "rotation", {0, 0, 0, 1});
  const double qn =
      std::sqrt(std::inner_product(q.begin(), q.end(), q.begin(), 0.0));
  need(std::abs(qn - 1) < 1e-3, "rotation quaternion must have unit length");
  for (auto &x : q)
    x /= qn;
  const auto [x, y, z, w] = q;
  m.m = {s[0] * (1 - 2 * (y * y + z * z)),
         s[0] * 2 * (x * y + w * z),
         s[0] * 2 * (x * z - w * y),
         0,
         s[1] * 2 * (x * y - w * z),
         s[1] * (1 - 2 * (x * x + z * z)),
         s[1] * 2 * (y * z + w * x),
         0,
         s[2] * 2 * (x * z + w * y),
         s[2] * 2 * (y * z - w * x),
         s[2] * (1 - 2 * (x * x + y * y)),
         0,
         t[0],
         t[1],
         t[2],
         1};
  return m;
}
Material mat_default() {
  Material m;
  m.name = "default";
  m.base_color = {1, 1, 1};
  m.metallic = 1;
  m.roughness = 1;
  return m;
}
void read_materials(Scene &s, const J &j, const fs::path &root,
                    const Data &data) {
  for (const auto &a : arr(j, "materials")) {
    need(a.is_object(), "bad material");
    auto m = mat_default();
    m.name = a.value("name", "material");
    need(a.value("alphaMode", std::string("OPAQUE")) == "OPAQUE",
         "alpha blending/masking not supported");
    need(!a.contains("normalTexture") && !a.contains("emissiveTexture") &&
             !a.contains("occlusionTexture"),
         "normal/emissive/occlusion textures not supported");
    need(values<3>(a, "emissiveFactor", {0, 0, 0}) ==
             std::array<double, 3>{0, 0, 0},
         "emissive materials not supported");
    if (a.contains("pbrMetallicRoughness")) {
      const auto &p = a.at("pbrMetallicRoughness");
      need(p.is_object(), "bad PBR material");
      auto rgb = values<4>(p, "baseColorFactor", {1, 1, 1, 1});
      for (auto x : rgb)
        need(x >= 0 && x <= 1, "base color outside [0,1]");
      m.base_color = {rgb[0], rgb[1], rgb[2]};
      if (p.contains("metallicFactor"))
        m.metallic = factor(p.at("metallicFactor"));
      if (p.contains("roughnessFactor"))
        m.roughness = factor(p.at("roughnessFactor"));
      need(!p.contains("metallicRoughnessTexture"),
           "metallic-roughness texture not supported");
      if (p.contains("baseColorTexture")) {
        const auto &info = p.at("baseColorTexture");
        need(number(info, "texCoord") == 0, "only TEXCOORD_0 supported");
        const auto &ts = arr(j, "textures");
        const auto &tex = ts[ref(info.at("index"), ts.size(), "texture")];
        const auto &ims = arr(j, "images");
        U im = ref(tex.at("source"), ims.size(), "image");
        const auto &image = ims[im];
        need(image.contains("uri") != image.contains("bufferView"),
             "image must specify either URI or bufferView");
        if (image.contains("uri")) {
          auto uri = image.at("uri").get<std::string>();
          if (uri.starts_with("data:image/"))
            m.base_color_texture = "embedded:image:" + std::to_string(im);
          else
            m.base_color_texture =
                local_uri(root, uri).lexically_relative(root).generic_string();
        } else {
          U vi = ref(image.at("bufferView"), data.views.size(),
                     "image bufferView");
          need(image.contains("mimeType"), "image missing mimeType");
          m.base_color_texture = "embedded:bufferView:" + std::to_string(vi);
        }
      }
    }
    s.materials.push_back(std::move(m));
  }
}
using MeshMap = std::vector<std::vector<U>>;
// When NORMAL is missing, flat shading expands indices into split vertices.
// Retain the exact source mapping so morph deltas and skin influences expand
// identically.
using FlatMap = std::vector<std::vector<std::uint32_t>>;
MeshMap read_meshes(Scene &scene, const J &j, const Data &d,
                    FlatMap *flatmap = nullptr) {
  MeshMap map;
  U vtotal = 0, itotal = 0, default_id = scene.materials.size();
  for (const auto &source : arr(j, "meshes")) {
    need(flatmap || !source.contains("weights"), "morph weights not supported");
    const auto &ps = arr(source, "primitives");
    need(!ps.empty(), "empty mesh");
    map.emplace_back();
    for (const auto &p : ps) {
      need(number(p, "mode", 4) == 4 && (flatmap || !p.contains("targets")),
           "only static triangle primitives supported");
      Mesh mesh;
      mesh.name = source.value("name", "mesh");
      if (ps.size() > 1)
        mesh.name += "/" + std::to_string(map.back().size());
      if (p.contains("material"))
        mesh.material = ref(p.at("material"), default_id, "material");
      else {
        mesh.material = default_id;
        if (scene.materials.size() == default_id)
          scene.materials.push_back(mat_default());
      }
      const auto &at = p.at("attributes");
      need(at.is_object(), "invalid primitive attributes");
      for (auto it = at.begin(); it != at.end(); ++it)
        need(it.key() == "POSITION" || it.key() == "NORMAL" ||
                 it.key() == "TEXCOORD_0" || it.key() == "TANGENT" ||
                 (flatmap &&
                  (it.key() == "JOINTS_0" || it.key() == "WEIGHTS_0")),
             "unsupported vertex attribute: " + it.key());
      const auto &pos = d.get(at.at("POSITION"));
      d.attr(pos, pos.count, 3);
      need(pos.count <= vertex_limit - vtotal, "vertex budget exceeded");
      const auto *norm =
          at.contains("NORMAL") ? &d.get(at.at("NORMAL")) : nullptr;
      const auto *uv =
          at.contains("TEXCOORD_0") ? &d.get(at.at("TEXCOORD_0")) : nullptr;
      const auto *tangent =
          at.contains("TANGENT") ? &d.get(at.at("TANGENT")) : nullptr;
      if (norm)
        d.attr(*norm, pos.count, 3);
      if (uv)
        d.attr(*uv, pos.count, 2, true);
      if (tangent) {
        d.attr(*tangent, pos.count, 4);
        need(norm != nullptr, "tangents require provided normals");
      }
      mesh.vertices.reserve(pos.count);
      const auto inf = std::numeric_limits<double>::infinity();
      std::array<double, 3> actual_min{inf, inf, inf},
          actual_max{-inf, -inf, -inf};
      for (U i = 0; i < pos.count; ++i) {
        Vertex v;
        v.position = {d.at(pos, i, 0), d.at(pos, i, 1), d.at(pos, i, 2)};
        const std::array<double, 3> point{v.position.x, v.position.y,
                                          v.position.z};
        for (U k = 0; k < 3; ++k) {
          actual_min[k] = std::min(actual_min[k], point[k]);
          actual_max[k] = std::max(actual_max[k], point[k]);
        }
        if (norm)
          v.normal = {d.at(*norm, i, 0), d.at(*norm, i, 1), d.at(*norm, i, 2)};
        if (uv)
          v.uv = {d.at(*uv, i, 0), d.at(*uv, i, 1)};
        if (tangent) {
          const auto w = d.at(*tangent, i, 3);
          need(w == 1 || w == -1, "invalid tangent handedness");
          v.tangent = Vec4{d.at(*tangent, i, 0), d.at(*tangent, i, 1),
                           d.at(*tangent, i, 2), w};
        }
        mesh.vertices.push_back(v);
      }
      const auto &pos_meta =
          j.at("accessors").at(natural(at.at("POSITION"), "POSITION"));
      for (const auto &field : {"min", "max"})
        if (pos_meta.contains(field)) {
          const auto stated = values<3>(pos_meta, field, {});
          const auto &actual =
              std::string_view(field) == "min" ? actual_min : actual_max;
          for (U k = 0; k < 3; ++k) {
            const auto scale = std::max(1.0, std::abs(actual[k]));
            need(std::abs(stated[k] - actual[k]) <= 1e-6 * scale,
                 "POSITION bounds disagree with buffer");
          }
        }
      if (p.contains("indices")) {
        const auto &a = d.get(p.at("indices"));
        need(a.comps == 1 &&
                 (a.component == 5121 || a.component == 5123 ||
                  a.component == 5125) &&
                 !a.normalized && !d.views[a.view].stride,
             "invalid indices accessor");
        need(a.count <= index_limit - itotal, "index budget exceeded");
        mesh.indices.reserve(a.count);
        for (U i = 0; i < a.count; ++i) {
          const auto id = static_cast<std::uint32_t>(d.at(a, i, 0));
          need(id < pos.count, "index outside primitive vertices");
          mesh.indices.push_back(id);
        }
      } else {
        need(pos.count <= index_limit - itotal, "index budget exceeded");
        mesh.indices.resize(pos.count);
        std::iota(mesh.indices.begin(), mesh.indices.end(), 0u);
      }
      need(mesh.indices.size() % 3 == 0, "incomplete triangle");
      itotal += mesh.indices.size();
      if (flatmap) {
        flatmap->emplace_back();
        if (!norm)
          flatmap->back() = mesh.indices;
      }
      if (!norm) {
        // Preserve flat shading at shared edges, per glTF's missing-NORMAL
        // rule.
        need(mesh.indices.size() <= vertex_limit - vtotal,
             "flat normals exceed vertex budget");
        std::vector<Vertex> flat;
        flat.reserve(mesh.indices.size());
        for (U i = 0; i < mesh.indices.size(); i += 3) {
          auto a = mesh.vertices[mesh.indices[i]],
               b = mesh.vertices[mesh.indices[i + 1]],
               c = mesh.vertices[mesh.indices[i + 2]];
          auto nn = cross(b.position - a.position, c.position - a.position);
          auto len = std::hypot(nn.x, nn.y, nn.z);
          a.normal = b.normal = c.normal =
              len > 0 ? nn * (1 / len) : Vec3{0, 0, 1};
          flat.insert(flat.end(), {a, b, c});
        }
        mesh.vertices = std::move(flat);
        std::iota(mesh.indices.begin(), mesh.indices.end(), 0u);
      }
      vtotal += mesh.vertices.size();
      map.back().push_back(scene.meshes.size());
      scene.meshes.push_back(std::move(mesh));
    }
  }
  return map;
}
void read_nodes(Scene &scene, const J &j, const MeshMap &map,
                std::vector<int> *remap = nullptr) {
  const auto &ns = arr(j, "nodes");
  need(ns.size() <= 100000, "node budget exceeded");
  if (remap)
    remap->assign(ns.size(), -1);
  std::vector<int> parent(ns.size(), -1);
  std::vector<std::vector<U>> children(ns.size());
  U primitive_refs_left = 1000000;
  std::vector<Node> nodes;
  nodes.reserve(ns.size());
  for (U i = 0; i < ns.size(); ++i) {
    const auto &n = ns[i];
    need(n.is_object() &&
             (remap || (!n.contains("skin") && !n.contains("weights"))) &&
             !n.contains("camera"),
         "invalid node or unsupported skin/weights/camera");
    Node node;
    node.name = n.value("name", "node");
    node.local = local_matrix(n);
    if (n.contains("mesh")) {
      const auto &ids = map[ref(n.at("mesh"), map.size(), "node mesh")];
      need(ids.size() <= primitive_refs_left,
           "node mesh-reference budget exceeded");
      primitive_refs_left -= ids.size();
      node.meshes = ids;
    }
    for (const auto &child : arr(n, "children")) {
      U k = ref(child, ns.size(), "child node");
      need(parent[k] < 0, "duplicate child or multiple parents");
      parent[k] = static_cast<int>(i);
      children[i].push_back(k);
    }
    nodes.push_back(std::move(node));
  }
  std::vector<U> stack, roots;
  for (U i = 0; i < ns.size(); ++i)
    if (parent[i] < 0)
      roots.push_back(i);
  stack = roots;
  U reached = 0;
  while (!stack.empty()) {
    const auto i = stack.back();
    stack.pop_back();
    ++reached;
    stack.insert(stack.end(), children[i].begin(), children[i].end());
  }
  need(reached == ns.size(), "node cycle");
  const auto &ss = arr(j, "scenes");
  if (!ss.empty()) {
    U select = j.contains("scene")
                   ? ref(j.at("scene"), ss.size(), "default scene")
                   : 0;
    std::vector<int> seen(ns.size(), -1);
    for (U k = 0; k < ss.size(); ++k) {
      need(ss[k].is_object(), "invalid scene");
      if (k == select)
        roots.clear();
      for (const auto &v : arr(ss[k], "nodes")) {
        const auto i = ref(v, ns.size(), "scene root");
        need(parent[i] < 0 && seen[i] != static_cast<int>(k),
             "non-root or duplicate scene node");
        seen[i] = static_cast<int>(k);
        if (k == select)
          roots.push_back(i);
      }
    }
  } else
    need(!j.contains("scene"), "default scene index without scenes");
  // Pre-order without C++ recursion. Only nodes instantiated by the selected
  // scene.
  std::vector<std::pair<U, int>> pending;
  for (auto i = roots.rbegin(); i != roots.rend(); ++i)
    pending.emplace_back(*i, -1);
  while (!pending.empty()) {
    auto [i, p] = pending.back();
    pending.pop_back();
    auto dest = static_cast<int>(scene.nodes.size());
    if (remap)
      (*remap)[i] = dest;
    nodes[i].parent = p;
    scene.nodes.push_back(std::move(nodes[i]));
    for (auto it = children[i].rbegin(); it != children[i].rend(); ++it)
      pending.emplace_back(*it, dest);
  }
}
// Bound *expanded* rig data too: a tiny file can instance a shared skin many
// times, reuse accessors for many morphs, or reuse a sampler for many channels.
struct RigBudget {
  U left = 128u * 1024 * 1024;
  template <class T> void take(U count) {
    need(count <= left / sizeof(T),
         "expanded rig exceeds 128 MiB import budget");
    left -= count * sizeof(T);
  }
};
std::vector<double> weight_list(const J &j, U n) {
  need(n <= 256, "more than 256 morph targets per primitive");
  std::vector<double> w(n);
  if (j.contains("weights")) {
    const auto &ww = arr(j, "weights");
    need(ww.size() == n && n, "morph weight count disagrees with targets");
    for (U k = 0; k < n; ++k)
      w[k] = scalar(ww[k]);
  }
  return w;
}
void read_animation_data(AnimatedAsset &asset, const J &j, const Data &d,
                         const MeshMap &map, const FlatMap &flats,
                         const std::vector<int> &remap) {
  RigBudget budget;
  const auto node_ref = [&](const J &id) -> U {
    int n = remap[ref(id, remap.size(), "rig node")];
    need(n >= 0, "skin or animation references node outside selected scene");
    return static_cast<U>(n);
  };
  const auto &nodes = arr(j, "nodes"), &meshes = arr(j, "meshes");
  asset.rest_trs.resize(asset.scene.nodes.size());
  asset.node_morph_weights.resize(asset.scene.nodes.size());
  // In preorder every subtree occupies [root, end). Build ranges once for
  // constant-time skin.skeleton checks, even with thousands of skins.
  std::vector<U> subtree_end(asset.scene.nodes.size());
  std::iota(subtree_end.begin(), subtree_end.end(), U{1});
  for (U i = subtree_end.size(); i-- > 0;) {
    const int parent = asset.scene.nodes[i].parent;
    if (parent >= 0)
      subtree_end[parent] = std::max(subtree_end[parent], subtree_end[i]);
  }
  const auto &skin_list = arr(j, "skins");
  need(skin_list.size() <= 4096, "skin budget exceeded");
  for (const auto &src : skin_list) {
    Skin skin;
    skin.name = src.value("name", std::string("skin_") +
                                      std::to_string(asset.skins.size()));
    const auto &js = arr(src, "joints");
    need(!js.empty() && js.size() <= 4096, "invalid skin joint count");
    budget.take<Mat4>(js.size());
    budget.take<U>(js.size());
    std::unordered_set<U> unique;
    for (const auto &v : js) {
      U id = node_ref(v);
      need(unique.insert(id).second, "duplicate joint in skin");
      skin.joints.push_back(id);
    }
    if (src.contains("skeleton")) {
      const U skeleton = node_ref(src.at("skeleton"));
      for (U joint : skin.joints)
        need(joint >= skeleton && joint < subtree_end[skeleton],
             "skin.skeleton is not an ancestor of every joint");
    }
    skin.inverse_bind.resize(
        js.size()); // omitted inverse binds default to identity
    if (src.contains("inverseBindMatrices")) {
      const auto &a = d.get(src.at("inverseBindMatrices"));
      need(a.comps == 16 && a.component == 5126 && a.count >= js.size() &&
               !d.views[a.view].stride,
           "invalid inverse bind MAT4 accessor");
      for (U i = 0; i < js.size(); ++i)
        for (U k = 0; k < 16; ++k)
          skin.inverse_bind[i].m[k] = d.at(a, i, k);
    }
    asset.skins.push_back(std::move(skin));
  }
  // Map primitive indices to their source vertex accessors. Instances can have
  // different skins while sharing the exact same underlying glTF geometry.
  struct AttrPair {
    const Access *joints = nullptr, *weights = nullptr;
  };
  std::vector<AttrPair> attrs(asset.scene.meshes.size());
  std::vector<std::vector<double>> mesh_defaults(meshes.size());
  for (U m = 0; m < meshes.size(); ++m) {
    const auto &src = meshes[m], &ps = arr(src, "primitives");
    U n_targets = arr(ps.at(0), "targets").size();
    mesh_defaults[m] = weight_list(src, n_targets);
    for (U pi = 0; pi < ps.size(); ++pi) {
      const auto &p = ps[pi], &at = p.at("attributes"), &ts = arr(p, "targets");
      const U mi = map[m][pi], ct = asset.scene.meshes[mi].vertices.size();
      const U source_ct = d.get(at.at("POSITION")).count;
      need(ts.size() == n_targets, "primitive morph target counts disagree");
      need(at.contains("JOINTS_0") == at.contains("WEIGHTS_0"),
           "JOINTS_0/WEIGHTS_0 must be paired");
      if (at.contains("JOINTS_0")) {
        const auto &ja = d.get(at.at("JOINTS_0")),
                   &wa = d.get(at.at("WEIGHTS_0"));
        need((ja.component == 5121 || ja.component == 5123) && !ja.normalized &&
                 ja.comps == 4 && ja.count == source_ct && ja.offset % 4 == 0,
             "invalid JOINTS_0 accessor (expected unsigned VEC4)");
        d.attr(wa, source_ct, 4, true);
        attrs[mi] = {&ja, &wa};
      }
      if (!n_targets)
        continue;
      budget.take<MorphTarget>(n_targets);
      budget.take<double>(n_targets);
      MeshMorph mm;
      mm.mesh = mi;
      mm.default_weights = mesh_defaults[m];
      for (const auto &t : ts) {
        need(t.is_object() && !t.empty(), "empty morph target");
        MorphTarget out;
        for (auto it = t.begin(); it != t.end(); ++it) {
          const bool pos = (it.key() == "POSITION");
          need(pos || it.key() == "NORMAL",
               "unsupported morph target: " + it.key());
          need(pos || at.contains("NORMAL"),
               "normal morph requires base NORMAL");
          const auto &delta = d.get(it.value());
          d.attr(delta, source_ct, 3);
          auto &dst = pos ? out.positions : out.normals;
          budget.take<Vec3>(ct);
          dst.reserve(ct);
          for (U v = 0; v < ct; ++v) {
            U idx = flats[mi].empty() ? v : flats[mi][v];
            dst.push_back({d.at(delta, idx, 0), d.at(delta, idx, 1),
                           d.at(delta, idx, 2)});
          }
        }
        mm.targets.push_back(std::move(out));
      }
      asset.morphs.push_back(std::move(mm));
    }
  }
  for (U src = 0; src < nodes.size(); ++src) {
    if (remap[src] < 0)
      continue;
    const auto &n = nodes[src];
    U id = static_cast<U>(remap[src]);
    Transform &tr = asset.rest_trs[id];
    if (n.contains("matrix"))
      tr = decompose_trs(asset.scene.nodes[id].local);
    else {
      const auto t = values<3>(n, "translation", {}),
                 sc = values<3>(n, "scale", {1, 1, 1});
      const auto q = values<4>(n, "rotation", {0, 0, 0, 1});
      tr.translation = {t[0], t[1], t[2]};
      tr.scale = {sc[0], sc[1], sc[2]};
      tr.rotation = quat_normalized({q[0], q[1], q[2], q[3]});
    }
    if (!n.contains("mesh")) {
      need(!n.contains("skin") && !n.contains("weights"),
           "skin or morph weights without mesh");
      continue;
    }
    U m = ref(n.at("mesh"), map.size(), "mesh");
    budget.take<double>(mesh_defaults[m].size());
    asset.node_morph_weights[id] = n.contains("weights")
                                       ? weight_list(n, mesh_defaults[m].size())
                                       : mesh_defaults[m];
    if (!n.contains("skin"))
      continue;
    U sk = ref(n.at("skin"), asset.skins.size(), "skin");
    for (U mi : map[m]) {
      auto [ja, wa] = attrs[mi];
      need(ja && wa, "skinned mesh primitive missing joint attributes");
      auto ct = asset.scene.meshes[mi].vertices.size();
      budget.take<Influence>(ct);
      SkinBinding b;
      b.node = id;
      b.mesh = mi;
      b.skin = sk;
      b.vertices.resize(ct);
      for (U v = 0; v < ct; ++v) {
        U idx = flats[mi].empty() ? v : flats[mi][v];
        double sum = 0;
        for (U k = 0; k < 4; ++k) {
          auto joint = static_cast<std::uint32_t>(d.at(*ja, idx, k));
          need(joint < asset.skins[sk].joints.size(),
               "skin-local JOINTS_0 index out of range");
          double w = d.at(*wa, idx, k);
          need(w >= 0 && w <= 1, "invalid skin weight");
          b.vertices[v].joints[k] = joint;
          b.vertices[v].weights[k] = w;
          sum += w;
        }
        // glTF quantization may introduce small rounding differences. Do not
        // invent missing influences or accept arbitrary unnormalised weights.
        double tolerance =
            wa->normalized ? (2.01 / (wa->width == 1 ? 255. : 65535.)) : 1e-3;
        need(std::abs(sum - 1) <= tolerance, "skin weights do not sum to one");
        for (auto &w : b.vertices[v].weights)
          w /= sum;
      }
      asset.bindings.push_back(std::move(b));
    }
  }
  const auto &animations = arr(j, "animations");
  need(animations.size() <= 4096, "animation count exceeds budget");
  for (const auto &an : animations) {
    Clip clip;
    clip.name = an.value("name", std::string("clip_") +
                                     std::to_string(asset.clips.size()));
    const auto &samplers = arr(an, "samplers"), &channels = arr(an, "channels");
    need(!samplers.empty() && !channels.empty(), "empty animation");
    budget.take<AnimChannel>(channels.size());
    std::unordered_set<U> unique;
    for (const auto &ch : channels) {
      const auto &target = ch.at("target"),
                 &sm = samplers[ref(ch.at("sampler"), samplers.size(),
                                    "animation sampler")];
      AnimChannel c;
      c.node = node_ref(target.at("node"));
      const auto p = target.at("path").get<std::string>();
      if (p == "translation")
        c.path = ChannelPath::Translation;
      else if (p == "scale")
        c.path = ChannelPath::Scale;
      else if (p == "rotation")
        c.path = ChannelPath::Rotation;
      else if (p == "weights")
        c.path = ChannelPath::Weights;
      else
        fail("unsupported animation path: " + p);
      need(!nodes[natural(target.at("node"), "node")].contains("matrix") ||
               c.path == ChannelPath::Weights,
           "TRS animation cannot target matrix node");
      need(unique.insert(c.node * 4 + static_cast<U>(c.path)).second,
           "duplicate animation target");
      c.components = c.path == ChannelPath::Weights
                         ? asset.node_morph_weights[c.node].size()
                         : (p == "rotation" ? 4 : 3);
      need(c.components > 0, "weights animation targets a node without morphs");
      std::string ip = sm.value("interpolation", std::string("LINEAR"));
      if (ip == "STEP")
        c.interpolation = Interpolation::Step;
      else if (ip == "LINEAR")
        c.interpolation = Interpolation::Linear;
      else if (ip == "CUBICSPLINE")
        c.interpolation = Interpolation::CubicSpline;
      else
        fail("unsupported sampler interpolation: " + ip);
      const auto &in = d.get(sm.at("input")), &out = d.get(sm.at("output"));
      need(in.comps == 1 && in.component == 5126 && !d.views[in.view].stride &&
               !d.views[out.view].stride,
           "invalid animation accessor layout");
      U count =
          in.count * (c.interpolation == Interpolation::CubicSpline ? 3 : 1);
      bool weights = c.path == ChannelPath::Weights;
      need(out.comps == (weights ? 1 : c.components) &&
               out.count == (weights ? count * c.components : count),
           "animation sampler output length or element type mismatch");
      need(
          out.component == 5126 ||
              ((weights || p == "rotation") && out.normalized &&
               (out.component == 5120 || out.component == 5122 ||
                (weights && (out.component == 5121 || out.component == 5123)))),
          "unsupported animation component type");
      budget.take<double>(in.count);
      budget.take<double>(out.count * out.comps);
      c.times.reserve(in.count);
      c.values.reserve(out.count * out.comps);
      for (U i = 0; i < in.count; ++i) {
        auto time = d.at(in, i, 0);
        need(time >= 0 && (!i || time > c.times.back()),
             "invalid animation timestamps");
        c.times.push_back(time);
      }
      for (U i = 0; i < out.count; ++i)
        for (U k = 0; k < out.comps; ++k)
          c.values.push_back(d.at(out, i, k));
      clip.duration = std::max(clip.duration, c.times.back());
      clip.channels.push_back(std::move(c));
    }
    asset.clips.push_back(std::move(clip));
  }
}

} // namespace
Scene import_gltf(const fs::path &path) {
  try {
    auto c = load(path);
    const auto &j = c.doc;
    const auto &asset = j.at("asset");
    need(asset.at("version") == "2.0" &&
             (!asset.contains("minVersion") || asset.at("minVersion") == "2.0"),
         "unsupported glTF version");
    for (const auto &ext : arr(j, "extensionsRequired"))
      fail("unsupported required extension: " + ext.get<std::string>());
    need(arr(j, "skins").empty() && arr(j, "animations").empty(),
         "skins and animation not supported");
    const auto root = fs::canonical(path).parent_path();
    Data data(c, root);
    Scene scene;
    read_materials(scene, j, root, data);
    const auto map = read_meshes(scene, j, data);
    read_nodes(scene, j, map);
    validate_scene(scene);
    return scene;
  } catch (const J::exception &e) {
    fail(std::string("malformed JSON member: ") + e.what());
  }
}

AnimatedAsset import_animated_gltf(const fs::path &path) {
  try {
    auto c = load(path);
    const auto &j = c.doc;
    const auto &meta = j.at("asset");
    need(meta.at("version") == "2.0" &&
             (!meta.contains("minVersion") || meta.at("minVersion") == "2.0"),
         "unsupported glTF version");
    for (const auto field : {"extensionsRequired", "extensionsUsed"})
      for (const auto &ext : arr(j, field))
        fail("unsupported extension: " + ext.get<std::string>());
    need(arr(j, "cameras").empty(), "cameras not supported in animated import");
    const auto root = fs::canonical(path).parent_path();
    Data d(c, root, true);
    AnimatedAsset asset;
    FlatMap flat;
    std::vector<int> remap;
    read_materials(asset.scene, j, root, d);
    auto map = read_meshes(asset.scene, j, d, &flat);
    read_nodes(asset.scene, j, map, &remap);
    validate_scene(asset.scene);
    read_animation_data(asset, j, d, map, flat, remap);
    validate_asset(asset);
    return asset;
  } catch (const J::exception &e) {
    fail(std::string("malformed JSON member: ") + e.what());
  }
}
} // namespace meshyni
