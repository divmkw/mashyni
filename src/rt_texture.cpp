#include "meshyni/rt_scene.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(MESHYNI_HAS_PNG) && MESHYNI_HAS_PNG
#include <png.h>
#endif

namespace meshyni::rt {
namespace {
using U = std::size_t;
using Bytes = std::vector<std::uint8_t>;
namespace fs = std::filesystem;
constexpr U file_limit = 64u * 1024 * 1024;
constexpr U single_limit = 4096u * 4096;
constexpr U aggregate_limit = 16u * 1024 * 1024;
[[noreturn]] void fail(std::string msg) {
  throw std::runtime_error("texture: " + std::move(msg));
}
void need(bool ok, const std::string &msg) {
  if (!ok)
    fail(msg);
}
fs::path safe_file(const fs::path &root, const std::string &text) {
  need(!text.starts_with("embedded:"),
       "embedded glTF image must be extracted and the material reference "
       "updated first");
  need(!text.empty() && text.find(':') == std::string::npos &&
           text.find('\\') == std::string::npos,
       "expected a local relative image filename");
  for (unsigned char c : text)
    need(c >= 32 && c != 127, "invalid control character in texture filename");
  const fs::path relative(text);
  need(!relative.has_root_path(), "absolute texture path");
  for (const auto &part : relative)
    need(part != "..", "texture parent path not allowed");
  const auto file = fs::weakly_canonical(root / relative),
             inside = file.lexically_relative(root);
  need(!inside.empty() && !inside.is_absolute() && *inside.begin() != "..",
       "texture path escapes asset directory");
  need(fs::is_regular_file(file),
       "missing or nonregular image " + relative.filename().string());
  return file;
}
Bytes read_file(const fs::path &path) {
  U n = fs::file_size(path);
  need(n > 0 && n <= file_limit,
       "invalid file size or image exceeds 64 MiB input budget");
  Bytes b(n);
  std::ifstream f(path, std::ios::binary);
  need(bool(f), "cannot open image");
  f.read(reinterpret_cast<char *>(b.data()), static_cast<std::streamsize>(n));
  need(bool(f), "truncated image read");
  return b;
}
struct Image {
  int width, height;
  std::vector<F3> pixels;
};
float linear(unsigned n, unsigned maxval) {
  need(n <= maxval, "PPM sample exceeds maxval");
  const double c = static_cast<double>(n) / maxval;
  return static_cast<float>(c <= 0.04045 ? c / 12.92
                                         : std::pow((c + 0.055) / 1.055, 2.4));
}
U dimensions(U w, U h, U available) {
  need(w > 0 && h > 0 && w <= 4096 && h <= 4096 && w <= single_limit / h,
       "unsupported image dimensions (max 4096x4096)");
  need(w * h <= available, "aggregate texture pixel budget exceeded");
  return w * h;
}
bool whitespace(std::uint8_t c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' ||
         c == '\f';
}
struct PpmReader {
  const Bytes &bytes;
  U pos = 0;
  void skip() {
    while (pos < bytes.size()) {
      if (whitespace(bytes[pos]))
        ++pos;
      else if (bytes[pos] == '#') {
        while (pos < bytes.size() && bytes[pos] != '\n' && bytes[pos] != '\r')
          ++pos;
      } else
        break;
    }
  }
  std::string_view token() {
    skip();
    const auto start = pos;
    while (pos < bytes.size() && !whitespace(bytes[pos]) && bytes[pos] != '#')
      ++pos;
    need(pos > start && pos - start <= 24, "invalid PPM header/sample token");
    return {reinterpret_cast<const char *>(bytes.data() + start), pos - start};
  }
  unsigned num() {
    const auto v = token();
    unsigned n = 0;
    for (char c : v) {
      need(c >= '0' && c <= '9', "invalid unsigned PPM token");
      need(n <= (std::numeric_limits<unsigned>::max() - unsigned(c - '0')) / 10,
           "PPM number overflow");
      n = n * 10 + unsigned(c - '0');
    }
    return n;
  }
  Image parse(U available, bool data) {
    const auto channel=[&](unsigned v, unsigned maxval){need(v<=maxval,"PPM sample exceeds maxval");return data ? float(v)/float(maxval) : linear(v,maxval);};
    auto magic = token();
    need(magic == "P6" || magic == "P3", "invalid PPM magic");
    const auto w = num(), h = num(), maxval = num();
    const auto n = dimensions(w, h, available);
    need(maxval > 0 && maxval <= 65535, "invalid PPM maxval");
    Image result{static_cast<int>(w), static_cast<int>(h), {}};
    result.pixels.reserve(n);
    if (magic == "P6") {
      need(pos < bytes.size() && whitespace(bytes[pos]),
           "missing binary PPM separator");
      const auto c = bytes[pos++];
      if (c == '\r' && pos < bytes.size() && bytes[pos] == '\n')
        ++pos;
      const U stride = maxval > 255 ? 2 : 1;
      need(bytes.size() - pos == n * 3 * stride,
           "PPM raster byte length mismatch");
      auto sample = [&]() {
        unsigned v = bytes[pos++];
        if (stride == 2)
          v = (v << 8) | bytes[pos++];
        return channel(v, maxval);
      };
      for (U i = 0; i < n; ++i)
        result.pixels.push_back({sample(), sample(), sample()});
    } else {
      for (U i = 0; i < n; ++i)
        result.pixels.push_back({channel(num(), maxval), channel(num(), maxval),
                                 channel(num(), maxval)});
      skip();
      need(pos == bytes.size(), "extra PPM sample data");
    }
    return result;
  }
};
#if defined(MESHYNI_HAS_PNG) && MESHYNI_HAS_PNG
struct PngHandle {
  png_image image{};
  PngHandle() { image.version = PNG_IMAGE_VERSION; }
  ~PngHandle() { png_image_free(&image); }
};
Image png_decode(const Bytes &b, U available) {
  PngHandle p;
  auto &im = p.image;
  if (!png_image_begin_read_from_memory(&im, b.data(), b.size()))
    fail(std::string("PNG decode header: ") + im.message);
  const U n = dimensions(im.width, im.height, available);
  // The Scene stores opaque RGB only; retain color and ignore alpha. Simplified
  // libpng RGBA output has unassociated alpha and an sRGB transfer function.
  im.format = PNG_FORMAT_RGBA;
  Bytes rgba(n * 4);
  if (!png_image_finish_read(&im, nullptr, rgba.data(), 0, nullptr))
    fail(std::string("PNG decode raster: ") + im.message);
  Image result{static_cast<int>(im.width), static_cast<int>(im.height), {}};
  result.pixels.reserve(n);
  for (U i = 0; i < n; ++i)
    result.pixels.push_back({linear(rgba[4 * i], 255),
                             linear(rgba[4 * i + 1], 255),
                             linear(rgba[4 * i + 2], 255)});
  return result;
}
#endif
Image decode(const fs::path &p, U available, bool data, const Bytes& bytes) {
  if (bytes.size() >= 2 && bytes[0] == 'P' &&
      (bytes[1] == '3' || bytes[1] == '6'))
    return PpmReader{bytes}.parse(available,data);
  static constexpr std::uint8_t png[] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (bytes.size() >= 8 &&
      std::equal(std::begin(png), std::end(png), bytes.begin())) {
#if defined(MESHYNI_HAS_PNG) && MESHYNI_HAS_PNG
    need(!data,"normal maps require linear PPM P3/P6 (PNG color transforms unsupported for data)");
    return png_decode(bytes, available);
#else
    fail("PNG not enabled in this build; use PPM");
#endif
  }
  fail("unsupported image format (PPM P3/P6 or PNG): " + p.filename().string());
}
} // namespace
void populate_textures(PackedScene &existing, const Scene &scene,
                       const fs::path &asset_root) {
  need(existing.materials.size() == scene.materials.size(),
       "packed and source materials do not match");
  // Stage all updates first: malformed texture file must not mutate a valid
  // PackedScene or unexpectedly leave a material pointing to a partial atlas.
  std::vector<Texture> textures;
  std::vector<F3> pixels;
  std::vector<int> slots(scene.materials.size(), -1), normals(scene.materials.size(), -1);
  std::map<std::pair<fs::path,bool>, int> by_path;
  fs::path root;
  for(bool data : {false,true}) for (U i = 0; i < scene.materials.size(); ++i) {
    const auto &name = data ? scene.materials[i].normal_texture : scene.materials[i].base_color_texture;
    auto &slot = data ? normals[i] : slots[i];
    if (name.empty())
      continue;
    if (root.empty()) {
      root = fs::canonical(asset_root);
      need(fs::is_directory(root), "asset root must be a directory");
    }
    const auto path = safe_file(root, name);
    if (const auto it = by_path.find({path,data}); it != by_path.end()) {
      slot = it->second;
      continue;
    }
    auto image = decode(path, aggregate_limit - pixels.size(),data,read_file(path));
    slot = static_cast<int>(textures.size());
    by_path[{path,data}] = slot;
    textures.push_back(
        {image.width, image.height, static_cast<int>(pixels.size())});
    pixels.insert(pixels.end(), image.pixels.begin(), image.pixels.end());
  }
  existing.textures = std::move(textures);
  existing.pixels = std::move(pixels);
  for (U i = 0; i < slots.size(); ++i)
    { existing.materials[i].texture = slots[i]; existing.materials[i].normal_texture = normals[i]; }
}
// Private raster-session adapter. Validate every dependency using the ordinary
// loader policy each frame. Exact encoded bytes (not timestamps/checksums)
// determine atlas identity. Decode from those SAME bytes on a miss.
struct RasterTextureSnapshot {
  std::vector<Bytes> inputs;
  std::vector<bool> data;
  bool operator==(const RasterTextureSnapshot&) const = default;
};
bool prepare_raster_atlas(PackedScene& atlas, std::vector<Surface>& materials,
                          const Scene& scene, const fs::path& asset_root,
                          std::shared_ptr<const RasterTextureSnapshot>& previous) {
  need(materials.size() == scene.materials.size(), "source/packed material count mismatch");
  constexpr U snapshot_limit = 64u << 20; // fallback to bounded streaming decoder above this
  std::map<std::pair<fs::path,bool>,int> seen;
  std::vector<std::pair<fs::path,bool>> paths;
  std::vector<int> slots(materials.size(),-1), normals(materials.size(),-1);
  fs::path root;
  U total=0; bool cacheable=true;
  for(bool data:{false,true}) for(U i=0;i<materials.size();++i){
    const auto& name = data ? scene.materials[i].normal_texture : scene.materials[i].base_color_texture;
    if(name.empty()) continue;
    if(root.empty()){root=fs::canonical(asset_root);need(fs::is_directory(root),"asset root must be a directory");}
    const auto path = safe_file(root,name);
    auto [it,added]=seen.try_emplace({path,data},int(paths.size()));
    (data?normals:slots)[i]=it->second;
    if(!added)continue;
    const auto n=fs::file_size(path);
    need(n>0 && n<=file_limit,"invalid file size or image exceeds 64 MiB input budget");
    if(n>snapshot_limit-total)cacheable=false;else total+=U(n);
    paths.emplace_back(path,data);
  }
  auto fallback=[&] {
    PackedScene temporary; temporary.materials=materials;
    populate_textures(temporary,scene,asset_root);
    materials.swap(temporary.materials);atlas.textures.swap(temporary.textures);atlas.pixels.swap(temporary.pixels);
    previous.reset();return false;
  };
  if(!cacheable)return fallback();
  auto current=std::make_shared<RasterTextureSnapshot>();total=0;
  for(const auto& [path,data]:paths) {
    auto bytes=read_file(path);
    if(bytes.size()>snapshot_limit-total)return fallback(); // file grew after stat
    total+=bytes.size();current->inputs.push_back(std::move(bytes));current->data.push_back(data);
  }
  const bool hit=previous && *previous==*current;
  if(!hit){
    std::vector<Texture> descriptors;std::vector<F3> pixels;
    for(U i=0;i<paths.size();++i){
      auto image=decode(paths[i].first,aggregate_limit-pixels.size(),paths[i].second,current->inputs[i]);
      descriptors.push_back({image.width,image.height,int(pixels.size())});
      pixels.insert(pixels.end(),image.pixels.begin(),image.pixels.end());
    }
    atlas.textures.swap(descriptors);atlas.pixels.swap(pixels);previous=std::move(current);
  }
  for(U i=0;i<materials.size();++i){materials[i].texture=slots[i];materials[i].normal_texture=normals[i];}
  return hit;
}
} // namespace meshyni::rt
