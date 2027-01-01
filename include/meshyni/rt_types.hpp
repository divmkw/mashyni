#pragma once
// Plain host/device layout (no std dependencies). Keep byte-identical on CPU/GPU.
namespace meshyni::rt {
struct F2 {float x,y;};
struct F3 {float x,y,z;};
struct Triangle {F3 p[3]; F3 n[3]; F2 uv[3]; int material;};
struct BvhNode {F3 lo,hi; int left,right,first,count;}; // leaf count>0; root index zero
struct Surface {F3 base_color; float metallic,roughness; int texture; int normal_texture{-1}; float anisotropy{0.f};
  int optical_model{0}; float ior{1.4f}, tissue_thickness_mm{1.f}, tissue_transmission{0.f}, melanin{0.f}, hemoglobin{0.f};}; // -1 = no texture
struct Texture {int width,height,offset;}; // offset in F3 linear RGB pixels
struct View {
  const Triangle* triangles; const BvhNode* nodes; const Surface* materials;
  const Texture* textures; const F3* pixels;
  int triangle_count,node_count,material_count,texture_count,pixel_count;
  int ordered_clear_shadows{0}; // canonical mixed/clear scene only; binary opaque shadows stay any-hit
  const unsigned* source_ids{}; // null = legacy first-hit tie rule; otherwise packed triangle -> source ordinal
};
struct Emitter { F3 toward_light,light_color; float light_intensity,light_cone_one_minus_cos; };
constexpr int max_extra_emitters=2;
struct Params {
  F3 origin,forward,right,up;
  float tan_half_y,aspect;
  F3 toward_light,light_color; float light_intensity;
  int width,height,samples,max_bounces; unsigned seed;
  float light_cone_one_minus_cos{0.f};
  int sampling_mode{0};  // 0 legacy random; 1 opt-in stratified
  int traversal_mode{0}; // 0 legacy; 1 opt-in cached-near traversal
  int extra_count{0}; Emitter extras[max_extra_emitters]{};
};
} // namespace meshyni::rt
