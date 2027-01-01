#pragma once
#include "meshyni/character_anatomy.hpp"
#include "meshyni/face_groom.hpp"
#include <array>
#include <cstdint>
namespace meshyni::character_groom {
struct CharacterSurfaceAnchor {
  std::uint32_t triangle{};
  std::array<float, 3> barycentric{1, 0, 0};
};
struct AttachmentVertex {
  CharacterSurfaceAnchor anchor;
  Vec3 local_m{};
};
Vec3 character_anchor_point(const Mesh &, const CharacterSurfaceAnchor &);
Vec3 character_attachment_point(const Mesh &, const CharacterSurfaceAnchor &,
                                Vec3 local_m);
struct Strand {
  CharacterSurfaceAnchor anchor;
  std::vector<face_groom::Span> local_spans;
  double radius_m{};
};
struct AttachedMesh {
  Mesh rest;
  std::vector<AttachmentVertex> binding;
};
struct Design {
  std::uint64_t topology_key{};
  std::array<std::vector<Strand>, 3> fibers; // scalp, brows, lashes
  AttachedMesh garment, eyewear;
  std::vector<std::pair<std::size_t, std::string>>
      eyewear_parts; // exclusive triangle end and authoring group
  std::array<CharacterSurfaceAnchor, 2> ear_contacts;
  std::array<std::uint32_t, 2> temple_contact_vertices{};
  std::array<CharacterSurfaceAnchor, 2> nasal_contacts{};
  std::array<std::uint32_t, 2> nasal_contact_vertices{};
};
struct GroomSettings {
  unsigned scalp_strands{4200}, brows_per_side{54}, lashes_per_side{26};
  std::uint32_t seed{37};
  double garment_clearance_m{.003}, garment_thickness_m{.0013};
};
struct Evaluation {
  std::array<face_groom::Result, 3> fibers;
  Mesh garment, eyewear;
  double max_nasal_contact_distance_m{};
  double max_root_gap_m{}, max_ear_contact_distance_m{},
      min_garment_signed_clearance_m{};
  std::size_t garment_vertices_below_support{};
};
// Counts intersecting or touching triangle PAIRS across two separate surfaces;
// no within-mesh tests.
struct CrossingReport {
  std::size_t candidate_pairs{}, touching_or_crossing_pairs{};
  std::vector<std::size_t>
      right_face_samples; // up to 32 distinct colliding triangle IDs in the
                          // second mesh
};
CrossingReport inspect_crossings(const Mesh &, const Mesh &,
                                 std::size_t candidate_budget = 2000000);
Design bind(const character_anatomy::CharacterMesh &,
            const GroomSettings & = {});
Evaluation evaluate(const Design &, const Mesh &posed_skin);
void append_scene(Scene &, const Evaluation &);
} // namespace meshyni::character_groom
