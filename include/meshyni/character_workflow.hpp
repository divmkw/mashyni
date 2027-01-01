#pragma once
#include "meshyni/capabilities.hpp"
#include "meshyni/rig.hpp"
#include <memory>
#include <string_view>

namespace meshyni::character_workflow {
// Register typed, CPU-only 3.8F character authoring operations. All file
// inputs/outputs use the caller's validated StageContext; no shell or network.
void register_operations(workflow::CapabilityRegistry&);

// Pure, cached native character authoring evaluator. Construct from already
// authorized recipe bytes, never reads a filesystem path. The E render rig
// exposes the same authored clip/pose layout used by the canonical D groom
// support rig. Copies share immutable native geometry and attachments.
class NativeCharacter {
public:
    static NativeCharacter from_json_string(std::string_view asset_json);
    const AnimatedAsset& animated_asset() const noexcept;
    // Attach only an explicitly authorized normal texture whose byte size
    // and deterministic content identity match the stored C bake provenance.
    // The caller owns path validation, SHA256 snapshot and approved texture bytes.
    NativeCharacter with_bake_normal_map(std::string relative_name,
                                         std::string_view exact_bytes) const;
    Scene evaluate(const Pose&) const;
private:
    struct Impl;
    explicit NativeCharacter(std::shared_ptr<const Impl> p,std::string normal_map={});
    std::shared_ptr<const Impl> impl_;
    std::string normal_map_;
};
}
