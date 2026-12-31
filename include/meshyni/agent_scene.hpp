#pragma once
#include "meshyni/scene.hpp"
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <vector>

namespace meshyni {
// Version 1 data-only edits. Input is passed by value: failed operations do not mutate the caller.
Scene apply_agent_edits(Scene input, const nlohmann::json& batch);
nlohmann::json inspect_agent_scene(const Scene& scene);
int agent_scene_cli(const std::vector<std::string>& args);
}
