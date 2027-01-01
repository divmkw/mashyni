#pragma once
#include "meshyni/scene.hpp"
#include <span>
#include <string_view>
namespace meshyni::authoring {
// Y-up metres; all returned solids are centered except tubes (path coordinates)
// and text (baseline y=0, centered along X and extrusion depth).
// Positive UV winding; seams/hard corners have duplicated attribute vertices.
Mesh sphere(double radius,unsigned segments=32,unsigned rings=16);
Mesh cylinder(double radius,double height,unsigned segments=32);
Mesh capsule(double radius,double total_height,unsigned segments=32,unsigned rings=8);
Mesh torus(double major_radius,double minor_radius,unsigned segments=48,unsigned rings=16);
Mesh floor(double width,double depth);
Mesh tube(std::span<const Vec3> points,double radius,unsigned segments=16);
Mesh extruded_text(std::string_view text,double height,double depth,double spacing=.16);
// Optional root selects its entire subtree, in world coordinates. No non-mesh nodes.
Bounds subtree_bounds(const Scene&,std::optional<std::size_t> node={});
void ground(Scene&,std::size_t node,double floor_y=0.0);
// All eight AABB corners fit at requested aspect and padding >=1.
Camera camera_frame(Bounds,double azimuth_degrees=35,double elevation_degrees=15,
                    double aspect=4./3.,double padding=1.12,double fov_y_degrees=45);
// Scene v1 directional cone presets. Three-point is separate once multi-light
// support is verified, never silently approximated with one light.
Light directional_preset(std::string_view name,const Camera&);
}
