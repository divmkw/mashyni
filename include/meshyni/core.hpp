#pragma once
#include <string>
#include <string_view>
namespace meshyni {
struct Vec3 {
  double x{}, y{}, z{};
  constexpr Vec3 operator+(Vec3 v) const noexcept { return {x+v.x,y+v.y,z+v.z}; }
  constexpr Vec3 operator-(Vec3 v) const noexcept { return {x-v.x,y-v.y,z-v.z}; }
  constexpr Vec3 operator*(double s) const noexcept { return {x*s,y*s,z*s}; }
};
constexpr double dot(Vec3 a, Vec3 b) noexcept { return a.x*b.x+a.y*b.y+a.z*b.z; }
constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept {
  return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
struct BackendInfo { bool compiled; int device_count; std::string detail; };
std::string_view version() noexcept;
BackendInfo cuda_info();
}
