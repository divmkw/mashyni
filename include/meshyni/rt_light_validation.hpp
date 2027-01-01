#pragma once
#include "meshyni/rt_brdf.hpp"
#include <cmath>
namespace meshyni::rt {
// Applies at both low-level public trace entry points, before kernel launch.
inline bool valid_extra_emitters(const Params& p) {
    if(p.extra_count<0 || p.extra_count>max_extra_emitters) return false;
    for(int i=0;i<p.extra_count;++i) {
        const auto& e=p.extras[i];const auto c=e.light_color;
        if(!finite_vector(e.toward_light)||std::abs(dot(e.toward_light,e.toward_light)-1.f)>=.005f
            ||!finite_vector(c)||c.x<0||c.y<0||c.z<0||max_component(c)>1e4f
            ||!(e.light_intensity>=0.f&&e.light_intensity<=1e4f)
            ||!(e.light_cone_one_minus_cos>=0.f&&e.light_cone_one_minus_cos<=1.f)) return false;
    }
    return true;
}
}
