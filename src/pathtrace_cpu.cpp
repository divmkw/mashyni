#include "meshyni/rt_light_validation.hpp"
#include "meshyni/pathtrace.hpp"
#include "meshyni/rt_trace_shared.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

namespace meshyni::rt {
namespace {
void validate_cpu_params(const PackedScene& scene,const Params& p,unsigned threads) {
    if(p.width<=0||p.height<=0||p.width>4096||p.height>4096||
       p.samples<=0||p.samples>128||p.max_bounces<=0||p.max_bounces>16||
       threads==0||threads>4)throw std::runtime_error("invalid CPU trace settings");
    if(p.sampling_mode<0 || p.sampling_mode>1 || p.traversal_mode<0 || p.traversal_mode>1)
        throw std::runtime_error("invalid CPU trace optimization mode");
    std::uint64_t count=static_cast<std::uint64_t>(p.width)*p.height;
    if(count>4u*1024u*1024u || count*p.samples*p.max_bounces>128'000'000u)
        throw std::runtime_error("CPU trace exceeds bounded work budget");
    auto unit_vec=[](F3 v){return finite_vector(v)&&std::abs(dot(v,v)-1.f)<.005f;};
    if(!valid_extra_emitters(p)||!finite_vector(p.origin)||trace_absmax(p.origin)>1e8f||
       !unit_vec(p.forward)||!unit_vec(p.right)||!unit_vec(p.up)||!unit_vec(p.toward_light)||
       std::abs(dot(p.forward,p.right))>.005f||std::abs(dot(p.forward,p.up))>.005f||
       std::abs(dot(p.right,p.up))>.005f ||
       !(p.tan_half_y>=1e-8f&&p.tan_half_y<=1e8f) || !(p.aspect>0.f&&p.aspect<=4096.f)||
       !finite_vector(p.light_color)||p.light_color.x<0.f||p.light_color.y<0.f||
       p.light_color.z<0.f||max_component(p.light_color)>1e4f||
       !(p.light_intensity>=0.f&&p.light_intensity<=1e4f) || !(p.light_cone_one_minus_cos>=0.f&&p.light_cone_one_minus_cos<=1.f))
        throw std::runtime_error("invalid CPU trace camera or light");
    if(scene.triangles.size()>1'000'000u || scene.nodes.size()>2'000'000u ||
       scene.materials.size()>1'000'000u || scene.textures.size()>1'000'000u ||
       scene.pixels.size()>32u*1024u*1024u ||
       scene.triangles.empty()!=scene.nodes.empty())
        throw std::runtime_error("invalid packed scene size for CPU trace");
}
} // namespace
TraceResult trace_cpu(const PackedScene& scene,const Params& p,unsigned threads) {
    validate_cpu_params(scene,p,threads);
    validate_source_ids(scene);
    const View view=scene.view();
    TraceResult result;
    result.backend="cpu";
    result.linear_rgb.resize(static_cast<std::size_t>(p.width)*p.height);
    const auto start=std::chrono::steady_clock::now();
    const unsigned n=std::min(threads,static_cast<unsigned>(p.height));
    auto worker=[&](unsigned worker_id) {
        for(int y=static_cast<int>(worker_id);y<p.height;y+=static_cast<int>(n))
            for(int x=0;x<p.width;++x) {
                result.linear_rgb[static_cast<std::size_t>(y)*p.width+x]=trace_pixel(view,p,x,y);
            }
    };
    {
        std::vector<std::jthread> workers;
        workers.reserve(n-1);
        for(unsigned i=1;i<n;++i) workers.emplace_back(worker,i);
        worker(0);
        // jthread destructors join workers, including thread-start errors.
    }
    result.render_seconds=std::max(1e-9,std::chrono::duration<double>(
        std::chrono::steady_clock::now()-start).count());
    return result;
}
} // namespace meshyni::rt
