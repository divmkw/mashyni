#include "meshyni/rig.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace meshyni {
namespace {
constexpr double pi = std::numbers::pi_v<double>;
constexpr double eps = 64.0 * std::numeric_limits<double>::epsilon();
[[noreturn]] void invalid(const char* reason) {
    throw std::runtime_error(std::string("IK: ") + reason);
}
bool finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
double length(Vec3 v) {
    const double n = std::hypot(v.x, v.y, v.z);
    if (!std::isfinite(n)) invalid("position or distance exceeds numeric range");
    return n;
}
Vec3 divide(Vec3 v, double n) { return {v.x/n,v.y/n,v.z/n}; }
Vec3 orthogonal(Vec3 u) {
    // Select the least aligned cardinal axis. This keeps even 180-degree swings deterministic.
    const double x=std::abs(u.x), y=std::abs(u.y), z=std::abs(u.z);
    const Vec3 axis = x<=y && x<=z ? Vec3{1,0,0} : y<=z ? Vec3{0,1,0} : Vec3{0,0,1};
    Vec3 b = cross(u,axis);
    return divide(b,length(b));
}
double qdot(Vec4 a, Vec4 b) { return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w; }
Vec4 cap(Vec4 q, Vec4 rest, double limit) {
    q=quat_normalized(q);
    rest=quat_normalized(rest);
    const double angle=2*std::acos(std::clamp(std::abs(qdot(rest,q)),0.,1.));
    if (limit==0) return rest;
    if (angle<=limit) return q;
    // Exact angle cap, even for a small angle (some slerp implementations nlerp there).
    Vec4 r=quat_normalized(quat_mul(quat_conjugate(rest),q));
    if (r.w<0) r={-r.x,-r.y,-r.z,-r.w};
    Vec3 axis{r.x,r.y,r.z};
    const double n=length(axis);
    return n>0 ? quat_normalized(quat_mul(rest,quat_axis_angle(divide(axis,n),limit))) : rest;
}
struct Frame { Vec3 pos{}; Vec4 rot{0,0,0,1}; double scale{1}; };
Frame descend(Frame parent, const Transform& local, Vec4 rot) {
    const auto s=local.scale;
    if (!finite(s) || !(s.x>0 && s.y>0 && s.z>0) ||
        std::max({s.x,s.y,s.z})-std::min({s.x,s.y,s.z})>eps*std::max({s.x,s.y,s.z}))
        invalid("only positive uniform scale is supported on the chain and its ancestors");
    Frame f{parent.pos+quat_rotate(parent.rot,local.translation*parent.scale),
            quat_normalized(quat_mul(parent.rot,rot)),parent.scale*s.x};
    if (!finite(f.pos) || !std::isfinite(f.scale) || !(f.scale>0)) invalid("hierarchy overflows");
    return f;
}
}

IKResult solve_ik(const AnimatedAsset& a, Pose& pose, const std::vector<std::size_t>& chain,
                  Vec3 target, const IKSettings& settings) {
    if (chain.size()<2 || chain.size()>64) invalid("need 2 to 64 ordered chain nodes");
    if (!finite(target) || !std::isfinite(settings.tolerance) || settings.tolerance<=0 ||
        !std::isfinite(settings.max_joint_angle_degrees) || settings.max_joint_angle_degrees<0 ||
        settings.max_joint_angle_degrees>180 || settings.iterations<1 || settings.iterations>128)
        invalid("require finite target, positive tolerance, 0..180 degree limit and 1..128 iterations");
    if (a.rest_trs.size()!=a.scene.nodes.size()) invalid("rest pose and scene node counts differ");
    validate_pose(a,pose);
    const std::size_t n=chain.size();
    for (std::size_t i=0; i<n; ++i) {
        if (chain[i]>=a.scene.nodes.size()) invalid("chain node out of range");
        if (i && (a.scene.nodes[chain[i]].parent<0 ||
                  static_cast<std::size_t>(a.scene.nodes[chain[i]].parent)!=chain[i-1]))
            invalid("chain is not a direct parent-to-child path");
    }
    std::vector<std::size_t> ancestors;
    for (int p=a.scene.nodes[chain.front()].parent; p!=-1; p=a.scene.nodes[static_cast<std::size_t>(p)].parent) {
        if (p<0 || static_cast<std::size_t>(p)>=a.scene.nodes.size() ||
            ancestors.size()>=a.scene.nodes.size()) invalid("invalid/cyclic ancestor");
        ancestors.push_back(static_cast<std::size_t>(p));
    }
    // Scene matrices may arrive from callers other than the glTF importer. A TRS pose
    // cannot express shear; fail explicitly instead of pretending its rest frame is rigid.
    for(auto id:ancestors) (void)decompose_trs(a.scene.nodes[id].local);
    for(auto id:chain) (void)decompose_trs(a.scene.nodes[id].local);
    Frame base;
    for (auto i=ancestors.rbegin(); i!=ancestors.rend(); ++i)
        base=descend(base,pose.local[*i],pose.local[*i].rotation);
    const double limit=settings.max_joint_angle_degrees*pi/180;
    std::vector<Vec4> q(n);
    std::vector<Frame> frames(n);
    for (std::size_t i=0; i<n; ++i)
        q[i]=i+1==n ? pose.local[chain[i]].rotation :
                      cap(pose.local[chain[i]].rotation,a.rest_trs[chain[i]].rotation,limit);
    auto fk=[&](std::size_t from) {
        for (std::size_t i=from;i<n;++i)
            frames[i]=descend(i?frames[i-1]:base,pose.local[chain[i]],q[i]);
    };
    fk(0);
    auto swing=[&](std::size_t i,Vec3 from,Vec3 to) {
        const double a_len=length(from),b_len=length(to);
        if (a_len==0 || b_len==0) return;
        Vec3 u=divide(from,a_len),v=divide(to,b_len),axis=cross(u,v);
        const double sin=length(axis),cos=std::clamp(dot(u,v),-1.,1.);
        if (sin<=eps && cos>=0) return;
        axis=sin<=eps ? orthogonal(u) : divide(axis,sin);
        const Vec4 parent=i?frames[i-1].rot:base.rot;
        const Vec4 delta=quat_axis_angle(quat_rotate(quat_conjugate(parent),axis),std::atan2(sin,cos));
        q[i]=cap(quat_mul(delta,q[i]),a.rest_trs[chain[i]].rotation,limit);
        fk(i);
    };
    auto error=[&](){return length(target-frames.back().pos);};
    double best=error();
    std::vector<Vec4> best_q=q;
    auto keep=[&]() { const double e=error(); if(e<best) {best=e; best_q=q;} };
    unsigned used=0;
    if (best>settings.tolerance) {
        ++used;
        // Exact positional seed for unconstrained spherical joints, including straight-chain
        // singularities where CCD alone cannot fold. A suffix of free links can reach a
        // shell [max(0,2*longest-sum),sum]. Pick the closest feasible elbow direction.
        std::vector<double> size(n),sum(n),largest(n);
        for (std::size_t i=n-1;i-->0;) {
            size[i]=length(frames[i+1].pos-frames[i].pos);
            sum[i]=sum[i+1]+size[i]; largest[i]=std::max(largest[i+1],size[i]);
            if(!std::isfinite(sum[i])) invalid("chain length overflows");
        }
        for(std::size_t i=0;i+1<n;++i) {
            Vec3 current=frames[i+1].pos-frames[i].pos, toward=target-frames[i].pos;
            const double len=size[i], d=length(toward);
            if (len==0 || d==0) continue;
            const Vec3 u=divide(toward,d);
            // If outside the shell, direct this link towards (or away from) the target.
            const double suffix_max=sum[i+1], suffix_min=std::max(0.,largest[i+1]-(suffix_max-largest[i+1]));
            if(d>=sum[i]) {swing(i,current,u); continue;}
            if(suffix_min>d && suffix_min-d>len) {swing(i,current,u*(-1)); continue;}
            if(len>d && len-d>suffix_max) {swing(i,current,u); continue;}
            const double lo=std::max(std::abs(d-len),suffix_min);
            const double hi=std::min(d+len,suffix_max);
            const double next_d=std::clamp(length(target-frames[i+1].pos),lo,std::max(lo,hi));
            // Factor the difference of squares to limit cancellation near a folded joint.
            const long double scale=std::max({d,len,next_d});
            long double D=d/scale,L=len/scale,R=next_d/scale;
            long double c=(D*D+(L-R)*(L+R))/(2*D*L);
            const double cos=static_cast<double>(std::clamp(c,-1.L,1.L));
            const double sin=std::sqrt(std::max(0.,(1-cos)*(1+cos)));
            Vec3 cur=divide(current,len), perp=cur-u*dot(u,cur);
            double plen=length(perp);
            perp=plen>1e-10 ? divide(perp,plen) : orthogonal(u);
            swing(i,current,u*cos+perp*sin);
        }
        keep();
        q=best_q; fk(0);
        // CCD refines the constrained seed in actual world space; only local rotations
        // change. Keep the best feasible solution even when a rest-cone projection stalls.
        while(used<settings.iterations && best>settings.tolerance) {
            ++used;
            const double before=best;
            for(std::size_t i=n-1;i-->0;) {
                swing(i,frames.back().pos-frames[i].pos,target-frames[i].pos);
                keep();
                if (best<=settings.tolerance) break;
            }
            q=best_q; fk(0);
            if (before-best<=eps*std::max(before,sum[0])) break;
        }
    }
    // Commit only after validation/solving: failed input leaves the caller's pose unchanged.
    for(std::size_t i=0;i+1<n;++i) pose.local[chain[i]].rotation=best_q[i];
    return {best<=settings.tolerance,used,best};
}
} // namespace meshyni
