#include "meshyni/rig.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace meshyni {
namespace {
constexpr std::size_t max_nodes=100000, max_arrays=100000, max_morph=256;
[[noreturn]] void bad(const char* field){throw std::runtime_error(std::string("invalid rig: ")+field);}
void require(bool ok,const char* field){if(!ok) bad(field);}
bool finite(double v){return std::isfinite(v);}
bool finite(Vec3 v){return finite(v.x)&&finite(v.y)&&finite(v.z);}
bool finite(Vec4 v){return finite(v.x)&&finite(v.y)&&finite(v.z)&&finite(v.w);}
double norm(Vec3 v){return std::hypot(v.x,v.y,v.z);}
double norm(Vec4 q){return std::hypot(std::hypot(q.x,q.y),std::hypot(q.z,q.w));}
double qdot(Vec4 a,Vec4 b){return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;}
Vec4 qscale(Vec4 a,double s){return {a.x*s,a.y*s,a.z*s,a.w*s};}
Vec4 qadd(Vec4 a, Vec4 b){return {a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w};}
Vec3 column(const Mat4& m,int j){return {m.m[4*j],m.m[4*j+1],m.m[4*j+2]};}
Vec3 unit_col(Vec3 v,double len){require(len>0&&finite(len),"singular/unrepresentable axes");return {v.x/len,v.y/len,v.z/len};}
void affine(const Mat4& m){
    for(double x:m.m)require(finite(x),"nonfinite matrix");
    require(m.m[3]==0 && m.m[7]==0 && m.m[11]==0 && m.m[15]==1,"matrix is not affine");
}
bool unit_quat(Vec4 q){return finite(q)&&std::abs(norm(q)-1.)<=1e-3;}
void check_transform(const Transform& t){
    require(finite(t.translation)&&finite(t.scale)&&unit_quat(t.rotation),"nonfinite TRS or rotation is not unit length");
    require(t.scale.x!=0&&t.scale.y!=0&&t.scale.z!=0,"singular TRS scale");
}
void consume(std::size_t& left,std::size_t n,const char* field){require(n<=left,field);left-=n;}
void check_numbers(const std::vector<double>& v,const char* field){for(auto x:v) require(finite(x),field);}
bool matrix_agrees(const Mat4& a,const Mat4& b){
    // Compare the three basis columns relative to their OWN magnitude, not translation/world units.
    for(int c=0;c<3;++c){
        const auto x=column(a,c),y=column(b,c);
        const double ref=std::max(norm(x),norm(y));
        if(!finite(ref)||norm(x-y)>2e-6*ref) return false;
    }
    for(int i=12;i<15;++i)
        if(std::abs(a.m[i]-b.m[i])>2e-7*std::max({1.,std::abs(a.m[i]),std::abs(b.m[i])})) return false;
    return true;
}
}

Vec4 quat_normalized(Vec4 q){
    require(finite(q),"nonfinite quaternion");
    const double s=std::max({std::abs(q.x),std::abs(q.y),std::abs(q.z),std::abs(q.w)});
    require(s>0,"zero quaternion");
    q={q.x/s,q.y/s,q.z/s,q.w/s};return qscale(q,1/norm(q));
}
Vec4 quat_mul(Vec4 a,Vec4 b){
    require(finite(a)&&finite(b),"nonfinite quaternion product");
    Vec4 q{a.w*b.x+a.x*b.w+a.y*b.z-a.z*b.y,
           a.w*b.y+a.y*b.w+a.z*b.x-a.x*b.z,
           a.w*b.z+a.z*b.w+a.x*b.y-a.y*b.x,
           a.w*b.w-a.x*b.x-a.y*b.y-a.z*b.z};
    require(finite(q),"quaternion product overflow");return q;
}
Vec4 quat_conjugate(Vec4 q){require(finite(q),"nonfinite quaternion");return {-q.x,-q.y,-q.z,q.w};}
Vec4 quat_slerp(Vec4 a,Vec4 b,double t){
    require(finite(t),"nonfinite slerp fraction");a=quat_normalized(a);b=quat_normalized(b);
    double d=qdot(a,b);
    if(d<0){b=qscale(b,-1);d=-d;} // double cover: choose the short arc
    d=std::clamp(d,0.,1.);
    if(d>0.9995) return quat_normalized(qadd(qscale(a,1-t),qscale(b,t)));
    const double angle=std::acos(d),den=std::sin(angle);
    return quat_normalized(qadd(qscale(a,std::sin((1-t)*angle)/den),qscale(b,std::sin(t*angle)/den)));
}
Vec4 quat_axis_angle(Vec3 axis,double radians){
    require(finite(axis)&&finite(radians),"nonfinite axis/angle");
    const double scale=std::max({std::abs(axis.x),std::abs(axis.y),std::abs(axis.z)});
    require(scale>0,"zero rotation axis");axis={axis.x/scale,axis.y/scale,axis.z/scale};
    axis=axis*(std::sin(radians*.5)/norm(axis));return {axis.x,axis.y,axis.z,std::cos(radians*.5)};
}
Vec3 quat_rotate(Vec4 q,Vec3 p){
    require(finite(p),"nonfinite rotated vector");q=quat_normalized(q);
    const Vec3 v{q.x,q.y,q.z},u=cross(v,p)*2.;
    const auto out=p+u*q.w+cross(v,u);require(finite(out),"rotation overflow");return out;
}
Mat4 trs_matrix(const Transform& t){
    require(finite(t.scale)&&finite(t.translation),"nonfinite TRS");
    const auto [x,y,z,w]=quat_normalized(t.rotation);
    const auto [a,b,c]=t.scale;
    Mat4 m{{a*(1-2*(y*y+z*z)),a*(2*(x*y+z*w)),a*(2*(x*z-y*w)),0,
            b*(2*(x*y-z*w)),b*(1-2*(x*x+z*z)),b*(2*(y*z+x*w)),0,
            c*(2*(x*z+y*w)),c*(2*(y*z-x*w)),c*(1-2*(x*x+y*y)),0,
            t.translation.x,t.translation.y,t.translation.z,1}};
    affine(m);return m;
}
Transform decompose_trs(const Mat4& m){
    affine(m);Vec3 a=column(m,0),b=column(m,1),c=column(m,2);
    Vec3 s{norm(a),norm(b),norm(c)};
    a=unit_col(a,s.x); b=unit_col(b,s.y); c=unit_col(c,s.z);
    require(std::max({std::abs(dot(a,b)),std::abs(dot(a,c)),std::abs(dot(b,c))})<=1e-6,"sheared rest transform unsupported");
    double det=dot(a,cross(b,c));
    require(std::abs(std::abs(det)-1)<=2e-6,"basis is singular or sheared");
    if(det<0){a=a*(-1);s.x=-s.x;} // assign any odd reflection to X, preserving exact matrix
    const double tr=a.x+b.y+c.z;
    Vec4 q;
    if(tr>0){
        const double k=2*std::sqrt(tr+1);q={(b.z-c.y)/k,(c.x-a.z)/k,(a.y-b.x)/k,.25*k};
    }else if(a.x>=b.y&&a.x>=c.z){
        const double k=2*std::sqrt(1+a.x-b.y-c.z);q={.25*k,(b.x+a.y)/k,(c.x+a.z)/k,(b.z-c.y)/k};
    }else if(b.y>=c.z){
        const double k=2*std::sqrt(1+b.y-a.x-c.z);q={(b.x+a.y)/k,.25*k,(c.y+b.z)/k,(c.x-a.z)/k};
    }else{
        const double k=2*std::sqrt(1+c.z-a.x-b.y);q={(c.x+a.z)/k,(c.y+b.z)/k,.25*k,(a.y-b.x)/k};
    }
    q=quat_normalized(q); if(q.w<0)q=qscale(q,-1);
    return {column(m,3),q,s};
}
Mat4 inverse_affine(const Mat4& m){
    affine(m);Vec3 a=column(m,0),b=column(m,1),c=column(m,2);
    const double sx=norm(a),sy=norm(b),sz=norm(c);
    a=unit_col(a,sx);b=unit_col(b,sy);c=unit_col(c,sz);
    const auto bc=cross(b,c),ca=cross(c,a),ab=cross(a,b);const double d=dot(a,bc);
    require(std::abs(d)>1e-12,"singular/ill-conditioned affine inverse");
    const Vec3 rr[]{bc*(1/d),ca*(1/d),ab*(1/d)}; const double scale[]{sx,sy,sz};
    Mat4 out;
    for(int i=0;i<3;++i){
        out.m[i]=rr[i].x/scale[i];out.m[4+i]=rr[i].y/scale[i];out.m[8+i]=rr[i].z/scale[i];
        const long double t=static_cast<long double>(out.m[i])*m.m[12]+
             static_cast<long double>(out.m[4+i])*m.m[13]+static_cast<long double>(out.m[8+i])*m.m[14];
        out.m[12+i]=static_cast<double>(-t);
    }
    affine(out); return out;
}

void validate_asset(const AnimatedAsset& a){
    const Scene& s=a.scene;
    const std::size_t n=s.nodes.size(), nm=s.meshes.size();
    require(n<=max_nodes&&nm<=max_arrays&&s.materials.size()<=max_arrays&&a.skins.size()<=max_arrays&&
            a.bindings.size()<=max_arrays&&a.morphs.size()<=nm&&a.clips.size()<=4096,"asset table budget");
    require(a.rest_trs.size()==n&&a.node_morph_weights.size()==n,"missing per-node TRS or weight table");
    std::size_t verts=4'000'000,indices=24'000'000,instances=250'000,morph_deltas=12'000'000,
                influences=4'000'000,joint_records=250'000,channels=100000,keys=2'000'000,
                values=16'000'000,weight_values=2'000'000;
    for(const auto& m:s.meshes){
        consume(verts,m.vertices.size(),"geometry vertex budget");consume(indices,m.indices.size(),"geometry index budget");
    }
    for(const auto& node:s.nodes)consume(instances,node.meshes.size(),"mesh instance budget");
    validate_scene(s); // validates parents (including forward references), cycles, indexed geometry, finite locals/worlds
    for(std::size_t i=0;i<n;++i){
        check_transform(a.rest_trs[i]);(void)decompose_trs(s.nodes[i].local);
        require(matrix_agrees(trs_matrix(a.rest_trs[i]), s.nodes[i].local),"rest TRS disagrees with scene matrix");
    }
    for(const auto& skin:a.skins){
        const auto jn=skin.joints.size();
        require(jn>0&&jn<=4096&&skin.inverse_bind.size()==jn,"skin joint/inverse bind counts");
        consume(joint_records,jn,"joint record budget");
        std::set<std::size_t> seen;
        for(std::size_t j=0;j<jn;++j){
            require(skin.joints[j]<n&&seen.insert(skin.joints[j]).second,"invalid or duplicate skin joint");
            (void)inverse_affine(skin.inverse_bind[j]);
        }
    }
    std::vector<std::size_t> widths(nm,0);
    for(const auto& m:a.morphs){
        require(m.mesh<nm&&widths[m.mesh]==0,"invalid or duplicate morph mesh");
        const auto w=m.targets.size(),nv=s.meshes[m.mesh].vertices.size();
        require(w>0&&w<=max_morph&&w==m.default_weights.size(),"morph target/default count");
        widths[m.mesh]=w;consume(weight_values,w,"weight table budget");check_numbers(m.default_weights,"nonfinite morph default");
        for(const auto& target:m.targets){
            for(const auto* ds:{&target.positions,&target.normals}){
                require(ds->empty()||ds->size()==nv,"morph target delta count");
                consume(morph_deltas,ds->size(),"morph delta budget");
                for(Vec3 d:*ds)require(finite(d),"nonfinite morph delta");
            }
        }
    }
    std::set<std::pair<std::size_t,std::size_t>> instances_without_skin;
    for(std::size_t i=0;i<n;++i){
        const auto& meshes=s.nodes[i].meshes;
        const auto expected=meshes.empty()?0:widths[meshes.front()];
        for(auto m:meshes){
            require(widths[m]==expected,"inconsistent morph widths on node primitives");
            require(instances_without_skin.emplace(i,m).second,"duplicate mesh on node; binding is ambiguous");
        }
        require(a.node_morph_weights[i].size()==expected,"node morph weight count");
        consume(weight_values,expected,"weight table budget");check_numbers(a.node_morph_weights[i],"nonfinite node morph weight");
    }
    for(const auto& b:a.bindings){
        require(b.skin<a.skins.size()&&instances_without_skin.erase({b.node,b.mesh})==1,
                "invalid, absent or duplicate node/mesh skin binding");
        const auto jn=a.skins[b.skin].joints.size(),nv=s.meshes[b.mesh].vertices.size();
        require(b.vertices.size()==nv,"skin vertex influence count");
        consume(influences,nv,"skin influence budget");
        for(const auto& inf:b.vertices){
            double sum=0;
            for(std::size_t k=0;k<4;++k){
                require(inf.joints[k]<jn&&finite(inf.weights[k])&&inf.weights[k]>=0&&inf.weights[k]<=1.0001,
                        "joint slot or weight out of range");
                sum+=inf.weights[k];
            }
            require(std::abs(sum-1)<=1e-4,"skin weights must sum to one");
        }
    }
    for(const auto& clip:a.clips){
        require(finite(clip.duration)&&clip.duration>=0&&!clip.channels.empty(),"empty clip or invalid duration");
        consume(channels,clip.channels.size(),"animation channel budget");
        std::set<std::pair<std::size_t,ChannelPath>> unique;
        for(const auto& ch:clip.channels){
            require(ch.node<n&&unique.emplace(ch.node,ch.path).second,"invalid or duplicated animation target");
            std::size_t stride=0;
            switch(ch.path){
            case ChannelPath::Translation:case ChannelPath::Scale: stride=3;break;
            case ChannelPath::Rotation:stride=4;break;
            case ChannelPath::Weights:stride=a.node_morph_weights[ch.node].size();break;
            default:bad("unknown channel path");
            }
            require(stride!=0&&stride==ch.components,"channel components");
            require(ch.interpolation==Interpolation::Step||ch.interpolation==Interpolation::Linear||
                    ch.interpolation==Interpolation::CubicSpline,"unknown interpolation mode");
            const bool cubic=ch.interpolation==Interpolation::CubicSpline;
            const std::size_t width=stride*(cubic?3:1);
            consume(keys,ch.times.size(),"keyframe budget");consume(values,ch.values.size(),"animation values budget");
            require(!ch.times.empty()&&ch.times.size()<=std::numeric_limits<std::size_t>::max()/width&&
                    ch.values.size()==width*ch.times.size(),"invalid key/value count");
            double prev=-1;
            for(std::size_t k=0;k<ch.times.size();++k){
                const double t=ch.times[k];
                require(finite(t)&&t>=0&&t>prev&&t<=clip.duration,"unordered/out-of-range key time");prev=t;
                const auto* v=ch.values.data()+k*width+(cubic?stride:0);
                if(ch.path==ChannelPath::Rotation)require(unit_quat({v[0],v[1],v[2],v[3]}),"non-unit rotation key");
                if(ch.path==ChannelPath::Scale)require(v[0]!=0&&v[1]!=0&&v[2]!=0,"singular scale key unsupported");
            }
            check_numbers(ch.values,"nonfinite animation values");
        }
    }
}
void validate_pose(const AnimatedAsset& a,const Pose& p){
    const std::size_t n=a.scene.nodes.size();
    require(n<=max_nodes&&a.node_morph_weights.size()==n&&p.local.size()==n&&p.morph_weights.size()==n,
            "pose node table count");
    std::size_t remaining=2'000'000;
    for(std::size_t i=0;i<n;++i){
        check_transform(p.local[i]);
        require(p.morph_weights[i].size()==a.node_morph_weights[i].size()&&p.morph_weights[i].size()<=max_morph,
                "pose morph width");
        consume(remaining,p.morph_weights[i].size(),"pose weight budget");
        check_numbers(p.morph_weights[i],"nonfinite pose weight");
    }
}
Pose rest_pose(const AnimatedAsset& a){validate_asset(a);return {a.rest_trs,a.node_morph_weights};}
std::vector<Mat4> pose_world(const AnimatedAsset& a,const Pose& p){
    validate_pose(a,p);
    Scene hierarchy;hierarchy.nodes.resize(a.scene.nodes.size());
    for(std::size_t i=0;i<hierarchy.nodes.size();++i){
        hierarchy.nodes[i].parent=a.scene.nodes[i].parent;
        hierarchy.nodes[i].local=trs_matrix(p.local[i]);
    }
    return world_transforms(hierarchy);
}
} // namespace meshyni
