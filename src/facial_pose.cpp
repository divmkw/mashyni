#include "meshyni/facial_pose.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include <tuple>
namespace meshyni::facial {
namespace {
constexpr double eps=1e-14;
void require(bool b,const char* message) { if(!b) throw std::invalid_argument(message); }
bool fin(double x) { return std::isfinite(x); }
bool fin(Vec3 a) { return fin(a.x)&&fin(a.y)&&fin(a.z); }
double len(Vec3 a) { return std::hypot(a.x,a.y,a.z); }
bool unit(double x) { return fin(x)&&x>=0&&x<=1; }
Vec3 normalized(Vec3 a) { const double n=len(a); return n>eps?a*(1/n):Vec3{}; }
Vec3 rotate_x(Vec3 a,double rad) { double c=std::cos(rad),s=std::sin(rad); return {a.x,c*a.y-s*a.z,s*a.y+c*a.z}; }
Vec3 pos(const Mesh&m,unsigned i) { return m.vertices.at(i).position; }
void check_mesh(const Mesh& m) {
  require(!m.vertices.empty()&&!m.indices.empty()&&m.indices.size()%3==0,"expected a triangulated mesh");
  for(const auto& v:m.vertices) {
    require(fin(v.position)&&fin(v.normal)&&std::abs(len(v.normal)-1)<0.01,"invalid position or nonunit rest normal");
    if(v.tangent) require(fin(v.tangent->x)&&fin(v.tangent->y)&&fin(v.tangent->z)&&fin(v.tangent->w),"nonfinite tangent");
  }
  for(auto i:m.indices) require(i<m.vertices.size(),"index out of bounds");
  for(size_t t=0;t<m.indices.size();t+=3)
    require(len(cross(pos(m,m.indices[t+1])-pos(m,m.indices[t]),pos(m,m.indices[t+2])-pos(m,m.indices[t])))>eps,"degenerate rest triangle");
}
void check_rig(const Mesh&m,const Rig&r,const Limits& l) {
  check_mesh(m); require(fin(r.jaw_pivot),"invalid jaw pivot");
  require(unit(l.upper_travel_share)&&unit(l.jaw_angle_rad)&&unit(l.gaze_angle_rad)&&fin(l.lid_contact_gap)&&l.lid_contact_gap>=0&&fin(l.globe_skin_offset)&&l.globe_skin_offset>=0&&fin(l.clearance_tolerance)&&l.clearance_tolerance>=0&&fin(l.max_edge_ratio)&&l.max_edge_ratio>=1&&l.lid_diffusion_iterations<=32,"invalid expression limits");
  require(r.jaw_weights.size()==m.vertices.size()&&r.smile_deltas.size()==m.vertices.size(),"wrong weight count");
  for(size_t i=0;i<m.vertices.size();++i) require(unit(r.jaw_weights[i])&&fin(r.smile_deltas[i]),"invalid expression weight or delta");
  std::vector<bool> seen(m.vertices.size());
  auto pairs=[&](const auto& ls){
    require(!ls.empty(),"empty margin");
    double xu=-INFINITY,xl=-INFINITY;
    for(auto p:ls) {
      require(p.upper<m.vertices.size()&&p.lower<m.vertices.size()&&p.upper!=p.lower&&!seen[p.upper]&&!seen[p.lower],"invalid or duplicate margin index");
      seen[p.upper]=seen[p.lower]=true;
      auto u=pos(m,p.upper),d=pos(m,p.lower);
      require(u.x>xu&&d.x>xl&&u.y+1e-8>=d.y,"margin pairs must advance along +X and upper must be above lower at rest");
      xu=u.x;xl=d.x;
    }
  };
  for(const auto&e:r.eyes) {
    require(fin(e.center)&&fin(e.radius)&&e.radius>0,"invalid globe"); pairs(e.lids);
    for(auto t:e.skin_triangles) require(t<m.indices.size()/3,"eye skin triangle outside mesh");
    if(!e.anterior_rings.empty()||!e.posterior_rings.empty()){
      require(e.angular_corrective&&e.anterior_rings.size()>=2&&e.posterior_rings.size()>=2&&e.anterior_rings.size()<=256&&e.posterior_rings.size()<=256,"need two bounded ordered orbital ring sets for sweep");
      const auto&margin=e.anterior_rings.back();require(margin.size()>=4&&margin==e.posterior_rings.front(),"orbital chains must share the same ordered lid margin");
      std::vector<bool> authored(m.vertices.size());
      auto verify=[&](const auto& rings,size_t start){
        for(size_t i=start;i<rings.size();++i){
          const auto& ring=rings[i];require(ring.size()==margin.size(),"inconsistent ring cardinality");
          for(auto vertex:ring){require(vertex<m.vertices.size()&&!authored[vertex],"duplicate/out-of-range ring vertex");authored[vertex]=true;}
        }
      };
      verify(e.anterior_rings,0);verify(e.posterior_rings,1);
      std::vector<bool> on_margin(m.vertices.size());for(auto v:margin)on_margin[v]=true;
      for(auto p:e.lids){
        require(on_margin[p.upper]&&on_margin[p.lower],"rim pair not on authored margin");
        require(std::abs(pos(m,p.upper).x-pos(m,p.lower).x)<.001&&(pos(m,p.upper)-e.center).z>0&&(pos(m,p.lower)-e.center).z>0,"orbital pairs must align over the anterior globe");
      }
    }
  }
  pairs(r.lips);
}
// Euclidean distances to closed segments/triangles (includes interiors).
double seg(Vec3 p,Vec3 a,Vec3 b) {
  auto ab=b-a; double q=dot(ab,ab);
  return len(p-(a+ab*(q>0?std::clamp(dot(p-a,ab)/q,0.,1.):0.)));
}
double tri(Vec3 p,Vec3 a,Vec3 b,Vec3 c) {
  auto n=cross(b-a,c-a);double nn=dot(n,n);
  if(nn>eps*eps) {
    auto proj=p-n*(dot(p-a,n)/nn);
    if(dot(cross(b-a,proj-a),n)>=0&&dot(cross(c-b,proj-b),n)>=0&&dot(cross(a-c,proj-c),n)>=0)
      return std::abs(dot(p-a,n))/std::sqrt(nn);
  }
  return std::min({seg(p,a,b),seg(p,b,c),seg(p,c,a)});
}
bool topology(const Mesh&a,const Mesh&b) { return a.vertices.size()==b.vertices.size()&&a.indices==b.indices; }
std::vector<Vec3> area(const Mesh&m) {
  std::vector<Vec3> normals(m.vertices.size());
  for(size_t j=0;j<m.indices.size();j+=3) {
    auto a=m.indices[j],b=m.indices[j+1],c=m.indices[j+2];
    auto n=cross(pos(m,b)-pos(m,a),pos(m,c)-pos(m,a));
    for(auto i:{a,b,c}) normals[i]=normals[i]+n;
  }
  return normals;
}
Vec3 transport(Vec3 k,Vec3 from,Vec3 to) {
  auto a=normalized(from),b=normalized(to);
  if(len(a)<0.5||len(b)<0.5) return k;
  auto v=cross(a,b); double c=std::clamp(dot(a,b),-1.,1.);
  if(c < -1.+1e-9) { auto axis=normalized(cross(a,std::abs(a.x)<0.8?Vec3{1,0,0}:Vec3{0,1,0}));return axis*(2*dot(axis,k))-k; }
  return k+cross(v,k)+cross(v,cross(v,k))*(1/(1+c));
}
}
Report assess(const Mesh& base,const Mesh& pose,const Rig&r,const Limits&l) {
  check_rig(base,r,l); Report q{};
  q.topology_preserved=topology(base,pose);
  if(!q.topology_preserved) return q;
  q.finite=true;
  for(auto&v:pose.vertices) {
    if(!fin(v.position)||!fin(v.normal)) q.finite=false;
    if(!fin(v.normal)||std::abs(len(v.normal)-1)>0.015) ++q.bad_normals;
  }
  if(!q.finite) return q;
  for(size_t j=0;j<pose.indices.size();j+=3){
    auto i=pose.indices[j],k=pose.indices[j+1],h=pose.indices[j+2];
    auto n0=cross(pos(base,k)-pos(base,i),pos(base,h)-pos(base,i));
    auto n=cross(pos(pose,k)-pos(pose,i),pos(pose,h)-pos(pose,i));
    if(len(n)<=std::max(eps,len(n0)*1e-7)) ++q.degenerate_triangles;
    else if(dot(n0,n)<=0) ++q.flipped_triangles; // rest hemisphere test, not general self-intersection
    for(unsigned a=0;a<3;++a) {
      auto p=pose.indices[j+a],z=pose.indices[j+(a+1)%3];
      double s=len(pos(base,p)-pos(base,z)),t=len(pos(pose,p)-pos(pose,z));
      double ratio=t>0?std::max(s/t,t/s):INFINITY;
      q.worst_edge_ratio=std::max(q.worst_edge_ratio,ratio); if(ratio>l.max_edge_ratio) ++q.extreme_edges;
    }
  }
  q.min_lip_gap=INFINITY;q.max_lip_gap=-INFINITY;
  for(auto p:r.lips) {double d=pos(pose,p.upper).y-pos(pose,p.lower).y;q.min_lip_gap=std::min(q.min_lip_gap,d);q.max_lip_gap=std::max(q.max_lip_gap,d);}
  bool contacts=q.min_lip_gap>=-l.clearance_tolerance;
  for(unsigned s=0;s<2;++s) {
    const auto&e=r.eyes[s]; double mind=INFINITY,lo=INFINITY,hi=-INFINITY;
    for(size_t j=0;j<e.lids.size();++j) {
      auto p=e.lids[j];auto u=pos(pose,p.upper),d=pos(pose,p.lower);
      lo=std::min(lo,u.y-d.y);hi=std::max(hi,u.y-d.y);
      mind=std::min({mind,len(u-e.center),len(d-e.center)});
      if(j) {auto k=e.lids[j-1];mind=std::min({mind,seg(e.center,u,pos(pose,k.upper)),seg(e.center,d,pos(pose,k.lower))});}
    }
    for(auto t:e.skin_triangles) {size_t j=size_t(t)*3;mind=std::min(mind,tri(e.center,pos(pose,pose.indices[j]),pos(pose,pose.indices[j+1]),pos(pose,pose.indices[j+2])));}
    q.min_globe_clearance[s]=mind-e.radius;q.min_lid_gap[s]=lo;q.max_lid_gap[s]=hi;
    contacts=contacts&&mind>=e.radius-l.clearance_tolerance&&lo>=-l.clearance_tolerance;
  }
  q.passed=contacts&&!q.bad_normals&&!q.degenerate_triangles&&!q.flipped_triangles&&!q.extreme_edges;
  return q;
}
Result evaluate(const Mesh&base,const std::array<Mesh,2>& eyes,const Rig&r,Controls c,const Limits&l) {
  check_rig(base,r,l);
  require(unit(c.blink_left)&&unit(c.blink_right)&&unit(c.jaw_open)&&unit(c.smile)&&fin(c.look)&&std::abs(c.look)<=1,"bad facial control");
  Result out{base,eyes,{}};
  const size_t nv=base.vertices.size();
  std::vector<Vec3> delta(nv);std::vector<bool> pin(nv);
  for(unsigned s=0;s<2;++s) {
    check_mesh(eyes[s]);
    const auto&e=r.eyes[s];double blink=s==0?c.blink_left:c.blink_right;
    for(auto p:e.lids) {
      auto u=pos(base,p.upper),d=pos(base,p.lower);double gap=u.y-d.y;
      double close=std::max(0.,gap-l.lid_contact_gap)*blink;
      for(int pick=0;pick<2;++pick) {
        auto i=pick?p.lower:p.upper;auto v=pos(base,i); Vec3 v2=v;
        v2.y+=pick?(1-l.upper_travel_share)*close:-l.upper_travel_share*close;
        double rad=e.radius+l.globe_skin_offset,dx=v2.x-e.center.x,dy=v2.y-e.center.y,r2=rad*rad-dx*dx-dy*dy;
        if(blink>0&&r2>0) v2.z=std::max(v.z,e.center.z+std::sqrt(r2));
        delta[i]=v2-v;pin[i]=true;
      }
    }
    if(e.angular_corrective&&blink>0&&!e.anterior_rings.empty()) {
      // Each superior/inferior branch sweeps its authored concentric rings.
      // Rotate across the actual radial patch rather than compressing every
      // nearby vertex inside the angular slit (which included the canthi support).
      // Rotation preserves length to the globe center; a smoothstep blend
      // keeps the outer support and the far socket fixed.
      std::vector<double> angle_by_vertex(nv);
      for(auto p:e.lids){
        auto u=pos(base,p.upper)-e.center,d=pos(base,p.lower)-e.center;
        double gap=u.y-d.y,close=std::max(0.,gap-l.lid_contact_gap)*blink;
        for(auto [id,v,target]:std::array<std::tuple<unsigned,Vec3,double>,2>{{{p.upper,u,u.y-l.upper_travel_share*close},{p.lower,d,d.y+(1-l.upper_travel_share)*close}}})
          angle_by_vertex[id]=std::asin(std::clamp(target/std::hypot(v.y,v.z),-1.,1.))-std::atan2(v.y,v.z);
      }
      const auto& margin=e.anterior_rings.back();
      auto apply=[&](const auto& rings,bool front){
        for(size_t k=0;k<rings.size();++k) {
          double t=double(k)/(rings.size()-1);
          double w=front?t:1-t;
          w=w*w*(3-2*w);
          for(size_t j=0;j<margin.size();++j){
            auto id=rings[k][j];auto v=pos(base,id)-e.center;auto dt=angle_by_vertex[margin[j]];
            delta[id]=rotate_x(v,-dt*w)-v;pin[id]=true;
          }
        }
      };
      apply(e.anterior_rings,true);apply(e.posterior_rings,false);
    } else if(e.angular_corrective&&blink>0) {
      // Reparameterize the anterior socket angle instead of flattening a
      // multi-layer lid onto a plane. Each vertex preserves its YZ radius
      // about the globe's X axis; waterline and socket wall move with skin.
      struct Key { double x,up,low,du,dl; };
      std::vector<Key> keys;keys.reserve(e.lids.size()+2);
      for(auto p:e.lids){
        auto u=pos(base,p.upper)-e.center,d=pos(base,p.lower)-e.center;
        double a=std::atan2(u.y,u.z),b=std::atan2(d.y,d.z);
        require(a>b&&std::abs(u.x-d.x)<0.001,"angular corrective needs aligned anterior margins");
        double close=std::max(0.,u.y-d.y-l.lid_contact_gap)*blink;
        double aa=std::asin(std::clamp((u.y-l.upper_travel_share*close)/std::hypot(u.y,u.z),-1.,1.));
        double bb=std::asin(std::clamp((d.y+(1-l.upper_travel_share)*close)/std::hypot(d.y,d.z),-1.,1.));
        keys.push_back({(u.x/len(u)+d.x/len(d))*.5,a,b,aa-a,bb-b});
      }
      auto left=keys.front(),right=keys.back();
      double span=right.x-left.x;
      keys.insert(keys.begin(),{left.x-.08*span,left.up,left.low,0,0});
      keys.push_back({right.x+.08*span,right.up,right.low,0,0});
      for(size_t i=0;i<nv;++i){
        auto v=pos(base,i)-e.center;
        double radial=len(v);if(radial<=eps)continue;double vx=v.x/radial;
        if(vx<keys.front().x||vx>keys.back().x)continue;
        auto it=std::lower_bound(keys.begin()+1,keys.end(),vx,[](auto key,double x){return key.x<x;});
        if(it==keys.end()) continue;
        const Key&lo=*(it-1);const Key&hi=*it;
        double f=(vx-lo.x)/(hi.x-lo.x);
        auto mix=[&](double Key::*k){return lo.*k*(1-f)+hi.*k*f;};
        double u=mix(&Key::up),d=mix(&Key::low),du=mix(&Key::du),dl=mix(&Key::dl);
        double t=std::atan2(v.y,v.z);
        double dt=t>u?du*std::max(0.,1-(t-u)/1.25):t<d?dl*std::max(0.,1-(d-t)/1.25):dl+(du-dl)*((t-d)/(u-d));
        double w=std::clamp(3.0-len(v)/e.radius,0.,1.);
        if(w>0&&dt!=0) { delta[i]=rotate_x(v,-dt*w)-v; pin[i]=true; }
      }
    }
    if(c.look!=0) for(auto&v:out.eye_meshes[s].vertices) {
      double a=-l.gaze_angle_rad*c.look;
      v.position=e.center+rotate_x(v.position-e.center,a); v.normal=rotate_x(v.normal,a);
      if(v.tangent){auto t=rotate_x({v.tangent->x,v.tangent->y,v.tangent->z},a);v.tangent=Vec4{t.x,t.y,t.z,v.tangent->w};}
    }
  }
  if((c.blink_left&&!r.eyes[0].angular_corrective)||(c.blink_right&&!r.eyes[1].angular_corrective)) {
    // Diffuse along actual mesh connectivity, not through neighbouring lip/eye surfaces.
    std::vector<std::vector<unsigned>> adj(nv);
    for(size_t j=0;j<base.indices.size();j+=3) for(unsigned h=0;h<3;++h) {
      auto a=base.indices[j+h],b=base.indices[j+(h+1)%3];adj[a].push_back(b);adj[b].push_back(a);
    }
    for(auto&v:adj) {std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());}
    for(unsigned k=0;k<l.lid_diffusion_iterations;++k) {
      auto next=delta;
      for(size_t i=0;i<nv;++i) if(!pin[i]&&!adj[i].empty()) {
        Vec3 sum{};for(auto j:adj[i]) sum=sum+delta[j];next[i]=sum*(0.72/adj[i].size());
      }
      delta.swap(next);
    }
  }
  auto before=area(base);
  for(size_t i=0;i<nv;++i) {
    auto v=pos(base,static_cast<unsigned>(i));
    out.skin.vertices[i].position=v+delta[i]+r.smile_deltas[i]*c.smile;
    if(r.jaw_weights[i]&&c.jaw_open) {
      // Rotate about hinge first, then linear blend as for a single jaw bone.
      auto rel=v-r.jaw_pivot;
      out.skin.vertices[i].position=out.skin.vertices[i].position+(rotate_x(rel,l.jaw_angle_rad*c.jaw_open)-rel)*r.jaw_weights[i];
    }
  }
  if((c.blink_left&&r.eyes[0].angular_corrective)||(c.blink_right&&r.eyes[1].angular_corrective)) {
    // Project only a locally inverted/near-collapsed triangle onto its signed
    // rest-normal area constraint. All measured rim pairs have zero mobility.
    // Does not change connectivity or claim arbitrary full-surface collision.
    std::vector<bool> fixed(nv); for(const auto&e:r.eyes)for(auto p:e.lids)fixed[p.upper]=fixed[p.lower]=true;
    for(auto p:r.lips)fixed[p.upper]=fixed[p.lower]=true;
    for(unsigned iter=0;iter<14;++iter) {
      unsigned violations=0;
      for(size_t j=0;j<base.indices.size();j+=3){
        auto a=base.indices[j],b=base.indices[j+1],d=base.indices[j+2];
        Vec3 n0=cross(pos(base,b)-pos(base,a),pos(base,d)-pos(base,a));
        double magnitude=len(n0);auto axis=n0*(1/magnitude);
        Vec3 v1=pos(out.skin,b)-pos(out.skin,a),v2=pos(out.skin,d)-pos(out.skin,a);
        double f0=dot(cross(v1,v2),axis),goal=0.075*magnitude;
        if(f0>=0.99*goal)continue;
        auto g1=cross(v2,axis),g2=cross(axis,v1),g0=(g1+g2)*-1;
        double den=(fixed[a]?0:dot(g0,g0))+(fixed[b]?0:dot(g1,g1))+(fixed[d]?0:dot(g2,g2));
        if(den<=1e-18)continue;
        double k=(goal-f0)/den;
        for(auto [v,g]:std::array<std::pair<unsigned,Vec3>,3>{{{a,g0},{b,g1},{d,g2}}})
          if(!fixed[v])out.skin.vertices[v].position=out.skin.vertices[v].position+g*k;
        ++violations;
      }
      if(!violations)break;
    }
  }
  auto after=area(out.skin);
  for(size_t i=0;i<nv;++i) {
    auto& v=out.skin.vertices[i]; v.normal=transport(v.normal,before[i],after[i]);
    if(v.tangent){auto t=transport({v.tangent->x,v.tangent->y,v.tangent->z},before[i],after[i]);v.tangent=Vec4{t.x,t.y,t.z,v.tangent->w};}
  }
  out.diagnostics=assess(base,out.skin,r,l);return out;
}
MorphTarget export_morph(const Mesh&rest,const Mesh&posed) {
  require(topology(rest,posed),"cannot export topology-changing morph");
  MorphTarget m; m.positions.reserve(rest.vertices.size()); m.normals.reserve(rest.vertices.size());
  for(size_t i=0;i<rest.vertices.size();++i) {
    auto dp=posed.vertices[i].position-rest.vertices[i].position,dn=posed.vertices[i].normal-rest.vertices[i].normal;
    require(fin(dp)&&fin(dn),"cannot export nonfinite morph");m.positions.push_back(dp);m.normals.push_back(dn);
  }return m;
}
}

#include "meshyni/face_anatomy.hpp"
namespace meshyni::facial {
namespace {
std::vector<MarginPair> pairs_for(const face_anatomy::Head&h,const std::string&name){
  const auto&u=h.loops.at(name+".upper");const auto&d=h.loops.at(name+".lower");
  require(u.size()==d.size()&&!u.empty(),"anatomy margin mismatch");
  std::vector<MarginPair> pairs;for(size_t i=0;i<u.size();++i)pairs.push_back({u[i],d[i]});return pairs;
}
}
Rig make_template_rig(const face_anatomy::Head&h){
  Rig r;
  for(unsigned i=0;i<2;++i) {
    auto& e=r.eyes[i];e.center=h.eye_centers[i];e.radius=h.eye_radius;e.angular_corrective=true;e.lids=pairs_for(h,i==0?"eye.left":"eye.right");
    const std::string tag=i==0?"eye.left":"eye.right";
    auto load_rings=[&](const char* role){
      std::vector<std::vector<std::uint32_t>> rings;
      for(size_t k=0;k<=256;++k){
        auto it=h.loops.find(tag+"."+role+"."+std::to_string(k));
        if(it==h.loops.end())break;
        rings.push_back(it->second);
      }
      return rings;
    };
    e.anterior_rings=load_rings("anterior");e.posterior_rings=load_rings("posterior");
    if(!e.anterior_rings.empty()||!e.posterior_rings.empty()){
      require(!e.anterior_rings.empty()&&!e.posterior_rings.empty(),"incomplete orbital topology contract");
      require(e.anterior_rings.front()==h.loops.at(tag+".support")&&e.anterior_rings.back()==h.loops.at(tag+".margin")&&e.posterior_rings.front()==e.anterior_rings.back(),"orbital rings must meet at lid margin");
    }
    for(size_t t=0;t<h.skin.indices.size()/3;++t)e.skin_triangles.push_back(static_cast<unsigned>(t));
  }
  r.lips=pairs_for(h,"mouth");
  const auto mid=r.lips[r.lips.size()/2];auto top=pos(h.skin,mid.upper),bottom=pos(h.skin,mid.lower);
  Vec3 mouth=(top+bottom)*0.5;
  const double scale=h.eye_radius;
  require(scale>0&&fin(scale),"invalid template scale");
  r.jaw_pivot={mouth.x,mouth.y+2.7*scale,mouth.z-4.9*scale};
  r.jaw_weights.resize(h.skin.vertices.size());r.smile_deltas.resize(h.skin.vertices.size());
  double width=0;for(auto p:r.lips)width=std::max(width,std::abs(pos(h.skin,p.upper).x-mouth.x));
  require(width>0,"mouth landmarks need horizontal extent");
  // Compact smile field centred on the commissures. Weights avoid the posterior skull.
  for(size_t i=0;i<h.skin.vertices.size();++i){
    Vec3 d=h.skin.vertices[i].position-mouth;
    double zweight=std::clamp((d.z/scale+3.2)/2.2,0.,1.);
    double yweight=std::clamp((-d.y/scale+0.25)/1.1,0.,1.);
    double chin=std::clamp((d.y/scale+5.5)/1.4,0.,1.);
    r.jaw_weights[i]=0.78*yweight*yweight*(3-2*yweight)*zweight*chin;
    double dx=(std::abs(d.x)-width)/(scale*1.4),dy=d.y/(scale*0.9),dz=d.z/(scale*1.9);
    double s=std::exp(-0.5*(dx*dx+dy*dy+dz*dz))*std::clamp(std::abs(d.x)/width,0.,1.);
    r.smile_deltas[i]={std::copysign(0.22*scale*s,d.x),0.30*scale*s,0.055*scale*s};
  }
  // A continuous vertical weight field stays Lipschitz across the interior
  // oral wall. Pinning just the margin generated inverted vermilion triangles.
  // Drivers are deliberately conservative; this is a partial mouth opening,
  // not a fully rigged masticatory system.
  return r;
}
Scene demo_scene(const face_anatomy::Head&h,Controls c,Report* report,const Limits&l) {
  auto out=evaluate(h.skin,h.eyes,make_template_rig(h),c,l);
  if(report)*report=out.diagnostics;
  Scene s;Material clay;clay.name="neutral_clay";clay.base_color={0.52,0.42,0.36};clay.roughness=0.65;
  Material globe;globe.name="neutral_globes";globe.base_color={0.75,0.72,0.65};globe.roughness=0.38;
  s.materials={clay,globe};out.skin.material=0;s.meshes.push_back(std::move(out.skin));
  for(auto&eye:out.eye_meshes){eye.material=1;s.meshes.push_back(std::move(eye));}
  s.nodes.push_back({"FacialPose",-1,{}, {0,1,2}});
  Vec3 e=(h.eye_centers[0]+h.eye_centers[1])*0.5;double u=h.eye_radius;
  s.camera.target={e.x,e.y-3*u,e.z};s.camera.position=s.camera.target+Vec3{0,0,29*u};s.camera.fov_y_degrees=44;
  s.light.direction={-0.3,-0.5,-1};s.light.intensity=2.0;return s;
}
}
