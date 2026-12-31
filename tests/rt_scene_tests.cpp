#include "meshyni/rt_scene.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <string>

using namespace meshyni;
using namespace meshyni::rt;
namespace {
unsigned checks=0;
void check(bool value,const char* message) {
    ++checks;
    if (!value) throw std::runtime_error(std::string("FAIL: ")+message);
}
template<class Fn> void rejects(Fn fn,const char* message) {
    try {fn();} catch(const std::runtime_error&) {check(true,message);return;}
    check(false,message);
}
Vec3 d(F3 p) {return {p.x,p.y,p.z};}
bool near(F3 a,Vec3 b,double eps=1e-5) {
    return std::abs(a.x-b.x)<eps && std::abs(a.y-b.y)<eps && std::abs(a.z-b.z)<eps;
}
bool equal(F3 a,F3 b) {return a.x==b.x && a.y==b.y && a.z==b.z;}
bool contains(const BvhNode& node,F3 p) {
    return p.x>=node.lo.x && p.x<=node.hi.x && p.y>=node.lo.y && p.y<=node.hi.y
        && p.z>=node.lo.z && p.z<=node.hi.z;
}
Scene basic() {
    Scene scene;
    scene.materials.push_back({"paint",{.2,.4,.6},.25,.7,"paint.ppm"});
    scene.meshes.push_back({"sloped",{
        {{0,0,0},{0,-1,1},{.2,.3}},
        {{1,0,0},{0,-1,1},{.6,.4}},
        {{0,1,1},{0,-1,1},{.7,.9}},
        {{99,99,99},{0,-1,1},{1,1}}}, {0,1,2},0});
    scene.nodes.push_back({"mesh",-1,Mat4{},{0}});
    return scene;
}
void verify_tree(const PackedScene& p) {
    if (p.triangles.empty()) {check(p.nodes.empty(),"empty scene has no tree sentinel");return;}
    check(!p.nodes.empty(),"root exists");
    std::vector<unsigned> used(p.triangles.size());
    std::vector<unsigned> nodes(p.nodes.size());
    struct Item {int id;unsigned depth;};
    std::vector<Item> pending{{0,1}};
    while (!pending.empty()) {
        auto item=pending.back();pending.pop_back();
        check(item.depth<=63,"bounded BVH depth");
        check(item.id>=0 && static_cast<std::size_t>(item.id)<nodes.size(),"valid node index");
        auto id=static_cast<std::size_t>(item.id);
        check(++nodes[id]==1,"node reachable exactly once");
        const auto& n=p.nodes[id];
        check(n.lo.x<n.hi.x && n.lo.y<n.hi.y && n.lo.z<n.hi.z,"padded box has volume");
        if (n.count>0) {
            check(n.count<=4 && n.left==-1 && n.right==-1,"well-formed leaf");
            check(n.first>=0 && static_cast<std::size_t>(n.first+n.count)<=used.size(),"leaf span valid");
            for (int i=n.first;i<n.first+n.count;++i) {
                check(++used[static_cast<std::size_t>(i)]==1,"nonoverlapping spans");
                for (auto point:p.triangles[static_cast<std::size_t>(i)].p)
                    check(contains(n,point),"leaf contains packed vertex");
            }
        } else {
            check(n.count==0 && n.left>=0 && n.right>=0 && n.left!=n.right &&
                  static_cast<std::size_t>(n.left)<p.nodes.size() &&
                  static_cast<std::size_t>(n.right)<p.nodes.size(),"well-formed branch");
            for (int child:{n.left,n.right}) {
                const auto& c=p.nodes[static_cast<std::size_t>(child)];
                check(contains(n,c.lo) && contains(n,c.hi),"parent encloses child bounds");
                pending.push_back({child,item.depth+1});
            }
        }
    }
    check(std::all_of(used.begin(),used.end(),[](unsigned n){return n==1;}),"all triangles visited");
    check(std::all_of(nodes.begin(),nodes.end(),[](unsigned n){return n==1;}),"all nodes visited");
}
bool same(const PackedScene& a,const PackedScene& b) {
    if (a.triangles.size()!=b.triangles.size() || a.nodes.size()!=b.nodes.size()) return false;
    for (std::size_t i=0;i<a.triangles.size();++i) {
        const auto& x=a.triangles[i]; const auto& y=b.triangles[i];
        if (x.material!=y.material) return false;
        for(int j=0;j<3;++j) if(!equal(x.p[j],y.p[j]) || !equal(x.n[j],y.n[j])
            || x.uv[j].x!=y.uv[j].x || x.uv[j].y!=y.uv[j].y) return false;
    }
    for (std::size_t i=0;i<a.nodes.size();++i) {
        const auto& x=a.nodes[i];const auto& y=b.nodes[i];
        if(!equal(x.lo,y.lo)||!equal(x.hi,y.hi)||x.left!=y.left||
           x.right!=y.right||x.first!=y.first||x.count!=y.count) return false;
    }
    return true;
}
} // namespace

int main() {
    try {
        auto scene=basic();
        scene.nodes[0].parent=1;
        scene.nodes[0].local.m[0]=2;scene.nodes[0].local.m[5]=3;
        scene.nodes.push_back({"parent",-1,translation({4,5,6}),{}});
        auto packed=pack_scene(scene);
        check(packed.triangles.size()==1 && packed.materials.size()==1,"world triangle and material");
        const auto& t=packed.triangles.front();
        check(near(t.p[0],{4,5,6})&&near(t.p[1],{6,5,6})&&near(t.p[2],{4,8,7}),"forward hierarchy and nonuniform scale");
        check(near(t.n[0],{0,-1/std::sqrt(10.),3/std::sqrt(10.)}),"normal inverse transpose");
        check(t.material==0 && packed.materials[0].texture==-1,"surface links, texture pending");
        check(near(packed.materials[0].base_color,{.2,.4,.6}) &&
              std::abs(packed.materials[0].metallic-.25f)<1e-6f &&
              std::abs(packed.materials[0].roughness-.7f)<1e-6f,"surface factors");
        check(std::abs(t.uv[2].x-.7f)<1e-6f && std::abs(t.uv[2].y-.9f)<1e-6f,"UV preserved");
        auto view=packed.view();
        check(view.node_count==1 && view.triangle_count==1 && view.triangles==packed.triangles.data(),"view layout");
        verify_tree(packed);
        check(packed.nodes[0].hi.x<7,"unused vertex excluded from bounds");

        // Mirrored transforms retain consistent outward winding and UV pairing.
        scene.nodes[0].local.m[0]=-2;
        auto mirrored=pack_scene(scene);
        const auto& mt=mirrored.triangles.front();
        check(near(mt.p[1],{4,8,7}) && near(mt.p[2],{2,5,6}),"mirrored winding");
        check(std::abs(mt.uv[1].x-.7f)<1e-6f,"mirrored corner attributes");
        check(dot(cross(d(mt.p[1])-d(mt.p[0]),d(mt.p[2])-d(mt.p[0])),d(mt.n[0]))>0,"outward normal orientation");

        scene.nodes[0].local.m[0]=2;scene.nodes[0].local.m[10]=0;
        check(near(pack_scene(scene).triangles.front().n[0],{0,0,1}),"singular normal fallback");
        scene.nodes[0].local.m[10]=1;
        scene.meshes[0].vertices[0].normal={};
        check(near(pack_scene(scene).triangles.front().n[0],{0,-1/std::sqrt(10.),3/std::sqrt(10.)}),"zero normal fallback");
        scene.meshes[0].indices.insert(scene.meshes[0].indices.end(),{0,0,1});
        check(pack_scene(scene).triangles.size()==1,"degenerate face skipped");
        scene.nodes[0].local.m[0]=scene.nodes[0].local.m[5]=scene.nodes[0].local.m[10]=0;
        auto collapsed=pack_scene(scene);
        check(collapsed.triangles.empty(),"collapse after world transform skipped");
        verify_tree(collapsed);

        auto coincident=basic();
        coincident.nodes[0].local=translation({1e8-1,1e8-1,1e8-1});
        check(pack_scene(coincident).triangles.empty(),"collapse after float conversion skipped");
        verify_tree(pack_scene(Scene{}));
        auto many=basic();many.nodes.clear();
        for (int i=0;i<53;++i) {
            const int shuffled=(i*17)%53;
            many.nodes.push_back({"inst",-1,translation({double(shuffled),double(shuffled%5),0}),{0}});
        }
        auto tree=pack_scene(many);
        check(tree.triangles.size()==53,"multiple instances flattened");
        verify_tree(tree);
        check(same(tree,pack_scene(many)),"same scene yields exactly same ordering and bounds");
        std::vector<unsigned> found(53);
        for (const auto& tri:tree.triangles)
            ++found[static_cast<unsigned>(tri.p[0].x)];
        check(std::all_of(found.begin(),found.end(),[](unsigned n){return n==1;}),"in-place permutation preserves all triangles");

        // Stable sorting ties remain deterministic in original order even when
        // all centroids coincide; use per-triangle UV values as observable tags.
        auto ties=basic(); ties.meshes[0].vertices.clear(); ties.meshes[0].indices.clear();
        for (unsigned i=0;i<32;++i) {
            auto j=static_cast<std::uint32_t>(ties.meshes[0].vertices.size());
            ties.meshes[0].vertices.insert(ties.meshes[0].vertices.end(),{
                {{0,0,0},{0,0,1},{double(i),0}},
                {{1,0,0},{0,0,1},{double(i),0}},
                {{0,1,0},{0,0,1},{double(i),0}}});
            ties.meshes[0].indices.insert(ties.meshes[0].indices.end(),{j,j+1,j+2});
        }
        auto equal_centroids=pack_scene(ties);
        for (unsigned i=0;i<32;++i)
            check(equal_centroids.triangles[i].uv[0].x==static_cast<float>(i),"stable ties");
        verify_tree(equal_centroids);

        auto bad=basic();bad.nodes[0].local.m[12]=1e9;
        rejects([&]{(void)pack_scene(bad);},"reject numeric position overflow before float cast");
        bad=basic();bad.meshes[0].vertices[0].uv.x=1e7;
        rejects([&]{(void)pack_scene(bad);},"reject UV outside supported range");
        bad=basic();bad.nodes[0].parent=0;
        rejects([&]{(void)pack_scene(bad);},"reject native invalid hierarchy");
        bad=basic();bad.meshes[0].indices[0]=999;
        rejects([&]{(void)pack_scene(bad);},"reject native invalid vertex index");
        bad=basic();bad.meshes[0].indices.assign(3000,0);bad.nodes[0].meshes.assign(1001,0);
        rejects([&]{(void)pack_scene(bad);},"budget counts triangles before degeneracy");
        std::cout<<"rt scene: "<<checks<<" checks passed\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
