#include "meshyni/obj.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs=std::filesystem;
using namespace meshyni;
namespace {
void check(bool ok,const std::string& message){if(!ok)throw std::runtime_error(message);}
void near(double a,double b){check(std::abs(a-b)<1e-9,"numeric mismatch");}
struct Tmp {
    fs::path root=fs::temp_directory_path()/("meshyni-obj-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Tmp(){check(fs::create_directory(root),"temp directory unavailable");}
    ~Tmp(){std::error_code ec;fs::remove_all(root,ec);}
};
void write(const fs::path& p,const std::string& content){
    std::ofstream out(p,std::ios::binary);out<<content;out.close();check(bool(out),"fixture write failed");
}
void rejected(const fs::path& p,const std::string& content,const std::string& message){
    write(p,content);
    try{(void)import_obj(p);}catch(const std::exception& e){
        check(std::string(e.what()).find(message)!=std::string::npos,"unexpected rejection: "+std::string(e.what()));return;}
    throw std::runtime_error("malformed fixture was accepted: "+message);
}
}
int main(){try{
    Tmp tmp;const auto d=tmp.root/"asset";fs::create_directories(d/"mat"/"tex");const auto f=d/"check.obj";
    // Test from generated fixtures, not the working directory or user files.
    write(d/"mat"/"tex"/"t.ppm","P3\n1 1\n255\n255 255 255\n");
    write(d/"mat"/"sample.mtl","newmtl copper\nKd 0.3 0.4 0.5\nNs 6\nmap_Kd tex/t.ppm\nnewmtl jade\nPm .2\nPr .7\n");
    const std::string v="v 0 0 0\nv 2 0 0\nv 0 2 0\n";
    write(f,"mtllib mat/sample.mtl\no pyramid\ng deck\n"+v+
      "vt .1 .2\nvt .3 .4 0\nvt .5 .6\nvn 0 0 2\nusemtl copper\nf -3/-3/-1 -2/-2/-1 -1/-1/-1\n"
      "usemtl jade\nf 1//1 2//1 3//1\no behind\nv -2 0 0 2\nf 4 1 3\n");
    auto s=import_obj(f);validate_scene(s);
    check(s.meshes.size()==3 && s.nodes.size()==3,"object/group/material splits");
    check(s.nodes[1].parent==0 && s.nodes[1].meshes.size()==2 && s.nodes[2].parent==-1,"hierarchy");
    auto& m=s.materials[s.meshes[0].material];check(m.name=="copper","material name");near(m.base_color.y,.4);near(m.roughness,.5);
    check(m.base_color_texture=="mat/tex/t.ppm","texture-relative metadata");near(s.materials[s.meshes[1].material].metallic,.2);
    near(s.meshes[0].vertices[1].uv.x,.3);near(s.meshes[0].vertices[2].normal.z,1);near(scene_bounds(s).min.x,-1);

    const std::string concave="v 0 0 0\nv 2 0 0\nv 2 2 0\nv 1 1 0\nv 0 2 0\n";
    for(bool reversed:{false,true}){
        write(f,concave+(reversed?"f 5 4 3 2 1\n":"f 1 2 3 4 5\n"));auto a=import_obj(f);
        auto& mesh=a.meshes.at(0);check(mesh.indices.size()==9 && mesh.vertices.size()==5,"concave ear clipping");
        double area=0;for(size_t i=0;i<9;i+=3){auto q=mesh.vertices[mesh.indices[i]].position;
            auto signed_area=cross(mesh.vertices[mesh.indices[i+1]].position-q,mesh.vertices[mesh.indices[i+2]].position-q).z/2;
            check(reversed?signed_area<0:signed_area>0,"inverted ear");area+=signed_area;}
        near(area,reversed?-3.:3.);
    }
    const std::string tilted=v+"v 0 0 2\n";const std::string two="f 1 2 3\nf 1 4 2\n";
    write(f,tilted+"s on\n"+two);auto smooth=import_obj(f).meshes.at(0);
    check(smooth.vertices.size()==4,"smoothed positions reused");near(smooth.vertices[0].normal.z,std::sqrt(.5));
    near(smooth.vertices[0].normal.y,std::sqrt(.5));
    write(f,tilted+"s off\n"+two);check(import_obj(f).meshes.at(0).vertices.size()==6,"flat face separation");
    rejected(f,v+"f 1 2 0\n",":4: invalid OBJ index");
    rejected(f,v+"f 1 2 -4\n",":4: index out of bounds");
    rejected(f,v+"f 1 2 3/\n","empty index");
    rejected(f,v+"vn 0 1 0\nf 1 2 3//1\n","mixed face formats");
    rejected(f,v+"f 1 2 2\n",":4:");
    rejected(f,"v 1 nan 0\n","invalid number"); rejected(f,"v .2oops 1 0\n","invalid number");
    rejected(f,v+"curv 1 2\n","unsupported OBJ directive");
    rejected(f,tilted+"f 1 2 4 3\n","non-planar polygon");
    rejected(f,concave+"f 1 3 5 2 4\n",":6:");
    rejected(f,v+"usemtl missing\nf 1 2 3\n","undefined material");
    rejected(f,"mtllib ../outside.mtl\n","parent traversal");
    rejected(f,"mtllib /absolute\n","relative resource path");
    rejected(f,"mtllib nowhere.mtl\n","not a regular file");
    write(tmp.root/"outside.mtl","newmtl other\n");fs::create_symlink(tmp.root/"outside.mtl",d/"link.mtl");
    rejected(f,"mtllib link.mtl\n","escapes OBJ directory");
    write(d/"mat"/"bad.mtl","newmtl A\nKd -1 0 0\n");
    rejected(f,"mtllib mat/bad.mtl\n","bad.mtl:2:");
    write(d/"mat"/"bad.mtl","newmtl A\nmap_Kd missing.png\n");rejected(f,"mtllib mat/bad.mtl\n","missing base-color texture");
    write(d/"mat"/"bad.mtl","newmtl A\nd .4\n");rejected(f,"mtllib mat/bad.mtl\n","transparency unsupported");
    std::cout<<"OBJ import, MTL, hierarchy, winding, normals, paths and rejection checks passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
