#include "meshyni/reference_fit.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <string>

using namespace meshyni;
using namespace meshyni::ref;
namespace {
void require(bool b,const char* why){if(!b){std::cerr<<"FAIL: "<<why<<"\n";std::exit(1);}}
bool close(double a,double b,double eps=1e-9){return std::abs(a-b)<=eps;}
template<class F> void rejects(F f){bool threw=false;try{f();}catch(const std::invalid_argument&){threw=true;}require(threw,"expected invalid_argument");}
constexpr double pi=3.14159265358979323846;
CalibratedCamera cam(double yaw,bool ortho=false){
    CalibratedCamera c{};c.pose.position={4*std::sin(yaw),0,4*std::cos(yaw)};c.pose.target={};c.pose.up={0,1,0};
    c.projection=ortho?Projection::orthographic:Projection::perspective;c.width=100;c.height=88;c.cx=48;c.cy=42;c.fx=ortho?14:54;c.fy=ortho?15:58;c.near_m=.1;c.far_m=10;
    return c;
}
// Analytic fixture cameras rotate only about Y. Do not project synthetic observations with production API.
Vec2 oracle(Vec3 p,double yaw,bool ortho=false){
    const double u=p.x*std::cos(yaw)-p.z*std::sin(yaw),d=4-p.x*std::sin(yaw)-p.z*std::cos(yaw);
    return {48+(ortho?14*u:54*u/d),42-(ortho?15*p.y:58*p.y/d)};
}
Mesh square(){
    Mesh m;for(Vec3 p:std::vector<Vec3>{{-1,-1,0},{1,-1,0},{1,1,0},{-1,1,0}})m.vertices.push_back({p});m.indices={0,1,2,0,2,3};return m;
}
}
int main(int argc,char** argv){
    std::vector<Vec3> p{{-.8,-.5,0},{.6,-.4,.1},{-.2,.9,-.4},{.3,.4,.7},{-.5,.1,.25},{.7,.2,-.3}};
    std::vector<double> yaw{0,pi/2,pi/4};std::vector<CalibratedCamera> cams{cam(yaw[0]),cam(yaw[1],true),cam(yaw[2])};
    Similarity truth{1.23,{.17,-.12,.24}};std::vector<Observation> obs;for(std::size_t i=0;i<p.size();++i){
        Vec3 world=p[i]*truth.scale+truth.translation;
        for(std::size_t j=0;j<3;++j){auto u=oracle(world,yaw[j],j==1);auto pred=project(cams[j],world);require(pred&&close(pred->pixel.x,u.x)&&close(pred->pixel.y,u.y),"independent camera projection");
            obs.push_back({i,j,u,i%2==0?1.0:.5,j==2});}
    }
    obs.push_back({2,1,{999,999},0,false});
    auto fit=fit_similarity(p,cams,obs);
    require(fit.converged&&fit.iterations<=24,"solver convergence");
    require(close(fit.transform.scale,truth.scale,1e-6)&&close(fit.transform.translation.x,.17,1e-6)&&close(fit.transform.translation.y,-.12,1e-6)&&close(fit.transform.translation.z,.24,1e-6),"known metric alignment");
    require(fit.errors.training.used==12&&fit.errors.training.excluded==1&&fit.errors.held_out.used==6&&fit.errors.held_out.rms_px<.001,"held-out independent camera below pixel threshold");
    auto repeat=fit_similarity(p,cams,obs);require(repeat.transform.scale==fit.transform.scale&&repeat.transform.translation.x==fit.transform.translation.x,"deterministic solution");
    auto bad=obs;for(auto& o:bad)if(o.held_out)o.pixel.x+=11;
    auto hold=fit_similarity(p,cams,bad);require(hold.transform.scale==fit.transform.scale&&hold.transform.translation.x==fit.transform.translation.x&&close(hold.errors.held_out.rms_px,11),"held-out perturbation changes metric but not fit");
    bad=obs;bad[0].held_out=true;rejects([&]{fit_similarity(p,cams,bad);});
    std::vector<Observation> flat;for(const auto& x:obs)if(x.camera==1)flat.push_back(x);
    rejects([&]{fit_similarity(p,cams,flat);});
    auto behind=cams[0];behind.pose.target={0,0,10};require(!project(behind,p[0]),"camera depth clip");
    auto obsclip=measure_landmarks({{0,0,6}},{cams[0]},{{0,0,{},1}},{});require(obsclip.training.used==0&&std::isnan(obsclip.training.rms_px)&&!obsclip.per_observation[0].pixels,"unprojectable explicit");
    auto options=FitOptions{};options.max_scale=1.1;auto limited=fit_similarity(p,cams,obs,options);require(close(limited.transform.scale,1.1)&&limited.errors.training.rms_px>.01,"upper bound obeyed, nonzero residual");
    auto mm=measure_landmarks({{0,0,0}},{cams[0]},{{0,0,{48.54,42},1}},{});require(close(*mm.per_observation[0].plane_mm,40)&&close(*mm.per_observation[0].pixels,.54),"transverse mm using predicted calibrated depth");
    auto m=square();auto c=cam(0,true);c.fx=c.fy=4;c.width=c.height=16;c.cx=c.cy=8;
    auto mask=rasterize_silhouette(m,c);Mask expected{16,16,std::vector<std::uint8_t>(256)};for(int y=4;y<12;++y)for(int x=4;x<12;++x)expected.pixels[16*y+x]=255;
    require(silhouette_iou(mask,expected)==1,"analytic closed silhouette square");
    auto shift=rasterize_silhouette(m,c,{1,{.25,0,0}});require(close(*silhouette_iou(mask,shift),7.0/9),"IoU for one-pixel shift");
    Mask empty{16,16,std::vector<std::uint8_t>(256)};require(!silhouette_iou(empty,empty),"both silhouettes empty is unscorable");
    auto near=c;near.near_m=4.01;require(silhouette_iou(rasterize_silhouette(m,near),empty)==std::nullopt,"near-plane rejection");
    near.near_m=4.25;m.vertices[0].position.z=-.5;m.vertices[3].position.z=-.5;auto half=rasterize_silhouette(m,near);require(half.pixels[8*16+4]&&!half.pixels[8*16+11],"near-plane triangle clipping");
    auto d=point_surface_mm({{0,0,.003},{1.004,0,0},{1.003,1.004,0}},square());require(close(d[0],3)&&close(d[1],4)&&close(d[2],5),"known surface distances in mm: face, edge, vertex");
    auto broken=square();broken.indices[0]=999;rejects([&]{rasterize_silhouette(broken,c);});
    auto invalid=cam(0);invalid.pose.up={0,0,2};rejects([&]{project(invalid,{});});
    // Original asymmetric pyramid: a local brow/ridge displacement, not a global similarity.
    std::vector<Vec3> bp{{-.9,-.6,-.6},{.8,-.6,-.6},{.7,-.6,.6},{-.8,-.6,.7},{.05,.3,.04}};
    std::vector<Vec3> basis(bp.size());basis[4]={.04,.4,.08};const double coeff=.68;
    auto world=bp;for(std::size_t i=0;i<bp.size();++i)world[i]=bp[i]+basis[i]*coeff;
    std::vector<Observation> shape_obs;for(std::size_t i=0;i<bp.size();++i)for(std::size_t j=0;j<cams.size();++j)
        shape_obs.push_back({i,j,oracle(world[i],yaw[j],j==1),1,j==2});
    auto shaped=fit_shape(bp,basis,cams,shape_obs);require(shaped.converged&&close(shaped.coefficient,coeff,1e-8)&&
        shaped.errors.held_out.rms_px<.001,"constrained local surface recovery");
    auto edited=shape_obs;for(auto& x:edited)if(x.held_out)x.pixel.y-=6;
    auto altered=fit_shape(bp,basis,cams,edited);require(shaped.coefficient==altered.coefficient&&
        close(altered.errors.held_out.rms_px,6),"local fit independent held-out residual");
    Mesh pyramid;for(auto a:bp)pyramid.vertices.push_back({a});
    pyramid.indices={0,2,1,0,3,2,0,1,4,1,2,4,2,3,4,3,0,4};
    Mesh fitted=pyramid,known=pyramid;
    for(std::size_t i=0;i<bp.size();++i){fitted.vertices[i].position=shaped.positions[i];known.vertices[i].position=world[i];}
    auto before_dist=point_surface_mm({world.back()},pyramid)[0],after_dist=point_surface_mm({world.back()},fitted)[0];
    auto target_mask=rasterize_silhouette(known,cams[2]);
    const double iou0=*silhouette_iou(rasterize_silhouette(pyramid,cams[2]),target_mask),iou1=*silhouette_iou(rasterize_silhouette(fitted,cams[2]),target_mask);
    require(before_dist>200&&after_dist<.001&&iou0<.99&&close(iou1,1),"held-out shape fidelity measures improve");
    require(bp[4].y==.3&&shaped.positions[0].x==bp[0].x,"original and uninfluenced anchors unchanged");
    rejects([&]{fit_shape(bp,std::vector<Vec3>(bp.size()),cams,shape_obs);});
    if(argc==2&&std::string(argv[1])=="--svg"){
        const auto initial=rasterize_silhouette(pyramid,cams[2]),finalmask=rasterize_silhouette(fitted,cams[2]);
        std::cout<<R"(<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1020 418' role='img' aria-label='Held-out validation of an authored ridge displacement'>
<rect width='1020' height='418' fill='#111b29'/><g font-family='system-ui,sans-serif' fill='#edf2f2'>
<text x='32' y='36' font-size='14' fill='#8ae2c9'>MESHYNI  /  REFERENCE MEASUREMENT</text>
<text x='32' y='77' font-size='32' font-weight='bold'>Fitting a local silhouette</text>
<text x='32' y='106' font-size='17' fill='#b6c1d3'>Front + profile drive the edit. This oblique view is withheld from the solver.</text>)";
        const Mask* drawn[]={&initial,&target_mask,&finalmask};
        const char* titles[]={"Initial mesh","Reference silhouette","Fitted mesh"};
        for(int panel=0;panel<3;++panel){
            int ox=32+panel*326;
            std::cout<<"<rect x='"<<ox<<"' y='128' width='307' height='218' rx='9' fill='#1d2a39'/><text x='"<<ox+16<<"' y='156' font-size='18'>"<<titles[panel]<<"</text>";
            const auto& k=*drawn[panel];
            for(int yy=0;yy<k.height;++yy)for(int xx=0;xx<k.width;++xx)if(k.pixels[std::size_t(yy)*k.width+xx])
                std::cout<<"<rect x='"<<ox+153+(xx-48)*6<<"' y='"<<250+(yy-42)*6<<"' width='6' height='6' fill='"<<(panel==0?"#eebd74":"#8ae2c9")<<"'/>";
            std::cout<<"<text x='"<<ox+16<<"' y='330' font-size='15' fill='#b6c1d3'>"; if(panel==1)std::cout<<"Synthetic target"; else std::cout<<"IoU "<<std::fixed<<std::setprecision(3)<<(panel==0?iou0:iou1); std::cout<<"</text>";
        }
        std::cout<<R"(<text x='32' y='380' font-size='19'>Apex distance to mesh: )"<<std::fixed<<std::setprecision(3)<<before_dist<<" mm before  /  "<<after_dist<<R"( mm after</text>
<text x='32' y='404' font-size='13' fill='#b6c1d3'>Original synthetic ridge, 5 landmarks and a single bounded shape channel. Not an accuracy claim for real photos.</text></g></svg>)";
        return 0;
    }
    std::cout<<"Local ridge fit: held-out silhouette "<<iou0<<" => "<<iou1<<", apex surface error "<<before_dist<<" => "<<after_dist
             <<" mm; recovered coefficient "<<shaped.coefficient<<" held-out RMS "<<shaped.errors.held_out.rms_px<<" px.\n";
    std::cout<<"P3.5C pass: train RMS "<<fit.errors.training.rms_px<<" px, held-out RMS "<<fit.errors.held_out.rms_px
             <<" px, held-out +11 px => "<<hold.errors.held_out.rms_px<<" px, scale "<<fit.transform.scale
             <<", translation ("<<fit.transform.translation.x<<","<<fit.transform.translation.y<<","<<fit.transform.translation.z
             <<") m, iterations "<<fit.iterations<<", silhouette IoU 1 / shifted "<<*silhouette_iou(mask,shift)
             <<", transverse 40 mm, surface 3/4/5 mm.\n";
}
