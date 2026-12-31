#!/usr/bin/env python3
"""Black-box precision-modeling acceptance checks. Python stdlib, temporary files, no GPU."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import shutil
import tempfile
import time
import sys
try:
    import resource
except ImportError:  # Pure CLI fixtures also run without Unix process counters.
    resource = None


def require(value, message):
    if not value:
        raise AssertionError(message)


def ndot(a,b): return sum(x*y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def tris(mesh):
    idx=mesh["indices"]
    require(len(idx)%3==0,"bad triangle index count")
    return [idx[i:i+3] for i in range(0,len(idx),3)]
def pos(mesh): return [tuple(v["position"]) for v in mesh["vertices"]]
def only(path): return json.loads(path.read_text())["meshes"][0]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def oracle(mesh,closed=False):
    # Do not use implementation normals/edge IDs/volume result. Weld only equal positions.
    pts=pos(mesh); faces=tris(mesh); edges=Counter(); undirected=Counter(); area=volume=longest=0
    for tri in faces:
        require(all(0<=i<len(pts) for i in tri),"index out of range")
        a,b,c=(pts[i] for i in tri)
        require(all(math.isfinite(x) for p in (a,b,c) for x in p),"nonfinite position")
        cr=cross(sub(b,a),sub(c,a)); A=math.sqrt(ndot(cr,cr))*.5
        require(A>1e-14,"degenerate face in positive-volume object")
        area+=A; volume+=ndot(a,cross(b,c))/6
        for v,w in ((a,b),(b,c),(c,a)):
            edges[v,w]+=1; undirected[tuple(sorted((v,w)))]+=1
            longest=max(longest,math.dist(v,w))
    if closed:
        require(all(n==2 for n in undirected.values()) and all(n==1 and edges[w,v]==1 for (v,w),n in edges.items()),"independent edge incidence mismatch")
    return dict(triangles=len(faces),signed_volume_m3=volume,surface_area_m2=area,max_edge_m=longest)


def plane():
    # A 2m square in XZ, counterclockwise when viewed from above, shared position/UV indices.
    mesh=dict(name="Independent square",material=0,vertices=[
        dict(position=[x,0,z],normal=[0,1,0],uv=[(x+1)/2,(1-z)/2])
        for x,z in ((-1,-1),(-1,1),(1,1),(1,-1))],indices=[0,1,2,0,2,3])
    id4=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
    return dict(format="meshyni.scene",version=1,units="meters",handedness="right",up_axis="+Y",matrix_layout="column-major",
                materials=[dict(name="Chalk",base_color=[.83,.81,.77],metallic=0,roughness=.8,base_color_texture="")],
                meshes=[mesh],nodes=[dict(name="Surface",parent=-1,local=id4,meshes=[0])],
                camera=dict(position=[2,3,3],target=[0,0,0],up=[0,1,0],fov_y_degrees=45),
                light=dict(direction=[1,-1,0],color=[1,1,1],intensity=3))


def twice(a,b,c): return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
def overlap(A,B):
    # Positive-area triangle intersection using half-plane polygon clipping (touches have zero area).
    poly=A[:]
    for s,e in zip(B,B[1:]+B[:1]):
        out=[]
        for p,q in zip(poly,poly[1:]+poly[:1]):
            dp,dq=twice(s,e,p),twice(s,e,q)
            if dp>=0: out.append(p)
            if (dp>0 and dq<0) or (dp<0 and dq>0):
                t=dp/(dp-dq);out.append(tuple(x+t*(y-x) for x,y in zip(p,q)))
        poly=out
    return abs(sum(p[0]*q[1]-q[0]*p[1] for p,q in zip(poly,poly[1:]+poly[:1])))*.5


def wire_comparison(items, destination):
    """Compact painter-sorted engineering diagrams directly from independently reopened meshes."""
    import html
    cells=[]
    for idx,(name,mesh,focus_m) in enumerate(items):
        points=pos(mesh);tris0=tris(mesh)
        # Fixed 3/4 orthographic basis. World-space vectors, not scene normals.
        right=(.80,0,-.60);up=(-.36,.80,-.48);view=(.48,.60,.64)
        xy=[(ndot(p,right),ndot(p,up),ndot(p,view)) for p in points]
        lo=[min(p[k] for p in xy) for k in (0,1)];hi=[max(p[k] for p in xy) for k in (0,1)]
        scale=178/max(hi[k]-lo[k] for k in range(2));cx=sum((lo[0],hi[0]))/2;cy=sum((lo[1],hi[1]))/2
        def uv(ix):return f"{108+scale*(xy[ix][0]-cx):.2f},{126-scale*(xy[ix][1]-cy):.2f}"
        polys=[]
        for face in tris0:
            a,b,c=[points[i] for i in face];norm=cross(sub(b,a),sub(c,a));ll=math.sqrt(ndot(norm,norm))
            if ndot(view,norm)<=0 or ll==0:continue
            lum=max(0,ndot(norm,(.18,.93,.32))/ll)
            base=80+int(85*lum)
            polys.append((sum(xy[i][2] for i in face),f'<polygon points="{" ".join(map(uv,face))}" fill="rgb({base//2},{base},{min(255,base+33)})"/>'))
        count=f"{len(tris0):,} triangles";stroke=0.28 if len(tris0)>500 else .9
        cells.append(f'<g transform="translate({idx*216},0)"><text x="108" y="22">{html.escape(name)}</text><g stroke="#15333e" stroke-width="{stroke}" stroke-linejoin="round">'+"".join(z for _,z in sorted(polys))+
                     f'</g><text x="108" y="230" fill="#a9bac2" font-size="12">{count} · {html.escape(focus_m)}</text></g>')
    w=216*len(cells);destination.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} 250" width="{w}" height="250"><rect width="100%" height="100%" fill="#12212b"/><g font-family="sans-serif" fill="#edf4f4" font-size="14" text-anchor="middle">'+
                                          "".join(cells)+'</g></svg>\n')


def refspec(dx=0,dy=0):
    # Analytic orthographic camera axes, not obtained from the engine. Third camera is NEVER fit.
    pts=[[-.6,-.3,0],[.2,.4,.7],[-.1,.8,-.4],[.85,-.3,.1]]
    cameras=[dict(position=p,target=[0,0,0],up=[0,1,0],projection="orthographic",width=600,height=400,fx=110,fy=90,cx=271,cy=207)
             for p in ([0,0,5],[5,0,0],[4,0,4])]
    obs=[]
    for i,p in enumerate(pts):
        x,y,z=(1.28*s+t for s,t in zip(p,[.32,-.12,.47]))
        for ci,X in enumerate((x,-z,(x-z)/math.sqrt(2))):
            hold=ci==2
            obs.append(dict(point=i,camera=ci,pixel=[271+110*X+(dx if hold else 0),207-90*y+(dy if hold else 0)],held_out=hold))
    return dict(points=pts,cameras=cameras,observations=obs)


def run(binary,report,sections,keep=None):
    checks={}; calls=[]; failures={}; elapsed=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="meshyni-p35-qa-") as temp:
        d=Path(temp); P=lambda n:d/(n+".json")
        def put(p,j): p.write_text(json.dumps(j,allow_nan=False));return p
        def cmd(*args,ok=True):
            args=list(map(str,args));t0=time.monotonic();r=subprocess.run([str(binary),*args],cwd=d,text=True,capture_output=True,timeout=40)
            calls.append(dict(args=[s.replace(str(d)+"/","") for s in args],returncode=r.returncode,wall_ms=round((time.monotonic()-t0)*1000,2)))
            require((r.returncode==0 if ok else r.returncode>0),f"{args[0]} unexpected exit {r.returncode}: {r.stderr[-700:]} {r.stdout[-200:]}")
            return r.stdout
        def reopen(p): cmd("inspect",p);return only(p)
        def rejection(args):
            p=P("must_not_exist");cmd(*args,p,ok=False);require(not p.exists(),"failed edit emitted a file")
        def geometry():
            cmd("model-box",P("A"),0,0,0,2,2,2);cmd("model-box",P("B"),1,1,1,3,3,3)
            orig=[sha(P(n)) for n in ("A","B")];measures={}
            for op,vol,area in (("union",15,42),("intersection",1,6),("difference",7,24)):
                p=P("bool_"+op);cmd("model-boolean",P("A"),P("B"),op,p)
                m=oracle(reopen(p),True);top=json.loads(cmd("model-topology",p,0))
                require(abs(m["signed_volume_m3"]-vol)<1e-7 and abs(m["surface_area_m2"]-area)<1e-7,"independent volume/area mismatch for "+op)
                require(top["closed_oriented"] and abs(top["signed_volume"]-vol)<1e-7,"reported topology inconsistent")
                measures[op]=m
            cmd("model-box",P("far"),5,5,5,6,6,6)
            cmd("model-boolean",P("A"),P("far"),"intersection",P("empty"));require(not json.loads(P("empty").read_text())["meshes"],"empty intersection not empty")
            rejection(("model-boolean",P("A"),P("B"),"bogus"))
            rejection(("model-boolean",P("A"),square,"union"))
            cmd("model-box",P("touch_corner"),2,2,2,4,4,4);rejection(("model-boolean",P("A"),P("touch_corner"),"union"))
            sentinel=P("sentinel");sentinel.write_bytes(b"existing user result");cmd("model-boolean",P("A"),P("B"),"union",sentinel,ok=False)
            require(sentinel.read_bytes()==b"existing user result","existing output clobbered")
            require(orig==[sha(P(n)) for n in ("A","B")],"input altered")
            beveled=P("bevel");cmd("model-bevel-box",P("A"),0,.16,beveled);b=reopen(beveled);bev=oracle(b,True)
            require(0<bev["signed_volume_m3"]<8 and all(abs(min(v[k] for v in pos(b)))<1e-9 and abs(max(v[k] for v in pos(b))-2)<1e-9 for k in range(3)),"bevel volume/bounds")
            require(json.loads(cmd("model-intersections",beveled,0))["intersections"]==0,"beveled box self-intersects")
            measures["beveled_box"]=bev
            return measures
        square=put(P("plane"),plane());original=sha(square)
        def sculpt():
            cmd("model-refine",square,0,.72,P("refined"));m=reopen(P("refined"));r=oracle(m)
            err=max(abs(y) for x,y,z in pos(m));require(err<1e-10 and r["max_edge_m"]<=.72+1e-10 and abs(r["surface_area_m2"]-4)<1e-9,"refinement departed from square")
            cmd("model-brush",square,0,-1,0,-1,.5,.16,P("brushed"));b=pos(reopen(P("brushed")));require(math.dist(b[0],[-1,.16,-1])<1e-8 and b[1:]==pos(only(square))[1:],"brush falloff/orientation")
            cmd("model-subdivide",square,0,1,P("subdiv"));s=reopen(P("subdiv"));sv=pos(s)
            require(len(tris(s))==8 and min(math.dist(p,[-.75,0,-.75]) for p in sv)<1e-9 and min(math.dist(p,[0,0,0]) for p in sv)<1e-9,"Catmull-Clark square did not preserve expected symmetry/boundary")
            rejection(("model-refine",square,0,-1));require(sha(square)==original,"source square modified")
            rig=Path(__file__).resolve().parents[1]/"examples"/"p3_demo"/"beacon_bot.glb"
            h=sha(rig);rig_info=json.loads(cmd("rig-inspect",rig));rejection(("model-refine",rig,0,.2))
            require(sha(rig)==h and rig_info["joint_count"]==16 and rig_info["morph_target_count"]>0,"static edit did not protect rig source")
            return {"rig_source_preserved":True,"refine":r,"max_plane_error_m":err,"brush_center_offset_m":b[0][1],"subdivision_triangles":len(tris(s))}
        def reference():
            fits=[]
            for i,(dx,dy) in enumerate(((0,0),(3,4))):
                p=put(P("reference"+str(i)),refspec(dx,dy));fit=json.loads(cmd("model-reference-fit",p))
                require(abs(fit["scale"]-1.28)<1e-6 and math.dist(fit["translation"],[.32,-.12,.47])<1e-6,"known fit not recovered")
                require(fit["training"]["rms_px"]<.001 and fit["training"]["used"]==8 and fit["held_out"]["used"]==4,"training/held-out counts or residual invalid")
                require(abs(fit["held_out"]["rms_px"]-math.hypot(dx,dy))<.001,"held-out perturbation failed")
                fits.append(fit)
            rank=refspec();rank["observations"]=[o for o in rank["observations"] if o["camera"]==0]
            cmd("model-reference-fit",put(P("rank_deficient"),rank),ok=False)
            require(abs(fits[0]["scale"]-fits[1]["scale"])<1e-9 and math.dist(fits[0]["translation"],fits[1]["translation"])<1e-9,"held-out pixels influenced the fit")
            shape=refspec();shape["delta_m"]=[[.04,0,.12],[-.11,.18,0],[.05,.06,-.07],[.1,-.05,.025]]
            expected=[[b+.64*v for b,v in zip(pt,delta)] for pt,delta in zip(shape["points"],shape["delta_m"])]
            for o in shape["observations"]:
                x,y,z=expected[o["point"]];cam=o["camera"];xx=(x,-z,(x-z)/math.sqrt(2))[cam]
                o["pixel"]=[271+110*xx,207-90*y]
            fitted=json.loads(cmd("model-reference-fit",put(P("shape_reference"),shape)))
            shape_err=max(math.dist(w,g) for w,g in zip(expected,fitted["positions"]))
            require(len(fitted["positions"])==len(expected) and shape_err<1e-7 and abs(fitted["coefficient"]-.64)<1e-7 and fitted["held_out"]["rms_px"]<.001,"authored single-channel shape not recovered")
            return dict(single_authored_shape_max_error_mm=1000*shape_err,recovered_shape_coefficient=fitted["coefficient"],training_rms_px=fits[0]["training"]["rms_px"],heldout_clean_rms_px=fits[0]["held_out"]["rms_px"],heldout_perturbed_rms_px=fits[1]["held_out"]["rms_px"],recovered_scale=fits[0]["scale"],translation_m=fits[0]["translation"])
        def surface():
            p=P("atlas");cmd("model-uv-pack",square,0,128,2,p);m=reopen(p)
            require(abs(oracle(m)["surface_area_m2"]-4)<1e-8,"packing distorted world-space square")
            polys=[[m["vertices"][i]["uv"] for i in t] for t in tris(m)]
            require(all(0<=x<=1 for poly in polys for uv in poly for x in uv) and all(twice(*poly)>1e-8 for poly in polys),"atlas is out of bounds/flipped/degenerate")
            ov=max((overlap(a,b) for i,a in enumerate(polys) for b in polys[i+1:]),default=0)
            require(ov<1e-10,"positive-area UV overlap detected")
            # Congruent input triangles must retain angles even if packing rotates or scales them.
            for idx,poly in zip(tris(m),polys):
                w=[m["vertices"][k]["position"] for k in idx]
                k=[math.dist(poly[i],poly[(i+1)%3])/math.dist(w[i],w[(i+1)%3]) for i in range(3)]
                require(max(k)-min(k)<1e-9,"atlas triangle UV distortion")
            rpt=json.loads(cmd("model-uv-inspect",p,0,128))
            require(rpt["valid"] and rpt["overlapping_pairs"]==0 and rpt["flipped"]==0,"reported UV findings disagree with independent geometry")
            dm=[]
            for poly in polys:
                dm.append(min(min(x,1-x,y,1-y) for x,y in poly)*128)
            require(min(dm)>=2-1e-8,"requested atlas gutter not respected")
            # Duplicate a geometric triangle UV chart but keep distinct indices to model an unintended overlap.
            dup=plane();mesh=dup["meshes"][0];v=mesh["vertices"];mesh["vertices"]=[v[i].copy() for i in [0,1,2,0,2,3]];mesh["indices"]=list(range(6))
            for i in range(3):mesh["vertices"][i+3]["uv"]=mesh["vertices"][i]["uv"]
            overlap_file=put(P("overlap"),dup);q=json.loads(cmd("model-uv-inspect",overlap_file,0,128))
            require(not q["valid"] and q["overlapping_pairs"]==1,"unintended overlap undetected")
            return dict(charts=len(polys),independent_overlap_area=ov,reported=rpt,min_outer_padding_texels=min(dm))
        def bake():
            n=12;cases={}
            for tag,mx,mz,hh,cage in (("flat",0,0,.03,.45),("slope",.18,.08,-.03,.45),("miss",0,0,.6,.45)):
                high=plane();hn=(-mx,1.,-mz);den=math.sqrt(ndot(hn,hn));hn=[k/den for k in hn]
                for v in high["meshes"][0]["vertices"]:
                    x,_,z=v["position"];v["position"][1]=mx*x+mz*z+hh;v["normal"]=hn
                h=put(P("raised_"+tag),high);out=d/("bake_"+tag)
                rpt=json.loads(cmd("model-bake-detail",square,0,h,0,n,cage,out))
                require(rpt["covered"]==n*n and rpt["hit"]==(0 if tag=="miss" else n*n),"bake coverage/hit incorrect")
                def read_bin(filename,magic,nchan):
                    raw=(out/filename).read_bytes();header,shape,depth,data=raw.split(b"\n",3)
                    require(header==magic and shape==f"{n} {n}".encode() and depth==b"255" and len(data)==n*n*nchan,"unexpected PNM header/payload")
                    return data
                mask=read_bin("mask.pgm",b"P5",1);require(set(mask)=={127 if tag=="miss" else 255},"invalid encoded mask")
                if tag=="miss":
                    cases[tag]={"missed":rpt["missed"]};continue
                dist=json.loads((out/"displacement_m.json").read_text());require(dist["units"]=="meters" and len(dist["pixels"])==n*n,"invalid displacement metadata/size")
                err=max(abs(v-(mx*(2*((i%n+.5)/n)-1)+mz*(1-2*((i//n+.5)/n))+hh)) for i,v in enumerate(dist["pixels"]))
                rgb=read_bin("normal.ppm",b"P6",3)
                expected=[(.5+.5*k)*255 for k in (hn[0],-hn[2],hn[1])]
                rgberr=max(abs(b-expected[i%3]) for i,b in enumerate(rgb))
                require(err<1e-7 and rgberr<=.51,"signed displacement or tangent-normal deviated from analytic plane")
                cases[tag]={"covered":rpt["covered"],"max_displacement_error_m":err,"max_normal_rgb8_error":rgberr}
            bad=d/"bad_bake";cmd("model-bake-detail",square,0,square,0,12,-.1,bad,ok=False);require(not bad.exists(),"invalid bake left directory")
            return cases
        def relief():
            # Original organic relief (nose and bilateral cheeks) with known continuous truth.
            # A deliberately flat 0.2m cage is baked to this target; no photo likeness is implied.
            # Gaussian center, amplitude in m, sigmas in normalized [-1,+1] coordinates.
            lobes=[(0,.23,.012,.24,.17),(.34,-.05,.006,.30,.35),(-.34,-.05,.006,.30,.35),(0,-.45,.003,.25,.18)]
            def analytic(x,z):
                hh=hx=hz=0
                for cx,cz,amp,sx,sz in lobes:
                    q=amp*math.exp(-.5*(((x-cx)/sx)**2+((z-cz)/sz)**2))
                    hh+=q;hx-=q*(x-cx)/(sx*sx)*10;hz-=q*(z-cz)/(sz*sz)*10
                return hh,hx,hz
            low=plane()
            for v in low["meshes"][0]["vertices"]:v["position"]=[.1*x for x in v["position"]]
            low["camera"].update(position=[.02,.24,.17],target=[0,.002,0],fov_y_degrees=51)
            low["light"].update(direction=[.9,-.55,-.3],intensity=3.4)
            lp=put(P("relief_low"),low);hi=plane();hi["camera"]=low["camera"];hi["light"]=low["light"];hm=hi["meshes"][0];hm["vertices"]=[];hm["indices"]=[];segments=32
            for zrow in range(segments+1):
                z=zrow/segments*2-1
                for xcol in range(segments+1):
                    x=xcol/segments*2-1;h,hx,hz=analytic(x,z);n=(-hx,1.,-hz);n=[q/math.sqrt(ndot(n,n)) for q in n]
                    hm["vertices"].append(dict(position=[x*.1,h,z*.1],normal=n,uv=[(x+1)/2,(1-z)/2]))
            for z in range(segments):
                for x in range(segments):
                    a=z*(segments+1)+x;b=a+segments+1;hm["indices"] += [a,b,b+1,a,b+1,a+1]
            hp=put(P("relief_reference"),hi);dim=19;out=d/"relief_maps";summary=json.loads(cmd("model-bake-detail",lp,0,hp,0,dim,.05,out))
            require(summary["hit"]==dim**2,"organic relief bake has misses")
            depths=json.loads((out/"displacement_m.json").read_text())["pixels"]
            truth=[analytic((x+.5)/dim*2-1,1-(y+.5)/dim*2)[0] for y in range(dim) for x in range(dim)]
            err=[abs(v-h) for v,h in zip(depths,truth)];rms=lambda arr: math.sqrt(sum(x*x for x in arr)/len(arr))
            require(max(err)<.0005 and rms(err)<rms(truth)/10 and max(depths)>.012,"analytic organic shape not recovered by the mapped detail")
            mirror=max(abs(depths[y*dim+x]-depths[(y+1)*dim-1-x]) for y in range(dim) for x in range(dim))
            require(mirror<.00025,"excessive left/right asymmetry in sampled organic detail")
            normal_input="relief_maps/normal.ppm"; mapped=P("relief_baked")
            cmd("model-apply-normal",lp,0,normal_input,mapped)
            outscene=json.loads(mapped.read_text());mat=outscene["materials"][outscene["meshes"][0]["material"]];require(mat["normal_texture"]==normal_input and pos(reopen(mapped))==pos(only(lp)),"baked map failed to attach while preserving cage")
            return dict(reference_triangles=len(tris(hm)),sample_pixels=len(truth),flat_cage_rms_error_mm=1000*rms(truth),baked_rms_error_mm=1000*rms(err),max_error_mm=max(err)*1000,peak_relief_mm=1000*max(depths),mirror_delta_mm=mirror*1000,
                        method="Unsigned RMS over independent known continuous analytic relief; encoded signed metre field. Not displacement tessellation on render or a finished character.")
        def groom():
            gr=[]
            for k,seed in enumerate((71,71,72)):
                p=P("groom"+str(k));cmd("model-groom",square,0,9,.16,.004,seed,p);cmd("inspect",p)
                scene=json.loads(p.read_text());require(len(scene["meshes"])==2,"groom didn't preserve base + fibers")
                gr.append(scene["meshes"][1])
            require(gr[0]==gr[1] and pos(gr[0])!=pos(gr[2]),"groom seed replay/change"); verts=gr[0]["vertices"];points=pos(gr[0])
            require(all(math.isfinite(x) for p in points for x in p),"nonfinite fiber")
            # Published file contract: consecutive strand/ring order, UV.x=parametric centerline distance fraction.
            rings=[];start=0
            for i in range(1,len(verts)+1):
                if i==len(verts) or verts[i]["uv"][0]!=verts[start]["uv"][0]:
                    ring=points[start:i];require(len(ring)==3,"unexpected default cross section")
                    center=tuple(sum(coords)/len(ring) for coords in zip(*ring));rad=sum(math.dist(q,center) for q in ring)/len(ring)
                    rings.append((verts[start]["uv"][0],center,rad));start=i
            strands=[]
            for u,pt,r in rings:
                if u==0: strands.append([])
                require(strands,"missing root");strands[-1].append((u,pt,r))
            require(len(strands)==36 and len(tris(gr[0]))==36*30,"wrong area-dependent density/default tessellation")
            rooterr=0;arc=[];ratios=[]
            for strand in strands:
                uv,x,r=strand[0];tip,y,t=strand[-1];rooterr=max(rooterr,abs(x[1]))
                require(len(strand)==6 and tip==1 and all(-1-1e-9<=x[k]<=1+1e-9 for k in (0,2)),"root outside source surface or wrong topology")
                require(abs(r-.004)<1e-8 and abs(t/r-.12)<1e-6 and y[1]>x[1],"incorrect tip taper, direction, or root width")
                length=sum(math.dist(a[1],b[1]) for a,b in zip(strand,strand[1:]))
                require(.16*.85-1e-7<=length<=.16*1.15+1e-7,"groom centerline length not within requested jitter")
                arc.append(length);ratios.append(t/r)
            require(rooterr<1e-6 and sha(square)==original,"floating root or changed base file");rejection(("model-groom",square,0,9,-.1,.004,71))
            return dict(strands=len(strands),triangles=len(tris(gr[0])),max_root_plane_error_m=rooterr,arc_length_range_m=[min(arc),max(arc)],tip_to_root_radius_range=[min(ratios),max(ratios)],repeatability="identical for same seed; changed for different seed")
        cases=dict(geometry=geometry,sculpt=sculpt,reference=reference,surface=surface,bake=bake,relief=relief,groom=groom)
        for name in sections or cases:
            try: checks[name]=cases[name]()
            except (AssertionError,KeyError,IndexError,ZeroDivisionError,ValueError,OSError,subprocess.SubprocessError) as exc:
                failures[name]=str(exc)
        if keep and not failures:
            keep.mkdir(parents=True,exist_ok=False)
            for key in ("A","B","bevel","bool_difference","bool_union","reference0","reference1","shape_reference","relief_low","relief_reference","relief_baked"):
                if P(key).exists():shutil.copy2(P(key),keep/P(key).name)
            if (d/"relief_maps").exists():shutil.copytree(d/"relief_maps",keep/"relief_maps")
            picks=[("Box","A","2 m span"),("Box minus box","bool_difference","2 m span"),("Beveled box","bevel","2 m span"),("Flat relief cage","relief_low","200 mm span"),("Reference relief","relief_reference","200 mm span")]
            items=[(label,only(P(key)),unit) for label,key,unit in picks if P(key).exists()]
            if items:wire_comparison(items,keep/"wire_comparison.svg")
    result=dict(status="FAIL" if failures else "PASS",checks=checks,failures=failures,exercised_cli_calls=len(calls),wall_seconds=round(time.monotonic()-elapsed,4),commands=calls,
        scope="Synthetic bounded CPU CLI checks. No renderer, high-poly asset, general boolean, automatic retopology, hair BSDF, or real subject likeness claims.")
    if resource and sys.platform.startswith("linux"):
        result["max_single_cli_child_rss_kib"]=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if report:
        with report.open("x") as f: json.dump(result,f,indent=2);f.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k!="commands"},indent=2))
    return not failures


if __name__=="__main__":
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument("binary",type=Path);pa.add_argument("--report",type=Path,help="new JSON path; never overwrite")
    pa.add_argument("--only",action="append",choices=("geometry","sculpt","reference","surface","bake","relief","groom"),help="debug one or more sections")
    pa.add_argument("--keep",type=Path,help="new directory for validated comparison and reference scenes")
    args=pa.parse_args()
    raise SystemExit(0 if run(args.binary.resolve(strict=True),args.report,args.only,args.keep) else 1)
