#!/usr/bin/env python3
"""Independent CLI smoke and world-space geometry oracle for the original Beacon rig.
No DCC, GLB/parsing package, internet, GPU or Python extras required.
"""
import argparse, hashlib, importlib.util, json, math, os, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
GLB=ROOT/'examples/p3_demo/beacon_bot.glb'
ID=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
def check(v,s):
    if not v:raise AssertionError(s)
def parse(b):
    check(b[:4]==b'glTF' and struct.unpack_from('<II',b,4)==(2,len(b)),'fixture header')
    n=struct.unpack_from('<I',b,12)[0];return json.loads(b[20:20+n]),b[28+n:]
def access(j,blob,i):
    a=j['accessors'][i];v=j['bufferViews'][a['bufferView']]
    fmt='<'+{5121:'B',5123:'H',5125:'I',5126:'f'}[a['componentType']]*{'SCALAR':1,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
    sz=struct.calcsize(fmt);start=v.get('byteOffset',0)+a.get('byteOffset',0);stride=v.get('byteStride',sz)
    return [struct.unpack_from(fmt,blob,start+i*stride) for i in range(a['count'])]
def mm(A,B):return [sum(A[r+4*k]*B[k+4*c] for k in range(4)) for c in range(4) for r in range(4)]
def xp(A,X):return [sum(A[r+4*k]*X[k] for k in range(3))+A[r+12] for r in range(3)]
def trs(t,q):
    x,y,z,w=q
    return [1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w),0,2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w),0,2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y),0,*t,1]
def oracle(j,b,clip_name,sec):
    nodes=j['nodes'];clip=next(c for c in j['animations'] if c['name']==clip_name);parent={}
    for i,n in enumerate(nodes):
        for child in n.get('children',[]):parent[child]=i
    tr=[n.get('translation',[0,0,0]) for n in nodes];ro=[n.get('rotation',[0,0,0,1]) for n in nodes]
    morph=[0.]*len(nodes);meshnode=next(i for i,n in enumerate(nodes) if 'skin' in n)
    for c in clip['channels']:
        s=clip['samplers'][c['sampler']];ts=[r[0] for r in access(j,b,s['input'])]; idx=min(range(len(ts)),key=lambda i:abs(ts[i]-sec))
        check(abs(ts[idx]-sec)<1.e-5,'oracle uses exact keyframe');value=access(j,b,s['output'])[idx]
        t=c['target'];i=t['node'];path=t['path']
        if path=='translation':tr[i]=value
        elif path=='rotation':ro[i]=value
        elif path=='weights':morph[i]=value[0]
        else:raise AssertionError('fixture added unsupported test channel: '+path)
    def world(i):return mm(world(parent[i]) if i in parent else ID,trs(tr[i],ro[i]))
    skin=j['skins'][0];inv=access(j,b,skin['inverseBindMatrices']);mats=[mm(world(k),inv[i]) for i,k in enumerate(skin['joints'])]
    out={}
    for p in j['meshes'][0]['primitives']:
        a=p['attributes'];mat=j['materials'][p['material']]['name'];points=[];source=access(j,b,a['POSITION']);deltas=access(j,b,p['targets'][0]['POSITION']);slots=access(j,b,a['JOINTS_0']);wgts=access(j,b,a['WEIGHTS_0'])
        for v,d,ids,weights in zip(source,deltas,slots,wgts):
            check(all(math.isfinite(w) and w>=0 for w in weights) and abs(sum(weights)-1)<1e-6,'source skin weights are not normalized')
            q=[x+y*morph[meshnode] for x,y in zip(v,d)];vs=[(w,xp(mats[ix],q)) for w,ix in zip(weights,ids) if w]
            points.append([sum(w*v[k] for w,v in vs) for k in range(3)])
        out[mat]=(points,[x[0] for x in access(j,b,p['indices'])])
    return out
def world_geo(scene):
    ns=scene['nodes'];cache={}
    def w(i):
        if i not in cache:
            n=ns[i];m=n['local'];cache[i]=mm(w(n['parent']),m) if n['parent']>=0 else m
        return cache[i]
    out={}
    for i,n in enumerate(ns):
        for mi in n['meshes']:
            m=scene['meshes'][mi];mat=scene['materials'][m['material']]['name']
            check(mat not in out,'duplicate visible material '+mat)
            for v in m['vertices']:
                norm=v['normal'];check(all(math.isfinite(c) for c in norm) and abs(math.sqrt(sum(c*c for c in norm))-1)<5e-4,'invalid normal')
            out[mat]=([xp(w(i),v['position']) for v in m['vertices']],m['indices'])
    return out
def run(binary,d,keep):
    j,b=parse(GLB.read_bytes());source_hash=hashlib.sha256(GLB.read_bytes()).hexdigest();commands=[]
    def call(*args,ok=True):
        r=subprocess.run([str(binary),*(str(x) for x in args)],cwd=d,text=True,capture_output=True,timeout=60)
        cmd=[str(x).replace(str(d),'TMP').replace(str(GLB),'beacon_bot.glb') for x in args]
        commands.append({'cmd':cmd,'exit':r.returncode})
        check((ok and r.returncode==0) or (not ok and r.returncode>0),'unexpected CLI result: '+str((cmd,r.returncode,r.stderr,r.stdout[:500])))
        return r.stdout
    info=json.loads(call('rig-inspect',GLB)); prim=j['meshes'][0]['primitives'];assertions={}
    totalv=sum(j['accessors'][p['attributes']['POSITION']]['count'] for p in prim)
    check((info['skin_count'],info['joint_count'],info['binding_count'],info['weighted_vertices'])==(1,16,7,totalv),'rig summary: '+str(info))
    check(info['morph_target_count']>=1,'no morph target');
    check({x['name']:round(x['duration'],3) for x in info['clips']}=={'Walk':1.6,'Jump':2.0},'missing or mistimed clips')
    check({x['name']:x['channel_count'] for x in info['clips']}=={'Walk':14,'Jump':13},'missing animation channels')
    stable_camera=None; snap={}; metrics=[];examples=[]
    for ix,(clip,t) in enumerate([('Walk',0),('Walk',.8),('Walk',1.2),('Jump',0),('Jump',.32),('Jump',1),('Jump',2)]):
        dest=d/f'pose{ix}.json'; result=json.loads(call('pose',GLB,clip if ix!=5 else '1',t,dest));native=json.loads(dest.read_text())
        got=world_geo(native);want=oracle(j,b,clip,t);check(got.keys()==want.keys(),'material set mismatch')
        errors=[]
        for mat,(pts,indices) in want.items():
            observed,ixs=got[mat];check(ixs==indices and len(pts)==len(observed),'changed topology/order for '+mat)
            errors.extend(math.dist(s,q) for s,q in zip(pts,observed))
        m=max(errors);check(m<3e-5,f'{clip} {t}: geometry differs from independent GLB LBS+morph reference by {m} m')
        check(result['degenerate_triangles']==0 and result['triangles']==4724,'unexpected deformation report: '+str(result))
        sole=got['Boot sole'][0];low=min(p[1] for p in sole);snap[(clip,t)]=low
        metrics.append(dict(clip=clip,sec=t,max_ref_error_m=m,lowest_sole_y_m=low,degenerate=result['degenerate_triangles'],max_edge_stretch=result['max_edge_stretch']))
    check(snap['Jump',1]>snap['Jump',0]+.40 and abs(snap['Jump',2]-snap['Jump',0])<1e-5,'jump did not land at same level')
    # Exercise finite parsing, out-of-range clip selection, content validation, immutable inputs, no clobber.
    for cl,t in [('Missing',0),('888',.4),('Jump','nan'),('Jump','not-a-number')]:
        out=d/'invalid.json';call('pose',GLB,cl,t,out,ok=False);check(not out.exists(),'failed pose left a file')
    out=d/'existing.json';out.write_bytes(b'keep me');call('pose',GLB,'Walk',0,out,ok=False);check(out.read_bytes()==b'keep me','pose overwrote output')
    corrupt=d/'truncated.glb';corrupt.write_bytes(GLB.read_bytes()[:-13]);call('rig-inspect',corrupt,ok=False);call('rig-inspect',d/'missing.glb',ok=False)
    # Reuse tested PNG reader only; it computes CRCs and decodes RGB independently of Meshyni.
    spec=importlib.util.spec_from_file_location('p2pixels',ROOT/'tests/p2_integration_check.py');pix=importlib.util.module_from_spec(spec);spec.loader.exec_module(pix);pix.W=pix.H=96
    frames={}; png=[]
    for cl,t in [('Walk',0),('Walk',.8),('Jump',1)]:
        path=d/(cl+str(t)+'.png');call('pose-render',GLB,cl,t,path,96,96,4,2,'cpu');raw=pix.read_png(path);rgb=list(zip(raw[::3],raw[1::3],raw[2::3]))
        check(sum(1 for r,g,bv in rgb if r>g+12 and r>bv+25)>10,'missing sun-gold armor pixels')
        frames[cl,t]=rgb;png.append(path)
    diffs={}
    for a,z in [(('Walk',0),('Walk',.8)),(('Walk',0),('Jump',1))]:
        changed=sum(max(abs(x-y) for x,y in zip(c1,c2))>12 for c1,c2 in zip(frames[a],frames[z]));check(changed>110,'animation frames do not differ enough');diffs[str((a,z))]=changed
    path=png[0];old=path.read_bytes();call('pose-render',GLB,'Jump',1,path,96,96,4,2,'cpu',ok=False);check(path.read_bytes()==old,'render overwrote existing output')
    bad=d/'invalid.png';call('pose-render',GLB,'NoClip',0,bad,96,96,4,2,'cpu',ok=False);check(not bad.exists(),'bad render left output')
    check(hashlib.sha256(GLB.read_bytes()).hexdigest()==source_hash,'changed source GLB')
    report={'verified_cli_calls':len(commands),'source_sha256':source_hash,'vertices':totalv,'triangles':4724,'joint_count':16,'render_changed_pixels_96sq':diffs,'pose_checks':metrics,'commands':commands}
    if keep:
        keep.mkdir(parents=True,exist_ok=False)
        for path in png:shutil.copyfile(path,keep/path.name)
        (keep/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='commands'},indent=2))
if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('binary',type=Path);pa.add_argument('--keep',type=Path);a=pa.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix='meshyni-p3-') as tmp:run(a.binary.resolve(strict=True),Path(tmp),a.keep)
    except (AssertionError,OSError,KeyError,ValueError,struct.error,subprocess.SubprocessError) as e:sys.exit('FAIL: '+str(e))
