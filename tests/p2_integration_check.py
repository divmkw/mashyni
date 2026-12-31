#!/usr/bin/env python3
"""Independent bounded P2 acceptance tests: no network or third-party Python dependency."""
import argparse, copy, hashlib, json, math, re, shutil, struct
import subprocess, sys, tempfile, time, zlib
from pathlib import Path

W,H,SAMPLES,BOUNCES=96,64,4,3
ROOT=Path(__file__).resolve().parents[1]/'examples/p2_demo'
IDENTITY=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
def require(cond,message):
    if not cond: raise AssertionError(message)
def vec_sub(a,b):return tuple(x-y for x,y in zip(a,b))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def unit(a):
    n=math.sqrt(dot(a,a));return [x/n for x in a]
def mat(name,color,roughness=.7,metallic=0,texture=''):
    return dict(name=name,base_color=color,metallic=metallic,roughness=roughness,base_color_texture=texture)
def mesh(name,material): return dict(name=name,material=material,vertices=[],indices=[])
def quad(m,points,n,uv=((0,1),(0,0),(1,0),(1,1))):
    off=len(m['vertices'])
    for p,t in zip(points,uv):m['vertices'].append(dict(position=p,normal=n,uv=t))
    m['indices'] += [off,off+1,off+2,off,off+2,off+3]
def floor():
    m=mesh('floor',0)
    quad(m,[(-4,0,-3),(-4,0,3),(4,0,3),(4,0,-3)],(0,1,0))
    return m
def box():
    m=mesh('occluder',1)
    xl,xh,yl,yh,zl,zh=-.9,-.2,0,1.6,-.52,.52
    pts=[[(xl,yl,zh),(xh,yl,zh),(xh,yh,zh),(xl,yh,zh)],
         [(xh,yl,zl),(xl,yl,zl),(xl,yh,zl),(xh,yh,zl)],
         [(xh,yl,zh),(xh,yl,zl),(xh,yh,zl),(xh,yh,zh)],
         [(xl,yl,zl),(xl,yl,zh),(xl,yh,zh),(xl,yh,zl)],
         [(xl,yh,zh),(xh,yh,zh),(xh,yh,zl),(xl,yh,zl)],
         [(xl,yl,zl),(xh,yl,zl),(xh,yl,zh),(xl,yl,zh)]]
    for points,n in zip(pts,[(0,0,1),(0,0,-1),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)]):
        quad(m,points,n)
    return m
def sphere():
    m=mesh('material_sphere',1)
    rings,sectors=12,24
    for i in range(rings+1):
        theta=math.pi*i/rings
        for j in range(sectors+1):
            phi=2*math.pi*j/sectors
            n=(math.sin(theta)*math.cos(phi),math.cos(theta),math.sin(theta)*math.sin(phi))
            m['vertices'].append(dict(position=[.85*n[0],.85+.85*n[1],.85*n[2]],normal=n,uv=[j/sectors,i/rings]))
    for i in range(rings):
        for j in range(sectors):
            a=i*(sectors+1)+j;b=a+1;c=a+sectors+1;d=c+1
            if i>0:m['indices'] += [a,b,c]
            if i<rings-1:m['indices'] += [b,d,c]
    return m
def scene(meshes,mats,camera,light):
    return dict(format='meshyni.scene',version=1,units='meters',handedness='right',up_axis='+Y',
                matrix_layout='column-major',materials=mats,meshes=meshes,
                nodes=[dict(name=m['name'],parent=-1,local=IDENTITY,meshes=[i]) for i,m in enumerate(meshes)],
                camera=dict(position=camera[0],target=camera[1],up=[0,1,0],fov_y_degrees=camera[2]),
                light=dict(direction=light[0],color=[1,1,1],intensity=light[1]))
def fixtures():
    mats=[mat('ground',[.65,.65,.65],.9),mat('shade',[.25,.2,.15],.9)]
    a=scene([floor(),box()],mats,([0,4.2,6.0],[0,0,0],43),([1,-1,0],4.0))
    b=scene([floor(),sphere()],[mats[0],mat('copper_test',[.65,.27,.07],.18)],([0,2.1,5.0],[0,.85,0],37),([-.5,-1,-1],3.2))
    textured=mesh('uv_test',0)
    quad(textured,[(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)],(0,0,1),[(0,1),(1,1),(1,0),(0,0)])
    c=scene([textured],[mat('colored_uv',[1,1,1],.9,0,'uv_bands.ppm')],([0,0,4],[0,0,0],42),([0,0,-1],3.0))
    return {'shadow.scene.json':a,'materials.scene.json':b,'texture.scene.json':c}
def write_fixtures(directory):
    for name,value in fixtures().items():
        (directory/name).write_text(json.dumps(value,separators=(',',':'))+'\n')
    # 4x4 texture: red above blue. Unambiguous V direction away from both edge and bilinear seam.
    pix=bytes([240,20,12])*8+bytes([12,20,240])*8
    (directory/'uv_bands.ppm').write_bytes(b'P6\n4 4\n255\n'+pix)

def read_ppm(path):
    data=path.read_bytes();tok=re.compile(rb'(?:\s+|\#[^\r\n]*\n)*([^\s#]+)')
    pos=0;header=[]
    for _ in range(4):
        m=tok.match(data,pos);require(m is not None,'PPM incomplete header')
        header.append(m[1]);pos=m.end()
    require(header[:3]==[b'P6',str(W).encode(),str(H).encode()] and header[3]==b'255','unexpected PPM dimensions/type')
    require(data[pos:pos+1].isspace(),'PPM separator missing')
    pixels=data[pos+(2 if data[pos:pos+2]==b'\r\n' else 1):]
    require(len(pixels)==W*H*3,'invalid PPM pixel count')
    return pixels
def read_pfm(path):
    data=path.read_bytes()
    head=data.split(b'\n',3)
    require(len(head)==4 and head[0]==b'PF','not RGB PFM')
    require(tuple(map(int,head[1].split()))==(W,H),'PFM dimensions mismatch')
    scale=float(head[2]);require(scale!=0 and math.isfinite(scale),'PFM invalid scale')
    values=struct.unpack(('<' if scale<0 else '>')+'f'*W*H*3,head[3])
    values=[v*abs(scale) for v in values]
    require(all(math.isfinite(v) and v>=0 for v in values),'nonfinite or negative linear radiance')
    require(max(values)>0,'blank PFM')
    return [v for y in range(H-1,-1,-1) for v in values[y*W*3:(y+1)*W*3]]
def tonemap(value):
    # ACES curve plus IEC sRGB transfer; check independently against native linear PFM.
    t=max(0.,min(1.,value*(2.51*value+.03)/(value*(2.43*value+.59)+.14)))
    c=t*12.92 if t<=.0031308 else 1.055*t**(1/2.4)-.055
    return int(max(0.,min(1.,c))*255+.5)
def paeth(a,b,c):
    p=a+b-c;pa,pb,pc=abs(p-a),abs(p-b),abs(p-c)
    return a if pa<=pb and pa<=pc else (b if pb<=pc else c)
def read_png(path):
    data=path.read_bytes();require(data.startswith(b'\x89PNG\r\n\x1a\n'),'invalid PNG signature')
    at=8;z=b'';channels=0;end=False
    while at<len(data):
        n=struct.unpack_from('>I',data,at)[0];kind=data[at+4:at+8];val=data[at+8:at+8+n]
        require(at+12+n<=len(data),'PNG chunk overruns file')
        require(zlib.crc32(kind+val)==struct.unpack_from('>I',data,at+8+n)[0],'PNG CRC mismatch')
        at+=12+n
        if kind==b'IHDR':
            w,h,depth,col,comp,filt,inter=struct.unpack('>IIBBBBB',val)
            require((w,h,depth,comp,filt,inter)==(W,H,8,0,0,0) and col in (2,6),'PNG shape/color unsupported')
            channels=3 if col==2 else 4
        elif kind==b'IDAT':z+=val
        elif kind==b'IEND':end=True;break
    require(end and at==len(data) and channels,'PNG malformed')
    raw=zlib.decompress(z);stride=W*channels;prev=[0]*stride;pixels=[]
    require(len(raw)==H*(stride+1),'invalid PNG inflated length')
    for y in range(H):
        t=raw[y*(stride+1)];line=list(raw[y*(stride+1)+1:(y+1)*(stride+1)])
        require(t in range(5),'invalid PNG filter')
        for i in range(stride):
            a=line[i-channels] if i>=channels else 0;b=prev[i];c=prev[i-channels] if i>=channels else 0
            line[i]=(line[i]+(0,a,b,(a+b)//2,paeth(a,b,c))[t])%256
        for i in range(0,stride,channels):pixels+=line[i:i+3]
        prev=line
    return bytes(pixels)
def project(c,p):
    f=unit(vec_sub(c['target'],c['position']));r=unit(cross(f,c['up']));u=cross(r,f)
    p=vec_sub(p,c['position']);d=dot(p,f);t=math.tan(math.radians(c['fov_y_degrees'])/2)
    return (int(W/2*(1+dot(p,r)/(t*W/H*d))),int(H/2*(1-dot(p,u)/(t*d))))
def rectangle(cx,cy,dx,dy):
    return [(x,y) for y in range(cy-dy,cy+dy+1) for x in range(cx-dx,cx+dx+1) if 0<=x<W and 0<=y<H]
def values(pixels,roi):
    return [pixels[(x+W*y)*3+c] for x,y in roi for c in range(3)]
def avg(a):return sum(a)/len(a)
def rgb(pixels,roi):
    v=values(pixels,roi);return [avg(v[c::3]) for c in range(3)]
def luma(pixels,roi):return dot(rgb(pixels,roi),(.2126,.7152,.0722))
def difference(a,b,roi):return avg([abs(x-y) for x,y in zip(values(a,roi),values(b,roi))])
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run(binary,folder,keep):
    events=[];p=Path(folder)
    def command(ok,*args):
        before=time.perf_counter()
        r=subprocess.run([str(binary),*map(str,args)],cwd=p,capture_output=True,text=True,timeout=45)
        result={'args':list(map(str,args)),'exit':r.returncode,'elapsed_wall_s':round(time.perf_counter()-before,5),
                'stdout':r.stdout.strip(),'stderr':r.stderr.strip()}
        events.append(result)
        if ok is not None:require(r.returncode>=0 and (r.returncode==0)==ok,'unexpected CLI status: '+str(result))
        if ok is False:require(result['stdout'] or result['stderr'],'rejected input with no diagnostic')
        return result
    def trace(scene,filename,samples=SAMPLES,bounces=BOUNCES,backend='cpu',ok=True):
        result=command(ok,'trace',scene,filename,W,H,samples,bounces,backend)
        if ok and backend=='cpu':
            require('using cpu' in result['stdout'].lower(),'CPU backend not explicitly identified')
        return result
    def write(name,j): (p/name).write_text(json.dumps(j))
    for name in (*fixtures(),'uv_bands.ppm'):shutil.copy2(ROOT/name,p/name)
    report={}
    report['gpu_doctor']=command(True,'gpu-doctor')
    # Occlusion: identical ground/light/camera, only blocking geometry removed.
    a=json.loads((p/'shadow.scene.json').read_text())
    no_block=copy.deepcopy(a);no_block['meshes']=no_block['meshes'][:1];no_block['nodes']=no_block['nodes'][:1]
    write('clear.scene.json',no_block)
    trace('shadow.scene.json','shadow.ppm')
    trace('shadow.scene.json','shadow-repeat.ppm')
    require((p/'shadow.ppm').read_bytes()==(p/'shadow-repeat.ppm').read_bytes(),'CPU rendering not deterministic')
    trace('shadow.scene.json','shadow.png')
    trace('shadow.scene.json','shadow.pfm')
    trace('shadow.scene.json','shadow-repeat.pfm')
    require((p/'shadow.pfm').read_bytes()==(p/'shadow-repeat.pfm').read_bytes(),'linear CPU rendering not deterministic')
    base=read_ppm(p/'shadow.ppm');require(base==read_png(p/'shadow.png'),'PNG vs PPM RGB differ')
    linear=read_pfm(p/'shadow.pfm')
    max_encode_delta=max(abs(encoded-tonemap(raw)) for encoded,raw in zip(base,linear))
    require(max_encode_delta<=1,'linear PFM rows/tonemap mismatch vs LDR')
    require(len(set(zip(base[0::3],base[1::3],base[2::3])))>20,'CPU render unexpectedly near-blank')
    trace('clear.scene.json','clear.ppm');clear=read_ppm(p/'clear.ppm')
    center=project(a['camera'],(.64,0,0))
    roi=rectangle(*center,2,1)
    shaded,lit=luma(base,roi),luma(clear,roi)
    require(lit>shaded+12,'shadow ROI too close to unoccluded control: '+str((shaded,lit,center)))
    report['shadow']={'roi_pixels':len(roi),'center_xy':center,'occluded_luma':shaded,'control_luma':lit,'delta':lit-shaded}
    report['formats']={'ppm_sha256':sha(p/'shadow.ppm'),'png_rgb_exact_match':True,
                      'pfm_sha256':sha(p/'shadow.pfm'),'linear_min':min(linear),'linear_max':max(linear),'max_tonemap_channel_error_8bit':max_encode_delta,'dimensions':[W,H]}
    # Only roughness or metallic change; camera/geometry/seed/light constant.
    b=json.loads((p/'materials.scene.json').read_text())
    rough=copy.deepcopy(b);rough['materials'][1]['roughness']=.9
    metal=copy.deepcopy(b);metal['materials'][1]['metallic']=1
    write('rough.scene.json',rough);write('metal.scene.json',metal)
    for scene_name,out in [('materials','glossy.ppm'),('rough','rough.ppm'),('metal','metal.ppm')]:
        trace(scene_name+'.scene.json',out)
    glossy=read_ppm(p/'glossy.ppm');rough_pixels=read_ppm(p/'rough.ppm');metal_pixels=read_ppm(p/'metal.ppm')
    roi=rectangle(*project(b['camera'],(0,.85,0)),10,10)
    rough_delta=difference(glossy,rough_pixels,roi)
    metal_delta=difference(glossy,metal_pixels,roi)
    require(rough_delta>1.5,'roughness has no measurable material response: '+str(rough_delta))
    require(metal_delta>2.0,'metallic has no measurable material response: '+str(metal_delta))
    report['materials']={'roi_pixels':len(roi),'roughness_rgb_mean_absolute_delta':rough_delta,
                         'metallic_rgb_mean_absolute_delta':metal_delta}
    # UV texture orientation and visible pixel response.
    texture_scene=json.loads((p/'texture.scene.json').read_text())
    trace('texture.scene.json','texture.ppm')
    tex=read_ppm(p/'texture.ppm')
    red=rgb(tex,rectangle(*project(texture_scene['camera'],(0,.65,0)),2,2))
    blue=rgb(tex,rectangle(*project(texture_scene['camera'],(0,-.65,0)),2,2))
    require(red[0]>red[2]+25 and blue[2]>blue[0]+25,'texture not sampled with correct V orientation: '+str((red,blue)))
    report['texture']={'top_mean_rgb':red,'bottom_mean_rgb':blue}
    # Keep original outputs untouched and reject invalid workload arguments.
    (p/'broken.scene.json').write_text('{')
    missing_tex=copy.deepcopy(texture_scene);missing_tex['materials'][0]['base_color_texture']='missing_texture.ppm'
    write('missing-texture.scene.json',missing_tex)
    child=p/'child';child.mkdir()
    escape_tex=copy.deepcopy(texture_scene);escape_tex['materials'][0]['base_color_texture']='../uv_bands.ppm'
    write('child/escape.scene.json',escape_tex)

    for invalid in [
        ('trace','shadow.scene.json','invalid-dimension.ppm',0,H,SAMPLES,BOUNCES,'cpu'),
        ('trace','shadow.scene.json','invalid-workload.ppm',2048,2048,128,12,'cpu'),
        ('trace','shadow.scene.json','too-many-samples.ppm',W,H,129,BOUNCES,'cpu'),
        ('trace','shadow.scene.json','invalid-samples.ppm',W,H,0,BOUNCES,'cpu'),
        ('trace','shadow.scene.json','invalid-bounces.ppm',W,H,SAMPLES,0,'cpu'),
        ('trace','shadow.scene.json','invalid-backend.ppm',W,H,SAMPLES,BOUNCES,'bogus'),
        ('trace','shadow.scene.json','invalid.ext',W,H,SAMPLES,BOUNCES,'cpu'),
        ('trace','missing.scene.json','missing.ppm',W,H,SAMPLES,BOUNCES,'cpu'),
        ('trace','broken.scene.json','broken.ppm',W,H,SAMPLES,BOUNCES,'cpu'),
        ('trace','missing-texture.scene.json','missing-texture.ppm',W,H,SAMPLES,BOUNCES,'cpu'),
        ('trace','child/escape.scene.json','escaped-texture.ppm',W,H,SAMPLES,BOUNCES,'cpu'),
    ]:
        command(False,*invalid);require(not (p/invalid[2]).exists(),'invalid workload created output')
    command(False,'trace','shadow.scene.json','shadow.ppm',W,H,SAMPLES,BOUNCES,'cpu')
    require(sha(p/'shadow.ppm')==report['formats']['ppm_sha256'],'existing output overwritten')
    # Native CUDA must either work, or fail honestly; never count a CPU fallback as GPU parity.
    gpu=trace('shadow.scene.json','cuda.pfm',backend='cuda',ok=None)
    if gpu['exit']==0:
        require('cuda' in gpu['stdout'].lower() and 'cpu' not in gpu['stdout'].lower(),'CUDA backend not explicit')
        native=read_pfm(p/'cuda.pfm')
        errors=[abs(x-y) for x,y in zip(native,linear)]
        ma=avg(errors);rn=math.sqrt(avg([v*v for v in errors]))/max(.01,math.sqrt(avg([v*v for v in linear])))
        require(rn<.07 and ma<.06,'CPU/CUDA parity out of tolerance: '+str((rn,ma)))
        report['cuda_parity']=dict(status='PASS',normalized_rmse=rn,mean_absolute_linear_error=ma,
                                   threshold={'normalized_rmse':.07,'mean_absolute_linear_error':.06})
    else:
        require(gpu['exit']>0 and not (p/'cuda.pfm').exists(),'CUDA failure crashed or left output')
        diagnostic=gpu['stdout']+' '+gpu['stderr']
        require('cuda' in diagnostic.lower(),'CUDA failure diagnostic missing')
        d=report['gpu_doctor']['stdout'].lower()
        unavailable=any(x in d for x in ('unavailable','not compiled','not built','not found','no cuda','no device',
                                       'cannot', 'failed', 'error', 'not available', 'unsupported', 'no path-trace ptx compiled', 'requires a 64-bit'))
        require(unavailable,'CUDA advertised readiness but trace failed: '+diagnostic)
        report['cuda_parity']=dict(status='SKIP',reason=diagnostic.strip())
    report['commands']=events
    if keep:
        keep.mkdir(parents=True,exist_ok=False)
        for name in ('shadow.ppm','shadow.png','shadow.pfm','clear.ppm','glossy.ppm','rough.ppm','metal.ppm','texture.ppm','cuda.pfm'):
            if (p/name).exists():shutil.copy2(p/name,keep/name)
        (keep/'p2-qa-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'PASS: {len(events)} native Phase 2 CLI calls at {W}x{H}, {SAMPLES} samples, {BOUNCES} bounces.')
    print(json.dumps({k:v for k,v in report.items() if k not in ('commands','gpu_doctor')},indent=2))
def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('binary',type=Path,nargs='?')
    arg.add_argument('--keep',type=Path)
    arg.add_argument('--write-fixtures',action='store_true',help='write canonical original scene fixtures')
    a=arg.parse_args()
    if a.write_fixtures:
        if a.binary or a.keep:arg.error('do not mix fixture writing and verification')
        write_fixtures(ROOT);return
    if not a.binary:arg.error('binary required')
    with tempfile.TemporaryDirectory(prefix='meshyni-p2-qa-') as tmp:run(a.binary.resolve(strict=True),tmp,a.keep)
if __name__=='__main__':
    try:main()
    except (AssertionError,ValueError,KeyError,OSError,struct.error,subprocess.SubprocessError) as e:sys.exit('FAIL: '+str(e))
