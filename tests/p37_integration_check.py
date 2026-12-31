#!/usr/bin/env python3
"""Bounded black-box P3.7 diagnostics. Never render a production scene.
Default: tiny synthetic CPU fixture (stdlib). --engine-sequence exercises actual
P3.7 command. --film-root only inspects supplied existing media (Pillow+ffprobe).
Optional binary coverage masks: --visible-mask X.pgm --solo-mask Y.pgm.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import re
import statistics as st
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEACON = ROOT / 'examples/p1_demo/verified/beacon.scene.json'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(v, why):
    if not v: raise AssertionError(why)

def call(cmd, good=True, timeout=25):
    r=subprocess.run(list(map(str,cmd)),capture_output=True,text=True,timeout=timeout,
                     env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'})
    require((r.returncode==0)==good, f'{Path(cmd[0]).name} {str(cmd[1])}: exit={r.returncode}; {r.stderr[-450:]} {r.stdout[-250:]}')
    return r.stdout.strip()

def read_pnm(p):
    data=p.read_bytes()
    m=re.match(rb'P([56])\s+(\d+)\s+(\d+)\s+255\r?\n',data)
    require(m, 'Expected binary P6 RGB or P5 mask, maxval 255: '+str(p))
    c=3 if m[1]==b'6' else 1
    w,h=int(m[2]),int(m[3]); pixels=data[m.end():]
    require(w>0 and h>0 and len(pixels)==w*h*c,'PNM dimension/payload mismatch')
    return w,h,c,pixels

def psnr(a,b):
    require(bool(a) and len(a)==len(b),'mismatched signals')
    mse=sum((x-y)**2 for x,y in zip(a,b))/len(a)
    return None if mse==0 else 10*math.log10(255**2/mse)

def wssim(a,b):
    """Mean of non-overlapping 8x8 luminance windows, unit range converted to 0..255.
    Not an MS-SSIM implementation. Inputs Pillow L images in the same framing."""
    require(a.size==b.size,'mismatched image sizes')
    import numpy as np
    x=np.asarray(a,dtype=np.float64);y=np.asarray(b,dtype=np.float64)
    h=x.shape[0]//8*8;w=x.shape[1]//8*8
    require(h>=8 and w>=8,'insufficient window')
    def block(z): return z[:h,:w].reshape(h//8,8,w//8,8).mean(axis=(1,3))
    mx,my=block(x),block(y); vx=np.maximum(0,block(x*x)-mx*mx);vy=np.maximum(0,block(y*y)-my*my);cov=block(x*y)-mx*my
    return float((((2*mx*my+6.5025)*(2*cov+58.5225))/((mx*mx+my*my+6.5025)*(vx+vy+58.5225))).mean())

def modulation(v,step):
    # Matched-pattern contrast rather than derivative magnitude: noise alone cannot "win".
    hi=[x for i,x in enumerate(v) if (i//step)%2]; lo=[x for i,x in enumerate(v) if not (i//step)%2]
    return (st.mean(hi)-st.mean(lo))/(st.mean(hi)+st.mean(lo)+1e-20)
def chart():
    import random
    rng=random.Random(42); a=[224 if (i//2)%2 else 32 for i in range(512)]
    b=[sum(a[min(len(a)-1,max(0,i+k))] for k in (-2,-1,0,1,2))/5 for i in range(len(a))]
    noise=[rng.randrange(256) for _ in a]
    scores={k:round(modulation(v,2),4) for k,v in [('sharp',a),('box_blur',b),('seeded_noise',noise)]}
    require(scores['sharp']>.70 and max(abs(scores['box_blur']),abs(scores['seeded_noise']))<.25,'chart diagnostic failed')
    return scores

def assess_masks(visible,solo):
    """Same-camera visible subject vs solo-rendered subject. Marks probable visual
    hazards only; camera-plane clipping/full-subject-outside is not provable here."""
    require(visible[:3]==solo[:3] and solo[2]==1,'masks must be registered grayscale at same size')
    w,h,_,sv=solo; vv=visible[3]; total=sum(v>=128 for v in sv)
    require(total>0,'solo mask empty, subject absent or outside; cannot assess occlusion')
    stray=sum(v>=128 and s<128 for v,s in zip(vv,sv))
    require(stray==0,'visible mask includes pixels outside solo; check registration')
    fraction=sum(v>=128 for v in vv)/total
    border=any(s>=128 for s in sv[:w]+sv[-w:]+sv[::w]+sv[w-1::w])
    flags=[]
    if border:flags.append('projected_silhouette_touches_border_review_crop')
    if fraction<.65:flags.append('large_occlusion_review_shot_intent')
    return dict(visible_fraction=round(fraction,4),solo_touches_border=border,flags=flags)
def test_masks():
    base=bytes(255 if 3<=x<10 and 3<=y<10 else 0 for y in range(16) for x in range(16))
    clipped=bytes(255 if x<10 and 3<=y<10 else 0 for y in range(16) for x in range(16))
    occ=bytes(s if i%16<5 else 0 for i,s in enumerate(base))
    mask=lambda x:(16,16,1,x)
    a=assess_masks(mask(base),mask(base));b=assess_masks(mask(occ),mask(base));c=assess_masks(mask(clipped),mask(clipped))
    require(not a['flags'] and 'large_occlusion_review_shot_intent' in b['flags'] and c['solo_touches_border'],'mask gates')
    return dict(unobstructed=a,occluded=b,cropped=c)

def cpu(binary,d):
    a=d/'a.scene.json';a.write_bytes(BEACON.read_bytes()); cfg=json.loads(a.read_text())
    b=d/'b.scene.json'; move=copy.deepcopy(cfg);move['camera']['target'][0]+=1.6;b.write_text(json.dumps(move))
    c=d/'c.scene.json';edited=copy.deepcopy(cfg)
    for mat in edited['materials']:mat['base_color']=[1.,0.015,0.04]
    c.write_text(json.dumps(edited))
    out=[]
    for i,s in enumerate([a,a,b,c]):
        p=d/f'trace{i}.ppm';stdout=call([binary,'trace',s,p,48,32,3,2,'cpu'])
        w,h,cn,pix=read_pnm(p);require((w,h,cn)==(48,32,3),'wrong native dims')
        require(len(set(pix))>8,'blank or low-content render');out.append((p,pix,stdout))
    require(out[0][1]==out[1][1], 'fixed-settings CPU nondeterminism')
    require(out[0][1]!=out[2][1] and out[0][1]!=out[3][1],'scene edits not reflected')
    bad=d/'bad.scene.json';bad.write_text('{malformed')
    for s,w,h in [(bad,48,32),(a,0,32),(a,48,-1)]:
        p=d/'reject.ppm';call([binary,'trace',s,p,w,h,1,1,'cpu'],False);require(not p.exists(),'failure left completed-looking output')
    return {'pixel_sha256':hashlib.sha256(out[0][1]).hexdigest(),'camera_edit_psnr_db':psnr(out[0][1],out[2][1]),'material_edit_psnr_db':psnr(out[0][1],out[3][1]),'cli_report':out[0][2][:500],'source':'native 48x32 fixed CPU; cold only, NOT GPU cache evidence'}

def film(root):
    """Read-only production diagnostics; isolated from source fixtures."""
    from PIL import Image
    import numpy as np
    manifest=json.loads((root/'film_scenes/manifest.json').read_text())
    first=0
    for s in manifest['shots']:
        require(s['start']==first and s['end']-s['start']==s['frames'] and s['frames']>0,'shot gap/duplicate')
        first=s['end']
    require(first==manifest['frames'],'wrong final timeline length')
    def stream(p):
        return json.loads(call(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,avg_frame_rate,duration','-of','json',p]))['streams'][0]
    actual=[]
    for s in manifest['shots']:
        t=stream(root/'renders'/(s['file']+'.mp4')); require(int(t['nb_frames'])==s['frames'],'frame count mismatch on '+s['file']);actual.append([t['width'],t['height']])
    first_size=actual[0];require(all(x==first_size for x in actual),'mixed shot dimensions')
    proof=root/'revision_quality_proof'; files=[proof/x for x in ('Chief_Original_1080export.png','Chief_Native1080_24spp.png')]
    imgs=[]
    for f in files:
        with Image.open(f) as im: imgs.append(im.convert('L'))
    require(imgs[0].size==imgs[1].size==(1080,1920),'proof dimensions unexpected')
    ss=wssim(*imgs)
    xx=[np.asarray(im,dtype=np.float64) for im in imgs]
    # Edge-energy proxy may increase with noise; not a resolution or sharpness proof.
    gm=[round(float((abs(np.diff(x,axis=0)).mean()+abs(np.diff(x,axis=1)).mean())*.5),5) for x in xx]
    er=float(np.mean((xx[0]-xx[1])**2))
    return {'source_shots':len(actual),'source_frames':first,'source_fps':manifest['fps'],'source_duration':manifest['duration'],'shot_encode_dimensions':first_size,'final':stream(next(root.glob('*FINAL*1080p.mp4'))),'mobile':stream(next(root.glob('*Mobile_Preview.mp4'))),'proof_pixels_wh':[1080,1920],'existing_proof_log':(proof/'chief_sharp.log').read_text().strip(),'proof_file_sha256':[digest(f) for f in files], 'still_pair_luma_window8_ssim':round(ss,6),'still_pair_luma_psnr_db':round(10*math.log10(255**2/er),4) if er else None,'mean_adjacent_luma_delta_old_new_0_to_255':gm,'limits':'Production shot counts from FFprobe container index, not an exhaustive packet decode. Existing stills change resolution, spp, filter and encoding simultaneously. SSIM compares outputs, not truth, luma delta is noise-sensitive, no causal attribution. No visibility masks supplied, cannot classify occlusion automatically.'}

def make_line_chart(path,w,h,step):
    # Rectilinear camera at z=2 aimed at the origin, fov=45 degrees. World bars are
    # exactly 'step' native pixels, bounded central panel over one virtual sensor.
    scene=json.loads(BEACON.read_text());scene['camera']={'position':[0,0,2],'target':[0,0,0],'up':[0,1,0],'fov_y_degrees':45}
    scene['light']['direction']=[0,0,-1]
    left=(w//4//step)*step;count=(w//2)//step;count-=count%2
    unit=4*math.tan(math.radians(22.5))/h
    scene['materials']=[dict(scene['materials'][0],name=f'bar{i}',base_color=[v,v,v]) for i,v in enumerate([.12,.8])]
    oldnode=scene['nodes'][0];scene['meshes']=[];scene['nodes']=[]
    for g in range(2):
        verts=[];ii=[]
        for j in range(g,count,2):
            x1=(left+j*step-w/2)*unit; x2=x1+step*unit
            vs=[[x1,-h*.1*unit,0],[x2,-h*.1*unit,0],[x2,h*.1*unit,0],[x1,h*.1*unit,0]]
            k=len(verts);verts.extend({'position':v,'normal':[0,0,1],'uv':[0,0]} for v in vs);ii.extend([k,k+1,k+2,k,k+2,k+3])
        scene['meshes'].append({'name':f'bar-mesh-{g}','material':g,'vertices':verts,'indices':ii})
        scene['nodes'].append(dict(oldnode,name=f'bar-node-{g}',meshes=[g]))
    path.write_text(json.dumps(scene));return left,left+count*step

def chart_signal(p,y,left,right):
    w,h,c,data=read_pnm(p);require(c==3 and 0<=y<h and 0<=left<right<=w,'chart crop outside')
    start=(y*w+left)*3; return list(data[start:start+3*(right-left):3])

def native_chart(binary,d):
    scene=d/'native-fine.scene.json';w,h=1080,1920;lo,hi=make_line_chart(scene,w,h,1)
    raw=d/'native.ppm';lower=d/'lower.ppm'
    for sw,sh,p in [(1080,1920,raw),(720,1280,lower)]:call([binary,'render',scene,p,sw,sh]);require(read_pnm(p)[:3]==(sw,sh,3),'mismatched native raster dimensions')
    native=chart_signal(raw,h//2,lo,hi); lower_line=chart_signal(lower,640,0,720)
    # Explicit pixel-center bilinear 720 -> 1080 comparison; no assumption that film used this filter.
    up=[]
    for x in range(lo,hi):
        u=(x+.5)*(2/3)-.5;i=int(math.floor(u));f=u-i
        up.append((1-f)*lower_line[i]+f*lower_line[i+1])
    m,small=modulation(native,1),modulation(up,1)
    require(m>.15 and m>abs(small)*2+0.04,'native one-pixel lines did not resolve better than upscaled comparison')
    return {'native_chart':[1080,1920],'lower_chart':[720,1280],'pattern':'one-pixel alternating neutral bars at native centerline','native_modulation':round(m,5),'lower_then_explicit_bilinear_modulation':round(small,5),'native_sha256':digest(raw),'renderer':'actual CPU reference raster, not a GPU/production-rate claim'}

def quality_backend(binary,d,gpu):
    w,h=96,96;scene=d/'fine96.scene.json';lo,hi=make_line_chart(scene,w,h,2)
    backend='cuda' if gpu else 'cpu'
    def render(den):
        p=d/(backend+den+'.ppm')
        info=call([binary,'trace-quality',scene,p,w,h,4,2,backend,den])
        return p,info
    raw,ri=render('off');detail,di=render(backend+'-detail')
    ref=modulation(chart_signal(raw,h//2,lo,hi),2); filtered=modulation(chart_signal(detail,h//2,lo,hi),2)
    require(ref>.1 and filtered>=ref*.9,'detail preset loses >10% matched line contrast')
    rawmeta,filteredmeta=json.loads(ri),json.loads(di)
    for epoch,den in [(rawmeta,'off'),(filteredmeta,backend+'-detail')]:
        require(epoch['backend']==backend and epoch['denoiser']==den and epoch['native_resolution'] is True and [epoch['width'],epoch['height']]==[w,h], 'backend/size/denoiser provenance mismatch')
        require(epoch['compute_seconds']>0 and epoch['wall_seconds']>=epoch['compute_seconds'], 'timing or backend evidence invalid')
    require(rawmeta['denoise_used_cuda'] is False and filteredmeta['denoise_used_cuda'] is gpu, 'device-filter provenance mismatch')
    message={'trace_backend_requested':backend,'raw_cli':rawmeta,'detail_cli':filteredmeta,'raw_modulation':round(ref,5),'detail_modulation':round(filtered,5),'retained_fraction':round(filtered/ref,5)}
    if gpu:
        # An actual GPU claim needs positive device evidence in addition to backend selection.
        status=call([binary,'gpu-doctor']);require('CUDA device:' in status and 'kernel' in status,'positive CUDA driver/kernel report missing')
        raster=d/'device-raster.ppm';rs=call([binary,'raster',scene,raster,w,h,4,'no-shadows']);require(read_pnm(raster)[:3]==(w,h,3),'GPU raster resolution');raster_m=modulation(chart_signal(raster,h//2,lo,hi),2)
        rs=json.loads(rs);require(raster_m>.1 and rs['backend']=='cuda-raster' and rs['native_resolution'] is True and rs['compute_seconds']>0 and rs['width']==w and rs['height']==h,'unknown raster backend or lost bars')
        message.update(doctor=status[:1000],raster_cli=rs,raster_modulation=round(raster_m,5))
    bad=d/'invalid-quality.ppm'
    call([binary,'trace-quality',scene,bad,w,h,4,2,backend,'nonexistent'],False);require(not bad.exists(),'invalid quality wrote output')
    return message

def sequence(binary,d,long_clip=False):
    """Actual CLI, not a checker testing its own manifest. Operates ONLY on tmp."""
    import shutil
    root=d/'sequence-assets';root.mkdir()
    for name in ['a','b','c']:
        (root/(name+'.scene.json')).write_bytes((d/(name+'.scene.json')).read_bytes())
    out=d/'actual'; files=['a.scene.json','b.scene.json','hold:b.scene.json']
    def run(o=out,w=64,h=96,fps=12,backend='cpu-raster',spp=1,filters='none',frames=files,opts=(),good=True):
        result=call([binary,'sequence',root,o,w,h,fps,backend,spp,filters,*opts,*frames],good)
        return json.loads(result.strip().splitlines()[-1]) if good else None
    first=run(opts=['--max-new=1'])
    require(first=={'complete':False,'rendered':1,'reused':0},'incomplete run must be marked incomplete')
    initial=out/'f000000.ppm'; x=digest(initial); ts=initial.stat().st_mtime_ns
    def resumed():
        return digest(initial)==x and initial.stat().st_mtime_ns==ts
    second=run()
    require(second=={'complete':True,'rendered':2,'reused':1} and resumed(),'resume overwrote or missed the committed frame')
    third=run()
    require(third=={'complete':True,'rendered':0,'reused':3} and resumed(),'unnecessary rerender on complete resume')
    cfg=json.loads((out/'sequence.json').read_text())
    require([cfg['native_width'],cfg['native_height'],cfg['backend'],cfg['upscaled'],cfg['fps'],cfg['frame_count']]==[64,96,'cpu-raster',False,12,3],'native manifest provenance incorrect')
    images=[out/f'f{i:06}.ppm' for i in range(3)]; checks=[digest(f) for f in images]
    for i,f in enumerate(images):
        require(read_pnm(f)[:3]==(64,96,3),'image size disagrees with manifest');spec=json.loads(f.with_suffix('.json').read_text())['spec']
        require(spec['frame']==i and spec['pts']==i and spec['time_base_den']==12 and spec['file']==f.name,'PTS mismatch')
    require(checks[0]!=checks[1] and checks[1]==checks[2],'intended motion or explicit hold wrong')
    failures=[]
    def negative(label,**kw):
        run(good=False,**kw);failures.append(label)
    negative('width mismatch',w=63);negative('FPS mismatch',fps=24);negative('changed denoiser',filters='not-a-mode')
    negative('unknown backend',backend='bogus');negative('negative dimensions',w=-1)
    negative('ambiguous duplicate',o=d/'dup',frames=['a.scene.json','a.scene.json'])
    negative('hold changes picture',o=d/'bad-hold',frames=['a.scene.json','hold:b.scene.json'])
    negative('first-frame hold',o=d/'lead-hold',frames=['hold:a.scene.json'])
    raw=(root/'a.scene.json').read_bytes(); (root/'a.scene.json').write_bytes((root/'c.scene.json').read_bytes())
    negative('content-edited scene, same path');(root/'a.scene.json').write_bytes(raw)
    missing=d/'missing';shutil.copytree(out,missing);(missing/'f000001.ppm').unlink()
    negative('deleted committed frame',o=missing)
    corrupt=d/'corrupt';shutil.copytree(out,corrupt);q=corrupt/'f000000.ppm'
    data=bytearray(q.read_bytes());data[-1]^=1;q.write_bytes(data)
    negative('one-byte corruption',o=corrupt)
    spoof=d/'spoof';shutil.copytree(out,spoof);q=spoof/'f000000.json'
    j=json.loads(q.read_text());j['spec']['native_width']=1080;q.write_text(json.dumps(j))
    negative('forged frame size',o=spoof)
    require([digest(f) for f in images]==checks,'negative tests affected unchanged good sequence')
    evid={'pause':first,'resume':second,'rescan':third,'negative_cases_rejected':failures,'holds_are_explicit':True,'gpu_claim':False,'frame_hashes':checks}
    if long_clip:
        import sys
        from fractions import Fraction
        cfg=json.loads((root/'a.scene.json').read_text());cam=cfg['camera']
        poses=[]
        target=cam['target']; dx,dy,dz=(cam['position'][i]-target[i] for i in range(3))
        for i in range(36):
            ang=2*math.pi*i/36;cam['position']=[target[0]+dx*math.cos(ang)+dz*math.sin(ang),target[1]+dy,target[2]+dz*math.cos(ang)-dx*math.sin(ang)]
            q=root/f'orbit{i:02}.scene.json';q.write_text(json.dumps(cfg));poses.append(q.name)
        # 12 fps, 720 actual frames; the camera orbits every 3 s to keep fixtures small.
        frames60=poses*20;out60=d/'sixty'
        cmd=[binary,'sequence',root,out60,48,64,12,'cpu-raster',1,'none',*frames60]
        r=json.loads(call(cmd,timeout=90));require(r['complete'] and r['rendered']==720,'60-second render incomplete')
        mp=d/'clip.mkv';enc=json.loads(call([sys.executable,ROOT/'python/p37_sequence_encode.py',out60,mp],timeout=70))
        require(enc['native_rgb_exact'] and enc['decoded_frames']==720 and enc['duration_s']==60,'lossless decode mismatch')
        pts=json.loads(call(['ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_entries','packet=pts_time','-of','json',mp]))['packets']
        actual=[Fraction(x['pts_time']) for x in pts]
        require(len(actual)==720 and all(abs(t-Fraction(i,12))<=Fraction(1,1000) for i,t in enumerate(actual)),'container PTS drift/order beyond 1 ms')
        evid['60_second_lowres_orbit']={'fps':12,'frames':720,'native':[48,64],'lossless_rgb_exact':True,'all_pts_within_ms':1,'limits':'small deterministic CPU diagnostic, repeating 36-view camera orbit, no production scene, GPU or voice'}
    return evid


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--binary',type=Path,default=ROOT/'build/meshyni');p.add_argument('--film-root',type=Path);p.add_argument('--engine-sequence',action='store_true');p.add_argument('--timeline-60',action='store_true');p.add_argument('--quality-backend',choices=['cpu','cuda']);p.add_argument('--visible-mask',type=Path);p.add_argument('--solo-mask',type=Path);p.add_argument('--report',type=Path)
    args=p.parse_args();report={};bad=False
    def check(k,func):
        nonlocal bad
        try:report[k]={'status':'PASS','evidence':func()}
        except Exception as e:bad=True;report[k]={'status':'FAIL','error':str(e)}
    with tempfile.TemporaryDirectory(prefix='meshyni-p37-qa-') as tmp:
        d=Path(tmp); binary=args.binary.resolve()
        check('frequency_specific_diagnostic',chart);check('visibility_diagnostic',test_masks);check('existing_cpu_trace',lambda:cpu(binary,d))
        check('native_1080_calibrated_chart',lambda:native_chart(binary,d))
        if args.engine_sequence or args.timeline_60:check('p37_sequence_adversarial',lambda:sequence(binary,d,args.timeline_60))
        if args.quality_backend:check('p37_backend_detail',lambda:quality_backend(binary,d,args.quality_backend=='cuda'))
    if args.visible_mask or args.solo_mask:check('registered_subject_masks',lambda:assess_masks(read_pnm(args.visible_mask),read_pnm(args.solo_mask)))
    if args.film_root:check('archived_film_provenance',lambda:film(args.film_root))
    report['unclaimed']=['native production still does not prove entire film native 1080',('CUDA not requested' if args.quality_backend!='cuda' else 'CUDA test limited to 96x96'),'no scene fixes, no claim of benchmark targets or visual approval']
    data=json.dumps(report,indent=2,allow_nan=False);print(data)
    if args.report: args.report.write_text(data+'\n')
    return int(bad)
if __name__=='__main__':raise SystemExit(main())
