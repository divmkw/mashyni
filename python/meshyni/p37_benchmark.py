#!/usr/bin/env python3
"""Matched, bounded native path-trace benchmark. Source and output never share paths."""
import argparse, hashlib, json, math, os, platform, re, shutil, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = {
    "shadow": "examples/p2_demo/shadow.scene.json",
    "donut": "examples/donut/donut.scene.json",
    "portrait-groom": "examples/p36_demo/integration/render/groom_fine.scene.json",
    "cloth": "examples/p4_demo/verified/cloth_sphere.json",
    "particles": "examples/p4_demo/verified/fluid_coupled.json",
    "office-motion": "examples/p37_benchmark/office_frame0.scene.json",
}
STAGES = ("setup_seconds","packing_seconds","bvh_seconds","upload_seconds","kernel_seconds",
          "download_seconds","denoise_seconds","encode_seconds")
def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def percentile(seq,p):
    if not seq: return None
    a=sorted(seq); k=(len(a)-1)*p; lo=int(k); return a[lo]+(a[min(lo+1,len(a)-1)]-a[lo])*(k-lo)
def summary(seq):
    seq=[x for x in seq if x is not None]
    return {"n":len(seq),"p50":percentile(seq,.50),"p95":percentile(seq,.95)}
def read_pfm(path, wh):
    with path.open("rb") as f:
        if f.readline()!=b"PF\n": raise ValueError("Expected a native RGB PFM")
        if tuple(map(int,f.readline().split()))!=tuple(wh): raise ValueError("Unexpected native resolution")
        if float(f.readline())!=-1.0: raise ValueError("Unexpected radiance scale or byte order")
        data=f.read(12*wh[0]*wh[1]+1)
    if len(data)!=12*wh[0]*wh[1]: raise ValueError("Short or surplus PFM data")
    x=np.frombuffer(data,dtype="<f4").reshape(wh[1],wh[0],3)[::-1]
    if not np.isfinite(x).all(): raise ValueError("non-finite radiance")
    return x
def metric(a,b):
    if a.shape!=b.shape: raise ValueError("frame dimensions differ")
    d=b.astype(np.float64)-a; l2=float(np.linalg.norm(d.ravel())/max(float(np.sqrt(np.sum(np.square(a,dtype=np.float64)))),1e-12))
    # Scene-linear relative L2 for equivalence. Display-referred 8x8 local SSIM and
    # mean horizontal/vertical gradient retention for diagnostics (not perceptual proof).
    def luma(x):
        rgb=np.maximum(x,0); rgb=rgb/(1+rgb)
        return np.sum(rgb*np.array([.2126,.7152,.0722]),axis=2)
    x,y=luma(a),luma(b)
    def blocks(v):
        h,w=v.shape
        return v[:h//8*8,:w//8*8].reshape(h//8,8,w//8,8).transpose(0,2,1,3).reshape(-1,64)
    X,Y=blocks(x),blocks(y); mx,my=X.mean(1),Y.mean(1)
    dx,dy=X-mx[:,None],Y-my[:,None]
    s=(2*mx*my+1e-4)*(2*(dx*dy).mean(1)+.0009)/((mx**2+my**2+.0001)*((dx**2+dy**2).mean(1)+.0009))
    def grad(v): return float((np.abs(np.diff(v,axis=0)).mean()+np.abs(np.diff(v,axis=1)).mean())/2)
    ga,gb=grad(x),grad(y)
    return {"linear_nrmse":l2,"max_absolute_linear":float(np.abs(d).max()),"linear_rmse":float(np.sqrt(np.mean(d*d))),"local_ssim_reinhard_luma":float(s.mean()),"edge_energy_ratio":gb/ga if ga else None}
class GpuSampler:
    """Device-wide NVIDIA samples with host monotonic receipt timestamps. No silent zero."""
    def __init__(self,index):
        self.rows=[]; self.proc=None; self.thread=None; self.index=index
    def __enter__(self):
        if self.index is None or shutil.which("nvidia-smi") is None: return self
        self.proc=subprocess.Popen(["nvidia-smi","-i",str(self.index),"--query-gpu=utilization.gpu,memory.used,memory.total","--format=csv,noheader,nounits","--loop-ms=100"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
        def read():
            for line in self.proc.stdout:
                try:
                    sm,used,total=(int(v.strip()) for v in line.split(","))
                    self.rows.append((time.monotonic(),sm,used,total))
                except ValueError: pass
        self.thread=threading.Thread(target=read,daemon=True); self.thread.start()
        until=time.monotonic()+2.
        while not self.rows and self.proc.poll() is None and time.monotonic()<until: time.sleep(.025)
        return self
    def __exit__(self,*_):
        if self.proc:
            self.proc.terminate()
            try: self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
            self.thread.join(timeout=2); self.proc.stdout.close()
    def window(self,start,end):
        samples=[r for r in self.rows if start<=r[0]<=end]
        return {"n_gpu_samples":len(samples),"device_memory_peak_mib":max((r[2] for r in samples),default=None),"device_util_percent":summary([r[1] for r in samples]),"device_total_mib":samples[0][3] if samples else None}
def trace(binary,scene,out,args,sampler):
    cmd=[str(binary),"trace",str(scene),str(out),str(args.width),str(args.height),str(args.spp),str(args.bounces),args.backend]
    # File-backed process log cannot fill a pipe. Measure exec startup, compute, and output close.
    log=out.with_suffix(".log")
    with log.open("x") as f:
        started=time.monotonic()
        proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
        peak=None
        try:
            while proc.poll() is None:
                if args.backend=="cuda" and sampler.rows and sampler.rows[-1][3]-sampler.rows[-1][2]<1536:
                    raise RuntimeError("less than 1.5 GiB device-wide margin; frame stopped")
                if time.monotonic()-started>args.timeout: raise TimeoutError("frame timed out")
                try:
                    m=re.search(r"^VmHWM:\s+(\d+)",Path(f"/proc/{proc.pid}/status").read_text(),re.M)
                    if m: peak=max(peak or 0,int(m[1]))
                except (OSError,ValueError): pass
                time.sleep(.002)
        finally:
            if proc.poll() is None: proc.kill(); proc.wait()
        end=time.monotonic()
    raw=log.read_text(errors="replace")
    if proc.returncode: raise RuntimeError(f"CLI exited {proc.returncode}, see {log.name}: {raw[-300:]}")
    m=re.search(r" using (\S+) in ([\deE.+-]+) s \(compute time\)",raw)
    if not m or m[1]!=args.backend: raise ValueError("actual backend or compute timer missing/mismatched")
    image=read_pfm(out,(args.width,args.height))
    return {"argv":cmd,"image_sha256":sha(out),"image":out.name,"wall_seconds":end-started,"compute_seconds":float(m[2]),"sampled_rss_peak_kib":peak,"gpu":sampler.window(started,end),"stages":{k:(float(m[2]) if k=="kernel_seconds" and args.backend=="cuda" else None) for k in STAGES}},image
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","candidate","out"): p.add_argument("--"+flag,type=Path,required=flag!="candidate")
    p.add_argument("--fixture",choices=FIXTURES,default="office-motion")
    p.add_argument("--backend",choices=("cpu","cuda"),default="cpu"); p.add_argument("--gpu-index",type=int,default=0)
    for flag,default in (("width",96),("height",64),("spp",2),("bounces",2),("repeats",3),("timeout",120)):
        p.add_argument("--"+flag,type=int,default=default)
    a=p.parse_args(argv)
    if not (8<=a.width<=2160 and 8<=a.height<=2160 and a.width*a.height<=1080*1920 and 1<=a.spp<=64 and 1<=a.bounces<=8 and 1<=a.repeats<=9 and 1<=a.timeout<=600 and a.gpu_index==0): p.error("outside bounded settings")
    scenes=[ROOT/FIXTURES[a.fixture]]; binaries={"baseline":a.baseline.resolve()}
    if a.fixture=="office-motion": scenes+= [scenes[0].with_name(f"office_frame{i}.scene.json") for i in [1,2]]
    if a.candidate: binaries["candidate"]=a.candidate.resolve()
    for v in [*scenes,*binaries.values()]:
        if not v.is_file(): p.error(f"missing: {v}")
    # Per command and total work cap; split a heavy representative run explicitly.
    count=len(scenes)*len(binaries)*(1+a.repeats)
    if a.width*a.height*a.spp*a.bounces*count>2_000_000_000: p.error("experiment exceeds 2 billion sample-bounces; lower settings/repeats")
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    report={"schema":"meshyni.benchmark.v1","clock":"host monotonic","fixture":a.fixture,
       "settings":{"native_width":a.width,"native_height":a.height,"spp":a.spp,"bounces":a.bounces,"seed":42,"backend":a.backend,"repeats":a.repeats,"texture_filter_and_materials":"unchanged; original scenes"},
       "host":platform.uname()._asdict(),"python":platform.python_version(),"numpy":np.__version__,"scenes":[{"path":str(s.relative_to(ROOT)),"sha256":sha(s)} for s in scenes],
       "executables":{k:{"path":str(v),"sha256":sha(v),"version":subprocess.run([str(v),"--version"],capture_output=True,text=True,timeout=10,check=True).stdout.strip()} for k,v in binaries.items()},
       "process_model":"fresh process per frame. Round 0 = first observed process, not guaranteed cold OS cache; later rounds = warmed caches, not resident renderer.",
       "telemetry_scope":"SM/VRAM device-wide samples, not renderer-only; RSS process HWM sampled every 2ms; missing intervals are null.",
       "runs":[],"matched_frames":[],"error":None}
    try:
        with GpuSampler(a.gpu_index if a.backend=="cuda" else None) as sampler:
            if a.backend=="cuda":
                if not sampler.rows: raise RuntimeError("NVIDIA telemetry unavailable: cannot verify desktop headroom")
                if sampler.rows[-1][3]-sampler.rows[-1][2]<1536: raise RuntimeError("insufficient device-wide VRAM headroom")
            for r in range(a.repeats+1):
                for i,sc in enumerate(scenes):
                    imgs={}
                    # Alternate A/B order by pair to reduce wall-time ordering bias.
                    order=list(binaries) if (r+i)%2==0 else list(binaries)[::-1]
                    for k in order:
                        dest=out/f"{k}_r{r}_f{i}.pfm"
                        row,imgs[k]=trace(binaries[k],sc,dest,a,sampler)
                        report["runs"].append(dict(row,variant=k,round=r,frame=i))
                    if "candidate" in imgs: report["matched_frames"].append(dict(metric(imgs["baseline"],imgs["candidate"]),round=r,frame=i))
        report["summary"]={}
        for k in binaries:
            rows=[v for v in report["runs"] if v["variant"]==k]
            report["summary"][k]={name:{field:summary([v[field] for v in rows if (v["round"]>0)==warm]) for field in ("wall_seconds","compute_seconds","sampled_rss_peak_kib")} for name,warm in [("first_pass",False),("repeated",True)]}
            report["summary"][k]["deterministic_per_frame"]=all(len({v["image_sha256"] for v in rows if v["frame"]==i})==1 for i in range(len(scenes)))
            hashes={v["image_sha256"] for v in rows if v["round"]==0}
            report["summary"][k]["distinct_expected_frames"]=len(hashes)==len(scenes)
        if a.candidate:
            report["same_executable_control"]=report["executables"]["baseline"]["sha256"]==report["executables"]["candidate"]["sha256"]
            s=report["summary"]
            report["p50_wall_speedup"]=s["baseline"]["repeated"]["wall_seconds"]["p50"]/s["candidate"]["repeated"]["wall_seconds"]["p50"]
            report["linear_equivalence_pass"]=all(v["linear_nrmse"]<=1e-5 for v in report["matched_frames"])
    except Exception as e: report["error"]=str(e)
    finally: (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    ok=report["error"] is None and report.get("linear_equivalence_pass",True) and all(s["deterministic_per_frame"] and s["distinct_expected_frames"] for s in report.get("summary",{}).values())
    print(f"{'PASS' if ok else 'FAIL'}: {out/'report.json'}"+(f" ({report['error']})" if report["error"] else ""))
    return 0 if ok else 1
if __name__=="__main__": sys.exit(main())
