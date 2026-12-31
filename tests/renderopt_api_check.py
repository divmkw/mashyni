"""Bounded SDK/MCP and sequence proof; run with --cuda only on a free device."""
import argparse, json, os, pathlib, shutil, subprocess, sys, tempfile
P=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'python'))
from meshyni.sdk import Meshyni
p=argparse.ArgumentParser();p.add_argument('binary',type=pathlib.Path);p.add_argument('--cuda',action='store_true');a=p.parse_args()
exe=a.binary.resolve()
def check(x,m):
    if not x: raise RuntimeError(m)
def rpc(i,method,params=None):
    return {'jsonrpc':'2.0','id':i,'method':method,**({'params':params} if params is not None else {})}
with tempfile.TemporaryDirectory(prefix='meshyni-opt-api-') as d:
    root=pathlib.Path(d);src=root/'scene.json'
    shutil.copyfile(P/'examples/p2_demo/materials.scene.json',src)
    api=Meshyni(root,executable=exe)
    x=api.trace_quality('scene.json','legacy.pfm',32,24,4,2,'cpu','off')
    y=api.trace_opt('scene.json','optimized.pfm',32,24,4,2,'cpu','median','interactive','cached','random')
    check(x['ok'] and y['ok'] and (root/'legacy.pfm').read_bytes()==(root/'optimized.pfm').read_bytes(),'SDK optimized parity')
    out=api.trace_opt('scene.json','stratified.pfm',32,24,4,2,'cpu','median','interactive','cached','stratified')
    check(out['ok'] and (root/'stratified.pfm').read_bytes()!=(root/'legacy.pfm').read_bytes(),'SDK sampler')
    request=[rpc(1,'initialize',{'protocolVersion':'2025-06-18','capabilities':{},'clientInfo':{'name':'renderopt test','version':'1'}}),
             {'jsonrpc':'2.0','method':'notifications/initialized'},
             rpc(2,'tools/list'),
             rpc(3,'tools/call',{'name':'trace_opt','arguments':{'asset':'scene.json','output':'mcp.pfm','width':32,'height':24,'spp':4,'bounces':2,'backend':'cpu'}})]
    env=dict(os.environ,PYTHONPATH=str(P/'python'))
    result=subprocess.run([sys.executable,'-B','-m','meshyni.mcp_server','--root',str(root),'--executable',str(exe),'--allow-write','--allow-render'],input='\n'.join(map(json.dumps,request))+'\n',text=True,capture_output=True,env=env,check=True,timeout=60)
    replies={r['id']:r for r in map(json.loads,result.stdout.splitlines())}
    check('trace_opt' in {i['name'] for i in replies[2]['result']['tools']},'MCP advertise')
    check(not replies[3]['result']['isError'] and (root/'mcp.pfm').read_bytes()==(root/'legacy.pfm').read_bytes(),'MCP invocation')
    if a.cuda:
        src2=root/'moving.json';s=json.loads(src.read_text());s['camera']['position'][0]+=.1;src2.write_text(json.dumps(s))
        for mode,name in [('cuda-path','old-frames'),('cuda-path-opt','new-frames')]:
            r=api.sequence(['scene.json','moving.json'],name,32,24,12,mode,2)
            check(r['ok'],mode)
        old=root/'old-frames';new=root/'new-frames'
        aa=sorted(old.glob('*.ppm'));bb=sorted(new.glob('*.ppm'))
        check(len(aa)==len(bb)==2 and all(x.read_bytes()==y.read_bytes() for x,y in zip(aa,bb)),'optimized sequence parity')
        check(aa[0].read_bytes()!=aa[1].read_bytes(),'moving camera not rendered')
        frames=[json.loads(f.read_text()) for f in sorted(new.glob('*.json'))]
        records=[x for x in frames if 'cache_stats' in x]
        check(len(records)==2 and records[1]['cache_stats']['scene_upload_bytes']==0,'camera sequence cache')
        for mode,name in [('trace-progressive','progressive-a.pfm'),('trace-progressive-opt','progressive-b.pfm')]:
            cmd=[str(exe),mode,str(src),str(root/name),'32','24','8','4','2','cuda']
            if mode.endswith('-opt'): cmd+=['median','offline','cached','random']
            subprocess.run(cmd,check=True,capture_output=True,timeout=60)
        check((root/'progressive-a.pfm').read_bytes()==(root/'progressive-b.pfm').read_bytes(),'progressive retained parity')
print('PASS sdk and MCP exact legacy/cached parity, stratified change'+('; GPU sequence and progressive parity' if a.cuda else ''))
