#!/usr/bin/env python3
"""Phase 5 independent acceptance: original scene, real SDK/native CLI/MCP; no network/GPU.
Run: python3 -B tests/p5_integration_check.py --binary build-p5/meshyni
Optional --evidence fresh-dir exports PNG, editable native scene, capture and JSON checks.
"""
import argparse
import base64
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples/p5_qa"
W, H = 240, 180
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "python"))

def need(condition, message):
    if not condition:
        raise AssertionError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def rgb(path):
    data = path.read_bytes()
    match = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255(?:\r\n|\n)", data)
    need(match and (int(match[1]), int(match[2])) == (W,H), "wrong P6 resolution/format")
    payload = data[match.end():]
    need(len(payload) == W*H*3, "wrong RGB payload length")
    return payload

def png(pixels):
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data)))
    rows = b"".join(b"\0"+pixels[i:i+W*3] for i in range(0,len(pixels),W*3))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",struct.pack(">IIBBBBB",W,H,8,2,0,0,0))
            + chunk(b"IDAT",zlib.compress(rows,9)) + chunk(b"IEND",b""))

def req(i, method, params=None):
    r = {"jsonrpc":"2.0", "method":method}
    if i is not None:
        r["id"] = i
    if params is not None:
        r["params"] = params
    return r

def ask(i, name, **kwargs):
    return req(i,"tools/call",{"name":name,"arguments":kwargs})

def mcp(binary, workspace, tools, write=False, render=False):
    start = [req(1,"initialize",{"protocolVersion":"2025-06-18","capabilities":{},
                 "clientInfo":{"name":"independent-p5-qa","version":"1"}}),
             req(None,"notifications/initialized",{}), req(2,"tools/list",{})]
    expected_ids = [r["id"] for r in start+tools if "id" in r]
    env = {"PATH":os.defpath,"PYTHONPATH":str(REPO/"python"),"PYTHONDONTWRITEBYTECODE":"1",
           "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
           "HOME":str(workspace.parent/"test-home"),"XDG_CONFIG_HOME":str(workspace.parent/"test-home"/"config")}
    argv = [sys.executable,"-B","-P","-m","meshyni.mcp_server","--root",str(workspace),"--executable",str(binary)]
    if write: argv.append("--allow-write")
    if render: argv.append("--allow-render")
    result = subprocess.run(argv,input="".join(json.dumps(r)+"\n" for r in start+tools),
                            timeout=45,cwd=workspace,capture_output=True,text=True,env=env)
    need(result.returncode==0, "stdio process failed: " + result.stderr[-500:])
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    need([r.get("id") for r in rows]==expected_ids,"missing, duplicate or unexpected stdio response")
    need(all(r.get("jsonrpc")=="2.0" for r in rows), "invalid JSON-RPC version")
    need(rows[0]["result"]["protocolVersion"]=="2025-06-18", "unexpected protocol capability")
    return {r["id"]:r for r in rows}

def extract(response, operation):
    need("error" not in response,"unexpected RPC error: "+str(response)[:600])
    result=response["result"]
    payload=result["structuredContent"]
    need(not result["isError"] and payload["ok"] and payload["operation"]==operation,
         "native tool failed: "+str(payload)[:600])
    need(json.loads(result["content"][0]["text"])==payload,"structured and human results disagree")
    return payload

def refused(reply):
    if "error" in reply:
        need(reply["error"]["code"] in {-32602,-32601,-32600}, "unexpected RPC failure")
        return reply["error"]["code"]
    content=reply["result"]
    need(content["isError"] and not content["structuredContent"]["ok"],"request unexpectedly accepted")
    return content["structuredContent"]["error"]["code"]

def synthetic_gltf(where):
    where.mkdir()
    views=[]; acc=[]; raw=bytearray()
    def view(data):
        raw.extend(b'\0'*(-len(raw)%4))
        index=len(views)
        views.append({"buffer":0,"byteOffset":len(raw),"byteLength":len(data)})
        raw.extend(data)
        return index
    def attr(dtype,t,count,fmt,values,**extra):
        i=len(acc)
        acc.append(dict(bufferView=view(struct.pack("<"+fmt,*values)),componentType=dtype,
                        type=t,count=count,**extra))
        return i
    p=attr(5126,"VEC3",3,"9f",[-.5,0,0,.5,0,0,0,1,0],min=[-.5,0,0],max=[.5,1,0])
    n=attr(5126,"VEC3",3,"9f",[0,0,1]*3)
    j=attr(5121,"VEC4",3,"12B",[0]*12)
    w=attr(5126,"VEC4",3,"12f",[1,0,0,0]*3)
    # Middle vertex is the only nonzero displacement in this sparse morph target.
    morph=len(acc)
    acc.append({"componentType":5126,"type":"VEC3","count":3,"min":[0,0,0],"max":[0,.125,0],
                "sparse":{"count":1,"indices":{"bufferView":view(b"\x01"),"componentType":5121},
                          "values":{"bufferView":view(struct.pack("<3f",0,.125,0))}}})
    t=attr(5126,"SCALAR",2,"2f",[0,1],min=[0],max=[1])
    tr=attr(5126,"VEC3",2,"6f",[0,0,0,.25,.1,0])
    doc={"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],
         "nodes":[{"name":"Beacon hinge"},{"name":"Beacon flap","mesh":0,"skin":0}],
         "meshes":[{"name":"Flap", "weights":[0.5], "primitives":[{"attributes":{
             "POSITION":p,"NORMAL":n,"JOINTS_0":j,"WEIGHTS_0":w}, "material":0,"targets":[{"POSITION":morph}]}]}],
         "materials":[{"name":"Amber flag","alphaMode":"BLEND","pbrMetallicRoughness":{"baseColorFactor":[1,.4,0,.8]}}],
         "skins":[{"joints":[0]}],"animations":[{"name":"Signal","samplers":[{"input":t,"output":tr}],
                           "channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}]}],
         "buffers":[{"uri":"flag.bin","byteLength":len(raw)}],"accessors":acc,"bufferViews":views}
    write_json(where/"flag.gltf",doc)
    (where/"flag.bin").write_bytes(raw)
    return morph

def native_payload(out):
    return out["data"]

def run(binary, work, evidence):
    from meshyni.sdk import Meshyni, MeshyniError
    a,b=work/"sdk",work/"mcp"
    a.mkdir(); b.mkdir()
    testhome=work/"test-home"; testhome.mkdir()
    batch="beacon.batch.json"; scene="beacon.scene.json"; preview="beacon.ppm"
    shutil.copyfile(EXAMPLE/batch,a/batch)
    report={"suite":"meshyni.p5.independent","schema_version":1,"backend":"native CPU preview",
            "width":W,"height":H,"binary_sha256":sha(binary.read_bytes()),"checks":{}}
    ok=report["checks"]
    api=Meshyni(a,executable=binary,timeout_s=12)
    result=api.call("scene_edit",asset="@new",batch=batch,output=scene)
    need(result["ok"] and result["outputs"]==[scene],"SDK scene publication failed")
    inspected=native_payload(api.call("scene_inspect",asset=scene))["report"]
    need(inspected["counts"]["meshes"]==8 and inspected["counts"]["triangles_unique"]==96,
         "original recipe should create eight boxes with 96 triangles")
    need(inspected["camera"]["target"]==[0,.44,0] and
         {m["name"] for m in inspected["materials"]}>={"saffron","stone","lagoon","midnight"},
         "camera/material fidelity")
    need(api.call("validate",asset=scene)["data"]["valid"],"scene invalid")
    api.call("render",asset=scene,output=preview,width=W,height=H)
    pixels=rgb(a/preview)
    cs=collections.Counter(zip(pixels[::3],pixels[1::3],pixels[2::3]))
    warm=sum(k for (r,g,bl),k in cs.items() if r>g+16 and g>bl+16)
    green=sum(k for (r,g,bl),k in cs.items() if g>r+24 and bl>r+24)
    need(warm>100 and green>100 and len(cs)>=8 and max(cs.values())<W*H*.92,
         "preview missing warm core, teal rails or visible composition")
    ok["sdk_original_brief"]={"triangles":96,"nodes":inspected["counts"]["nodes"],"warm_pixels":warm,
                              "teal_pixels":green,"unique_colors":len(cs)}
    tools=[ask(3,"scene_edit_inline",asset="@new",ops=read_json(a/batch)["ops"],output=scene),ask(4,"scene_inspect",asset=scene),
           ask(5,"render",asset=scene,output=preview,width=W,height=H)]
    replies=mcp(binary,b,tools,True,True)
    for i,name in [(3,"scene_edit_inline"),(4,"scene_inspect"),(5,"render")]:
        extract(replies[i],name)
    previews=[part for part in replies[5]["result"]["content"] if part["type"]=="image"]
    need(len(previews)==1 and previews[0]["mimeType"]=="image/png","no viewable PNG in MCP response")
    embedded=base64.b64decode(previews[0]["data"],validate=True)
    need(embedded[:8]==b"\x89PNG\r\n\x1a\n" and struct.unpack(">2I",embedded[16:24])==(W,H),
         "embedded preview format/size differs from the native output")
    pos=8; parts=[]
    while pos < len(embedded):
        length,kind=struct.unpack_from(">I4s",embedded,pos)
        need(length<=len(embedded)-pos-12,"truncated PNG chunk")
        chunk=embedded[pos+8:pos+8+length]
        checksum=struct.unpack_from(">I",embedded,pos+length+8)[0]
        need(zlib.crc32(kind+chunk)==checksum,"bad PNG checksum")
        if kind==b"IDAT": parts.append(chunk)
        pos+=12+length
    infl=zlib.decompressobj()
    rows=infl.decompress(b"".join(parts),H*(W*3+1)+1)
    correct=b"".join(b"\0"+pixels[k:k+W*3] for k in range(0,len(pixels),W*3))
    need(infl.eof and rows==correct,"embedded PNG does not contain native RGB result")
    ok["inline_agent_workflow"]={"authored_without_batch_file_in_workspace":not (b/batch).exists(),
                                 "image_sha256":sha(embedded),"embedded_dimensions":[W,H]}
    need(native_payload(extract(replies[4],"scene_inspect"))["report"]==inspected,"scene report differs across SDK/MCP")
    need((a/scene).read_bytes()==(b/scene).read_bytes() and rgb(b/preview)==pixels,
         "independent cold scene/image bytes differ")
    ok["mcp_roundtrip"]={"handshake":"2025-06-18","transports":["SDK","stdio MCP"],
            "same_scene_bytes":True,"same_pixels":True,"scene_sha256":sha((a/scene).read_bytes()),
            "rgb_sha256":sha(pixels),"ppm_sha256":sha((a/preview).read_bytes())}
    edit="change.batch.json"; scene2="control.scene.json"
    write_json(a/edit,{"version":1,"ops":[{"op":"edit_material","material":"saffron","base_color":[.03,.1,.9]}]})
    api.call("scene_edit",asset=scene,batch=edit,output=scene2)
    api.call("render",asset=scene2,output="control.ppm",width=W,height=H)
    alt=rgb(a/"control.ppm")
    changed=sum(pixels[i:i+3]!=alt[i:i+3] for i in range(0,len(alt),3))
    need(100<changed<W*H*.20,"material edit should change the lamp core, not the entire frame")
    need((a/scene).read_bytes()==(b/scene).read_bytes(),"edit modified source scene")
    seq=native_payload(api.call("sequence",frames=[scene,scene2],output="sequence",width=96,height=72,
                            fps=12,backend="cpu",spp=1,denoise="off"))
    framepaths=sorted((a/"sequence").glob("*.ppm"))
    need(seq["complete"] and len(framepaths)==2 and framepaths[0].read_bytes()!=framepaths[1].read_bytes(),
         "CPU sequence failed to render two distinct scene states")
    ok["bounded_sequence"]={"frames":2,"fps":12,"dimensions":[96,72],
                            "frame_sha256":[sha(f.read_bytes()) for f in framepaths]}
    ok["subsequent_edit"]={"changed_pixels":changed,"original_unchanged":True}
    read=mcp(binary,b,[ask(3,"scene_inspect",asset=scene),ask(4,"render",asset=scene,output="read.ppm",width=40,height=40)])
    extract(read[3],"scene_inspect")
    names={x["name"] for x in read[2]["result"]["tools"]}
    need({"scene_inspect","rig_inspect","inspect"}<=names and not ({"render","scene_edit","convert"}&names),
         "read-only advertised capability mismatch")
    ok["read_only"]={"tools":sorted(names),"render_denied":refused(read[4])}
    need(not (b/"read.ppm").exists(),"read-only mode created output")

    # All test paths, including the sibling and symlink, are benign scratch fixtures.
    (work/"sibling.ppm").write_text("untouched")
    (b/"alias.scene.json").symlink_to(b/scene)
    (b/"malformed.json").write_text('{"version":')
    bad_calls=[ask(3,"inspect",asset="../sibling.ppm"),ask(4,"inspect",asset="alias.scene.json"),
               ask(5,"render",asset=scene,output=preview,width=40,height=40),
               ask(6,"render",asset=scene,output="wrong.ppm",width=99999,height=16),
               ask(7,"scene_edit",asset=scene,batch="malformed.json",output="wrong.scene.json"),
               ask(8,"sequence",frames=[scene]*5,output="wrongframes"),
               ask(9,"not_a_tool"),ask(10,"inspect",asset=scene,extra_parameter=1)]
    bad=mcp(binary,b,bad_calls,True,True)
    labels=["parent_path","symlink","overwrite","resolution_limit","invalid_batch","frame_limit","unregistered_tool","extra_parameter"]
    ok["refusals"]={name:refused(bad[i+3]) for i,name in enumerate(labels)}
    need(not any((b/name).exists() for name in ["wrong.ppm","wrong.scene.json","wrongframes"]) and
         (work/"sibling.ppm").read_text()=="untouched" and rgb(b/preview)==pixels,"failure changed a source or destination")
    try: api.call("not_a_tool")
    except MeshyniError as err: ok["refusals"]["sdk_unknown_operation"]=err.code
    else: raise AssertionError("SDK accepted unknown operation")
    try: Meshyni(a,executable=binary,timeout_s=301)
    except MeshyniError as err: ok["refusals"]["unbounded_timeout"]=err.code
    else: raise AssertionError("SDK accepted timeout exceeding 300 seconds")
    morph=synthetic_gltf(a/"source")
    before={f.name:sha(f.read_bytes()) for f in (a/"source").iterdir()}
    prepared=native_payload(api.call("prepare_gltf",asset="source/flag.gltf",output="prepared"))
    asset=prepared["asset"]; out=a/asset; packed=read_json(out)
    acc=packed["accessors"][morph]; need("sparse" not in acc,"morph not expanded")
    view=packed["bufferViews"][acc["bufferView"]]
    buf=(out.parent/packed["buffers"][view["buffer"]]["uri"]).read_bytes()
    vals=struct.unpack_from("<9f",buf,view.get("byteOffset",0)+acc.get("byteOffset",0))
    need(vals==(0,0,0,0,.125,0,0,0,0),"sparse coordinate changed")
    need(any("opaque" in note.lower() for note in prepared["approximations"]),"alpha approximation not disclosed")
    rig=native_payload(api.call("rig_inspect",asset=asset))
    need(rig["skin_count"]==1 and rig["joint_count"]==1 and rig["weighted_vertices"]==3 and
         rig["morph_target_count"]==1 and rig["clips"][0]["name"]=="Signal","loss of rig or animation after preparation")
    api.call("pose",asset=asset,clip="Signal",seconds=.0,output="start.scene.json")
    api.call("pose",asset=asset,clip="Signal",seconds=1.,output="end.scene.json")
    def xyzs(file):
        mesh=read_json(file)["meshes"][0]
        return [v["position"] if isinstance(v,dict) else v[:3] for v in mesh["vertices"]]
    start,end=xyzs(a/"start.scene.json"),xyzs(a/"end.scene.json")
    need(len(start)==len(end)==3 and all(abs((v1[0]-v0[0])-.25)<1e-5 for v0,v1 in zip(start,end)),
         "preserved animation did not move every vertex by the known 0.25 m")
    after={f.name:sha(f.read_bytes()) for f in (a/"source").iterdir()}
    need(before==after,"source folder changed")
    ok["gltf_prepare"]={"input_files_sha256":before,"source_unchanged":True,"weighted_vertices":3,
                    "morph_element_1_y_m":vals[4],"clip":"Signal","delta_x_m":.25,
                    "disclosed_approximations":prepared["approximations"]}
    need(not list(work.rglob(".meshyni-sdk-*")), "stale SDK staging files")
    need(not list(testhome.iterdir()),"MCP setup wrote account-level configuration")
    ok["no_global_mcp_setup"]={"isolated_home_remained_empty":True,"transport":"local stdio"}
    report["exclusions"]=["No CUDA renderer or GPU performance claim in this CPU check.",
        "No global configuration, resident server, or external services are required by this run.",
        "Checks cover documented interface contracts, not adversarial sandbox certification."]
    report["pass"]=True
    if evidence:
        evidence.mkdir(parents=False,exist_ok=False)
        shutil.copyfile(a/scene,evidence/scene)
        (evidence/"beacon.png").write_bytes(png(pixels))
        write_json(evidence/"native-inspection.json",inspected)
        write_json(evidence/"report.json",report)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary",required=True,type=Path)
    parser.add_argument("--evidence",type=Path)
    args=parser.parse_args()
    try:
        binary=args.binary.resolve(strict=True)
        need(not args.evidence or not args.evidence.exists(),"evidence destination must be new")
        with tempfile.TemporaryDirectory(prefix="meshyni-p5-qa-") as tmp:
            print(json.dumps(run(binary,Path(tmp).resolve(),args.evidence),indent=2))
    except Exception as err:
        print(json.dumps({"pass":False,"reason":type(err).__name__+": "+str(err)}))
        return 1
    return 0
if __name__=="__main__":
    raise SystemExit(main())
