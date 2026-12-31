"""Local, non-destructive glTF 2.0 -> Meshyni native rig-import preparation.

The adapter preserves supported geometry/rig/key bytes, not all shading. Native
rig-inspect remains the semantic validator. No network, plugins or shells.
"""
import base64
import binascii
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import struct

MiB = 1024**2
INPUT_BYTES, JSON_BYTES, DENSE_BYTES = 128*MiB, 12*MiB, 64*MiB
PIXELS_IN, PIXELS_TOTAL_IN, PIXELS_OUT = 24*MiB, 160*MiB, 16*MiB
MAX_IMAGES, MAX_ACCESSORS, MAX_VIEWS = 128, 16384, 32768
WIDTH = {5120:1, 5121:1, 5122:2, 5123:2, 5125:4, 5126:4}
COMPS = {"SCALAR":1, "VEC2":2, "VEC3":3, "VEC4":4, "MAT4":16}
EXTS = {"KHR_materials_"+s for s in
        ("clearcoat","specular","sheen","ior","anisotropy","transmission","volume",
         "iridescence","emissive_strength","unlit")}
FORMAT = {"image/png":"PNG","image/jpeg":"JPEG"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def integer(v, label, lo=0, hi=2**32-1):
    check(type(v) is int and lo <= v <= hi, "invalid "+label)
    return v


def entry(seq, i, label):
    return seq[integer(i, label, 0, len(seq)-1)]


def segs(path):
    s = os.fspath(path)
    check(isinstance(s,str) and 0 < len(s) <= 4096 and
          not any(c in s for c in "\\:%?#") and all(ord(c)>=32 for c in s),
          "invalid project-relative path")
    a = s.split("/")
    check(len(a)<=64 and all(p not in ("",".","..") for p in a),
          "path must stay within project and contain no dot segments")
    return a


@contextlib.contextmanager
def subdir(rootfd, names):
    f = os.dup(rootfd)
    try:
        for name in names:
            n = os.open(name, os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW, dir_fd=f)
            os.close(f)
            f = n
        yield f
    finally:
        os.close(f)


def read_file(rootfd, names, limit):
    with subdir(rootfd, names[:-1]) as d:
        fd = os.open(names[-1], os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW, dir_fd=d)
        with os.fdopen(fd,"rb") as f:
            st = os.fstat(fd)
            check(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and 0 < st.st_size <= limit,
                  "input not a regular file or exceeds input budget")
            data = f.read(st.st_size + 1)
            check(len(data)==st.st_size, "input changed during read")
            return data


def document(raw, glb):
    blob = None
    if glb:
        check(len(raw)>=20, "truncated GLB")
        magic,v,size=struct.unpack_from("<4sII",raw)
        check(magic==b"glTF" and v==2 and size==len(raw), "invalid GLB header")
        n,t = struct.unpack_from("<II",raw,12)
        check(t==0x4e4f534a and n%4==0 and 0<n<=JSON_BYTES and 20+n<=size,
              "invalid GLB JSON chunk")
        jbytes=raw[20:20+n]
        p=20+n
        if p<size:
            check(p+8<=size, "truncated GLB BIN")
            n,t=struct.unpack_from("<II",raw,p)
            check(t==0x004e4942 and n%4==0 and p+8+n==size,
                  "unsupported or invalid GLB chunk")
            blob=memoryview(raw)[p+8:]
    else:
        check(len(raw)<=JSON_BYTES,"JSON input too large")
        jbytes=raw
    def unique(pairs):
        d={}
        for k,v in pairs:
            check(k not in d,"duplicate JSON field")
            d[k]=v
        return d
    def finite(s):
        x=float(s)
        check(math.isfinite(x),"non-finite JSON number")
        return x
    j=json.loads(jbytes.decode("utf-8"), object_pairs_hook=unique,
                 parse_constant=finite, parse_float=finite)
    check(isinstance(j,dict) and j["asset"]["version"]=="2.0" and
          j["asset"].get("minVersion","2.0")=="2.0","not glTF 2.0")
    def visit(x,level):
        check(level<=48,"JSON depth exceeds limit")
        if isinstance(x,(dict,list)):
            for item in (x.values() if isinstance(x,dict) else x):
                visit(item,level+1)
    visit(j,0)
    return j,blob


def dense_geometry(j, buffers):
    views=[]
    for v in array(j,"bufferViews",MAX_VIEWS):
        buf=entry(buffers,v["buffer"],"buffer index")
        p=integer(v.get("byteOffset",0),"view offset")
        n=integer(v["byteLength"],"view length",1)
        step=integer(v["byteStride"],"view stride",4,252) if "byteStride" in v else 0
        check(p+n<=len(buf) and step%4==0,"invalid view range/stride")
        views.append((buf[p:p+n], p, step))
    dense=bytearray()
    outviews=[]
    counts=dict(accessors=0,sparse_accessors=0,implicit_zero_accessors=0,strided_accessors=0)
    def region(item,n,width,size,sparse=False):
        buf,base,step=entry(views,item["bufferView"],"accessor view")
        off=integer(item.get("byteOffset",0),"accessor offset")
        check(not sparse or not step, "sparse view may not have stride")
        step=step or size
        check(off%width==0 and (base+off)%width==0 and step>=size and
              off+(n-1)*step+size<=len(buf), "accessor range/alignment/stride invalid")
        return buf[off:off+(n-1)*step+size],step
    for a in array(j,"accessors",MAX_ACCESSORS):
        t=a["type"]; ct=integer(a["componentType"],"component type")
        check(ct in WIDTH and t in COMPS and (t!="MAT4" or ct==5126),
              "unsupported accessor type")
        width=WIDTH[ct]; size=width*COMPS[t]; n=integer(a["count"],"count",1,6000000)
        normalized=a.get("normalized",False)
        check(type(normalized) is bool and (not normalized or ct in (5120,5121,5122,5123)),
              "invalid normalized accessor")
        at=(len(dense)+3)&~3
        check(at+n*size<=DENSE_BYTES, "dense geometry exceeds native 64 MiB budget")
        dense.extend(bytes(at-len(dense)))
        if "bufferView" in a:
            data,step=region(a,n,width,size)
            if step==size:
                dense.extend(data)
            else:
                counts["strided_accessors"]+=1
                # Interleaved source: bounded C-level striding, no float conversion.
                dense.extend(bytes(n*size))
                for lane in range(size):
                    dense[at+lane:at+n*size:size]=data[lane::step]
        else:
            check("byteOffset" not in a,"implicit accessor cannot have offset")
            dense.extend(bytes(n*size))
            counts["implicit_zero_accessors"]+=1
        if "sparse" in a:
            s=a.pop("sparse")
            k=integer(s["count"],"sparse count",1,n)
            ii=s["indices"]; it=ii["componentType"]
            check(it in (5121,5123,5125),"unsupported sparse index component")
            idx,_=region(ii,k,WIDTH[it],WIDTH[it],True)
            values,_=region(s["values"],k,width,size,True)
            prev=-1
            for pos,(i,) in enumerate(struct.iter_unpack({5121:"<B",5123:"<H",5125:"<I"}[it],idx)):
                check(prev<i<n,"sparse indices must be increasing and in range")
                dense[at+i*size:at+(i+1)*size]=values[pos*size:(pos+1)*size]
                prev=i
            counts["sparse_accessors"]+=1
        a["bufferView"]=len(outviews); a["byteOffset"]=0
        outviews.append({"buffer":0,"byteOffset":at,"byteLength":n*size})
        counts["accessors"]+=1
    check(bool(dense), "no supported geometry accessors")
    j["buffers"]=[{"uri":"geometry.bin","byteLength":len(dense)}]
    j["bufferViews"]=outviews
    counts["geometry_bytes"]=len(dense)
    return dense,views,counts


def array(j,key,cap):
    a=j.get(key,[])
    check(isinstance(a,list) and len(a)<=cap,"invalid or oversized "+key)
    return a


def extensions(j,notes):
    required=array(j,"extensionsRequired",128)
    check(not required,"required glTF extensions not supported")
    used=array(j,"extensionsUsed",128)
    check(all(isinstance(k,str) and k in EXTS for k in used),
          "nonmaterial or unknown extensions not supported")
    seen=set()
    for i,m in enumerate(array(j,"materials",4096)):
        ex=m.pop("extensions",{})
        check(isinstance(ex,dict) and all(k in EXTS and k in used for k in ex),
              "unsupported material extension")
        if ex:
            seen.update(ex)
            notes.append(f"material[{i}]: optional "+", ".join(ex)+" ignored; core PBR fallback used")
    for key in set(used)-seen:
        notes.append("optional extension only declared: "+key)
    j.pop("extensionsUsed",None); j.pop("extensionsRequired",None)
    def walk(x):
        if isinstance(x,dict):
            check("extensions" not in x,"extensions outside supported material fallbacks")
            for k,v in x.items():
                if k!="extras": walk(v)
        elif isinstance(x,list):
            for v in x: walk(v)
    walk(j)


def _prepare(rootfd, src, dest, output):
    kind=Path(src[-1]).suffix.lower()
    check(kind in (".glb",".gltf"),"expected .gltf or .glb")
    raw=read_file(rootfd,src,INPUT_BYTES if kind==".glb" else JSON_BYTES)
    used=len(raw)
    digest=hashlib.sha256(raw).hexdigest()
    j,chunk=document(raw,kind==".glb")
    def resource(uri, allowed, suffixes):
        nonlocal used
        check(isinstance(uri,str),"invalid resource URI")
        if uri.startswith("data:"):
            head,comma,payload=uri.partition(",")
            check(bool(comma) and head in {"data:"+mime+";base64" for mime in allowed},
                  "unsupported data URI")
            check(len(payload)//4*3<=INPUT_BYTES-used,"decoded resources exceed input budget")
            data=base64.b64decode(payload,validate=True)
        else:
            names=segs(uri)
            check(Path(names[-1]).suffix.lower() in suffixes,"unsupported external resource type")
            data=read_file(rootfd,src[:-1]+names,INPUT_BYTES-used)
        used+=len(data)
        check(used<=INPUT_BYTES,"input budget exceeded")
        return memoryview(data)
    buffers=[]
    for i,b in enumerate(array(j,"buffers",128)):
        n=integer(b["byteLength"],"buffer length",1,INPUT_BYTES)
        if "uri" not in b:
            check(i==0 and chunk is not None and n<=len(chunk)<=n+3 and
                  not any(chunk[n:]),"invalid GLB binary buffer")
            buffers.append(chunk[:n]);chunk=None
        else:
            buf=resource(b["uri"],{"application/octet-stream","application/gltf-buffer"},{".bin"})
            check(len(buf)==n,"external buffer length mismatch")
            buffers.append(buf)
    check(chunk is None,"unreferenced GLB binary chunk")
    notes=[]
    extensions(j,notes)
    dense,views,stats=dense_geometry(j,buffers)
    check(not j.get("cameras") and all("camera" not in n for n in j.get("nodes",[])),
          "camera nodes require separate authoring")
    images=array(j,"images",MAX_IMAGES); textures=array(j,"textures",1024)
    for t in textures:
        entry(images,t["source"],"texture image")
        if "sampler" in t:
            entry(j.get("samplers",[]),t["sampler"],"texture sampler")
    if j.get("samplers"):
        notes.append("glTF sampler/filter/wrap settings are not imported by the native material reader")
    normal_links=[]; orm=[]; normal_ids=set()
    def image_index(info):
        return entry(textures,info["index"],"material texture")["source"]
    for i,m in enumerate(j.get("materials",[])):
        mode=m.get("alphaMode","OPAQUE")
        check(mode in ("OPAQUE","MASK","BLEND"),"invalid alpha mode")
        if mode!="OPAQUE":
            notes.append(f"material[{i}]: {mode} approximated as OPAQUE")
            m["alphaMode"]="OPAQUE";m.pop("alphaCutoff",None)
        if any(m.get("emissiveFactor",[0,0,0])):
            notes.append(f"material[{i}]: emissive factor omitted")
            m.pop("emissiveFactor")
        for key in ("normalTexture","emissiveTexture","occlusionTexture"):
            if key in m:
                obj=m.pop(key); idx=image_index(obj)
                notes.append(f"material[{i}]: {key} not applied by native glTF importer")
                if key=="normalTexture":
                    normal_ids.add(idx)
                    normal_links.append({"material_index":i,"file":f"normal-{idx}.ppm",
                                         "scale":obj.get("scale",1),"texCoord":obj.get("texCoord",0)})
        p=m.get("pbrMetallicRoughness",{})
        if "baseColorTexture" in p:
            info=p["baseColorTexture"];image_index(info)
            check(info.get("texCoord",0)==0,"native base colors require TEXCOORD_0")
        if "metallicRoughnessTexture" in p:
            idx=image_index(p.pop("metallicRoughnessTexture"))
            orm.append((i,idx,p))
            notes.append(f"material[{i}]: per-pixel roughness and metalness replaced by average channels")
    if images:
        try: from PIL import Image, ImageStat
        except ImportError as e: raise ValueError("Pillow required for texture preparation") from e
    pixels_in=pixels_out=0
    stats.update({"skins":len(j.get("skins",[])),"animations":len(j.get("animations",[])),
                  "nodes":len(j.get("nodes",[])),"images":len(images)})
    # Each image and optional normal sidecar share a uniform conservative budget.
    side=min(2048,math.isqrt(PIXELS_OUT//max(1,len(images)+len(normal_ids))))
    with new_output(rootfd,dest) as write:
        write("geometry.bin",lambda f:f.write(dense))
        for i,im in enumerate(images):
            check(("uri" in im)!=("bufferView" in im),"image needs one source")
            if "uri" in im:
                data=resource(im["uri"],set(FORMAT),{".png",".jpeg",".jpg"})
            else:
                data,_,stride=entry(views,im["bufferView"],"image view")
                check(im.get("mimeType") in FORMAT and not stride,"unsupported embedded image")
            try:
                source_image=Image.open(io.BytesIO(data),formats=("PNG","JPEG"))
            except Image.DecompressionBombError as e:
                raise ValueError("image exceeds safe decode budget") from e
            with source_image as original:
                if "mimeType" in im:
                    check(FORMAT.get(im["mimeType"])==original.format,"image MIME mismatch")
                w,h=original.size; pixels_in+=w*h
                check(w*h<=PIXELS_IN and pixels_in<=PIXELS_TOTAL_IN and not getattr(original, "is_animated", False),
                      "decoded image budget exceeded or animated image")
                if max(w,h)>side:
                    notes.append(f"image[{i}]: {w}x{h} reduced to fit {side}x{side} texture budget")
                    original.thumbnail((side,side),Image.Resampling.LANCZOS)
                if "A" in original.getbands() or "transparency" in original.info:
                    notes.append(f"image[{i}]: image alpha not used; native output RGB")
                with original.convert("RGB") as rgb:
                    # Do not forward arbitrary ancillary metadata in detached copies.
                    rgb.info.clear()
                    pixels_out+=rgb.width*rgb.height*(1+(i in normal_ids))
                    check(pixels_out<=PIXELS_OUT,"output texture budget exceeded")
                    write(f"image-{i}.png",lambda f:rgb.save(f,"PNG",compress_level=2))
                    if i in normal_ids:
                        write(f"normal-{i}.ppm",lambda f:rgb.save(f,"PPM"))
                    if any(idx==i for _,idx,_ in orm):
                        mean=ImageStat.Stat(rgb).mean
                        for _,idx,p in orm:
                            if idx==i:
                                for key,k in (("roughnessFactor",1),("metallicFactor",2)):
                                    factor=p.get(key,1.0)
                                    check(type(factor) in (int,float) and 0<=factor<=1,"invalid ORM factor")
                                    p[key]=factor*mean[k]/255
            im.pop("bufferView",None); im.pop("mimeType",None); im["uri"]=f"image-{i}.png"
        stats.update(input_bytes=used,texture_pixels=pixels_out)
        report={"asset":output+"/prepared.gltf","report":output+"/prepare-report.json",
                "approximations":notes,"stats":stats,"source_document_sha256":digest,
                "normal_sidecars":normal_links,"native_validation":"not performed by preparer"}
        write("prepared.gltf",lambda f:f.write(json.dumps(j,separators=(",",":"),allow_nan=False).encode()))
        write("prepare-report.json",lambda f:f.write(json.dumps(report,indent=2,allow_nan=False).encode()))
    return report


@contextlib.contextmanager
def new_output(rootfd,dest):
    """Exclusive mkdir, relative no-follow writes; never delete caller's files."""
    with subdir(rootfd,dest[:-1]) as parent:
        os.mkdir(dest[-1],mode=0o700,dir_fd=parent)
        with subdir(parent,dest[-1:]) as d:
            created=[]
            def write(name,callback):
                fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=d)
                created.append(name)
                with os.fdopen(fd,"wb") as f: callback(f)
            try:
                yield write
            except BaseException:
                for name in reversed(created):
                    try: os.unlink(name,dir_fd=d)
                    except FileNotFoundError: pass
                os.rmdir(dest[-1],dir_fd=parent)
                raise


def prepare_gltf(root, input, output_dir):
    """Prepare one supported asset below an explicit project root. No originals changed."""
    try:
        src=segs(input); dest=segs(output_dir)
        rootfd=os.open(os.fspath(root),os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            return _prepare(rootfd,src,dest,"/".join(dest))
        finally:
            os.close(rootfd)
    except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError,
            RecursionError, binascii.Error, struct.error) as e:
        raise ValueError("glTF preparation: "+str(e)) from e
