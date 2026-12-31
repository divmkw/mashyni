"""Run: python3 -B tests/p5_gltf_prepare_tests.py [--binary build-p37/meshyni]."""
import argparse
import copy
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
from meshyni.gltf_prepare import prepare_gltf
from PIL import Image
import io
BINARY=None


def fixture():
    blob=bytearray(); views=[]; acc=[]
    def view(data,**kwargs):
        while len(blob)%4: blob.append(0)
        views.append(dict(buffer=0,byteOffset=len(blob),byteLength=len(data),**kwargs))
        blob.extend(data);return len(views)-1
    def pack(fmt,*values): return struct.pack("<"+fmt,*values)
    def ac(t,ct,n,data=None,**kwargs):
        a=dict(type=t,componentType=ct,count=n,**kwargs)
        if data is not None: a["bufferView"]=view(data)
        acc.append(a);return len(acc)-1
    pos=ac("VEC3",5126,3,bufferView=view(pack("12f",0,0,0,99,1,0,0,99,0,1,0,99),byteStride=16), min=[0,0,0],max=[1,1,0])
    norm=ac("VEC3",5126,3,pack("9f",*(0,0,1)*3))
    uv=ac("VEC2",5126,3,pack("6f",0,0,1,0,0,1))
    joints=ac("VEC4",5121,3)
    weights=ac("VEC4",5126,3,pack("12f",*(1,0,0,0)*3))
    morph=ac("VEC3",5126,3,sparse={"count":1,"indices":{"componentType":5121,"bufferView":view(b"\x02")},"values":{"bufferView":view(pack("3f",0,0,.25))}})
    time=ac("SCALAR",5126,2,pack("2f",0,1),min=[0],max=[1])
    tr=ac("VEC3",5126,2,pack("6f",0,0,0,0,.5,0))
    weightkeys=ac("SCALAR",5126,2,pack("2f",0,1))
    png=io.BytesIO();Image.new("RGBA",(4,2),(50,100,200,122)).save(png,"PNG")
    imgview=view(png.getvalue())
    mat={"alphaMode":"BLEND","extensions":{"KHR_materials_clearcoat":{"clearcoatFactor":1}},
         "normalTexture":{"index":0},"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":0}}}
    doc={"asset":{"version":"2.0"},"buffers":[{"byteLength":len(blob)}],"accessors":acc,
         "bufferViews":views,"images":[{"bufferView":imgview,"mimeType":"image/png"}],"textures":[{"source":0}],
         "materials":[mat],"extensionsUsed":["KHR_materials_clearcoat"],"scene":0,"scenes":[{"nodes":[0,1]}],
         "nodes":[{"name":"bone"},{"name":"mesh","mesh":0,"skin":0}],"skins":[{"joints":[0]}],
         "meshes":[{"weights":[0],"primitives":[{"material":0,"attributes":{"POSITION":pos,"NORMAL":norm,"TEXCOORD_0":uv,"JOINTS_0":joints,"WEIGHTS_0":weights},"targets":[{"POSITION":morph}]}]}],
         "animations":[{"name":"Test","samplers":[{"input":time,"output":tr},{"input":time,"output":weightkeys}],
                        "channels":[{"sampler":0,"target":{"node":0,"path":"translation"}},
                                    {"sampler":1,"target":{"node":1,"path":"weights"}}]}]}
    return doc,blob


def put(root,j,blob,glb=True):
    if not glb:
        j=copy.deepcopy(j);j["buffers"][0].setdefault("uri","buf.bin")
        (root/"asset.gltf").write_text(json.dumps(j))
        (root/"buf.bin").write_bytes(blob)
        return "asset.gltf"
    txt=json.dumps(j).encode()
    txt+=b" "*((-len(txt))%4)
    b=blob+bytes((-len(blob))%4)
    data=struct.pack("<4sIIII",b"glTF",2,28+len(txt)+len(b),len(txt),0x4e4f534a)+txt+struct.pack("<II",len(b),0x004e4942)+b
    (root/"asset.glb").write_bytes(data);return "asset.glb"


class Test(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
    def test_materialize_and_native(self):
        j,b=fixture(); src=put(self.root,j,b);before=(self.root/src).read_bytes()
        r=prepare_gltf(self.root,src,"ready");self.assertEqual((self.root/src).read_bytes(),before)
        self.assertEqual(r,json.loads((self.root/r["report"]).read_text()))
        out=json.loads((self.root/r["asset"]).read_text());geo=(self.root/"ready/geometry.bin").read_bytes()
        for key in ("nodes","skins","meshes","animations"): self.assertEqual(j[key],out[key])
        def payload(i):
            v=out["bufferViews"][out["accessors"][i]["bufferView"]]
            return geo[v["byteOffset"]:v["byteOffset"]+v["byteLength"]]
        self.assertEqual(struct.unpack("<9f",payload(0)),(0,0,0,1,0,0,0,1,0))
        self.assertEqual(payload(3),bytes(12))
        self.assertEqual(struct.unpack("<9f",payload(5)),(0,0,0,0,0,0,0,0,.25))
        self.assertEqual(r["stats"]["sparse_accessors"],1)
        self.assertEqual(r["stats"]["strided_accessors"],1)
        self.assertEqual(r["stats"]["texture_pixels"],16)
        self.assertEqual(r["normal_sidecars"][0]["file"],"normal-0.ppm")
        self.assertAlmostEqual(out["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"],100/255)
        self.assertTrue(any("BLEND" in s for s in r["approximations"]))
        self.assertTrue(any("KHR_materials_clearcoat" in s for s in r["approximations"]))
        with Image.open(self.root/"ready/image-0.png") as im:self.assertEqual(im.getpixel((0,0)),(50,100,200))
        self.assertTrue((self.root/"ready/normal-0.ppm").read_bytes().startswith(b"P6"))
        if BINARY:
            for cmd in (["rig-inspect",self.root/r["asset"]],["pose",self.root/r["asset"],"Test","0.5",self.root/"ready/posed.json"]):
                p=subprocess.run([BINARY,*cmd],capture_output=True,text=True,timeout=15)
                self.assertEqual(p.returncode,0,p.stderr+p.stdout)
        with self.assertRaises(ValueError):prepare_gltf(self.root,src,"ready")
    def test_external_and_offset_base_sparse(self):
        j,b=fixture();a=j["accessors"][5]
        a["bufferView"]=j["accessors"][0]["bufferView"]
        j["buffers"][0]["uri"]="buf.bin";src=put(self.root,j,b,False)
        r=prepare_gltf(self.root,src,"new")
        v=json.loads((self.root/r["asset"]).read_text())["bufferViews"][5]
        raw=(self.root/"new/geometry.bin").read_bytes()
        self.assertEqual(struct.unpack_from("<9f",raw,v["byteOffset"]),(0,0,0,1,0,0,0,0,.25))
    def test_external_jpeg(self):
        j,b=fixture()
        Image.new("RGB",(3,2),"red").save(self.root/"paint.jpg","JPEG")
        j["images"]=[{"uri":"paint.jpg","mimeType":"image/jpeg"}]
        s=put(self.root,j,b,False)
        r=prepare_gltf(self.root,s,"prepared")
        self.assertEqual(r["stats"]["texture_pixels"],12)
        with Image.open(self.root/"prepared/image-0.png") as img:
            self.assertEqual(img.size,(3,2))
    def test_rejections(self):
        def reject(f,glb=True):
            j,b=fixture();f(j,b);s=put(self.root,j,b,glb)
            with self.assertRaises(ValueError): prepare_gltf(self.root,s,"bad")
            self.assertFalse((self.root/"bad").exists())
        reject(lambda j,b: j["accessors"][5]["sparse"]["indices"].update(byteOffset=99))
        reject(lambda j,b: j["accessors"][3].update(count=6000001))
        reject(lambda j,b: j["bufferViews"][0].update(byteLength=len(b)+1))
        reject(lambda j,b: j.update(extensionsRequired=["KHR_materials_clearcoat"]))
        reject(lambda j,b: j["images"][0].update(mimeType="text/html"))
        reject(lambda j,b: j["buffers"][0].update(uri="../buf.bin"),False)
        reject(lambda j,b: j["buffers"][0].update(uri="https://invalid.invalid/asset.bin"),False)
        reject(lambda j,b: j["buffers"][0].update(uri="linked.bin"),False)
        (self.root/"linked.bin").symlink_to("buf.bin")
        reject(lambda j,b: j["buffers"][0].update(uri="linked.bin"),False)
        j,b=fixture();s=put(self.root,j,b)
        for name in ("../out","/tmp/out","a/../out"):
            with self.assertRaises(ValueError):prepare_gltf(self.root,s,name)
        (self.root/"linkdir").symlink_to(self.root)
        with self.assertRaises(ValueError):prepare_gltf(self.root,s,"linkdir/out")
    def test_sparse_out_of_range_and_bad_glb(self):
        j,b=fixture();v=j["bufferViews"][j["accessors"][5]["sparse"]["indices"]["bufferView"]]
        b[v["byteOffset"]]=3;s=put(self.root,j,b)
        with self.assertRaises(ValueError):prepare_gltf(self.root,s,"away")
        with (self.root/s).open("ab") as f:f.write(b"x")
        with self.assertRaises(ValueError):prepare_gltf(self.root,s,"away")
        self.assertFalse((self.root/"away").exists())


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--binary");opts,remaining=parser.parse_known_args()
    BINARY=str(Path(opts.binary).resolve()) if opts.binary else None
    unittest.main(argv=[sys.argv[0],*remaining])
