"""Build tiny original CC0 / public-domain animated fixtures; Python stdlib only."""
import json, struct
from pathlib import Path

folder = Path(__file__).resolve().parent
buf = bytearray()
views = []
accessors = []
def acc(rows, fmt, typ, component, normalized=False):
    while len(buf)%4: buf.append(0)
    start = len(buf)
    for row in rows: buf.extend(struct.pack('<'+fmt*len(row), *row))
    a=dict(bufferView=len(views), type=typ, componentType=component, count=len(rows))
    if normalized: a['normalized']=True
    views.append(dict(buffer=0, byteOffset=start, byteLength=len(buf)-start))
    accessors.append(a)
    return len(accessors)-1

pos=acc([(0,0,0),(1,0,0),(0,1,0),(1,1,0)],'f','VEC3',5126)
accessors[pos].update(min=[0,0,0], max=[1,1,0])
norm=acc([(0,0,1)]*4,'f','VEC3',5126)
indices=acc([(0,), (1,), (2,), (2,), (1,), (3,)],'H','SCALAR',5123)
joints=acc([(0,1,0,0)]*4,'B','VEC4',5121)
weights=acc([(255,0,0,0),(0,255,0,0),(128,127,0,0),(0,255,0,0)],'B','VEC4',5121,True)
m1=acc([(0,0,0),(0,0,0),(.1,0,0),(.2,0,0)],'f','VEC3',5126)
m2=acc([(0,.1,0)]*4,'f','VEC3',5126)
accessors[m1].update(min=[0,0,0], max=[.2,0,0])
accessors[m2].update(min=[0,.1,0], max=[0,.1,0])
mn=acc([(0,.1,0)]*4,'f','VEC3',5126)
ib=acc([(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1),
        (1,0,0,0, 0,1,0,0, 0,0,1,0, -1,0,0,1)],'f','MAT4',5126)
t=acc([(0,),(1,)],'f','SCALAR',5126)
accessors[t].update(min=[0], max=[1])
translation=acc([(1,0,0),(1,.2,0)],'f','VEC3',5126)
rot=acc([(0,0,0,1),(0,0,1,0)],'f','VEC4',5126)
sc=acc([(0,0,0),(1,1,1),(0,0,0),(0,0,0),(1,1.2,1),(0,0,0)],'f','VEC3',5126)
mout=acc([(x,) for x in (0,0, .1,.2, 0,0, 0,0, .7,.8, 0,0)],'f','SCALAR',5126)
attrs={'POSITION':pos,'JOINTS_0':joints,'WEIGHTS_0':weights}
def prim(a,target_1):
    return dict(attributes=a,indices=indices,material=0,targets=[target_1,{'POSITION':m2}])
doc=dict(asset={'version':'2.0','generator':'Meshyni original fixture'}, scene=0,
  scenes=[dict(nodes=[2,1,3])],nodes=[
      dict(name='tip',translation=[1,0,0]),dict(name='meshA',mesh=0,skin=0,weights=[.3,.4]),
      dict(name='root',children=[0]),dict(name='meshB',mesh=0,skin=0)],
  meshes=[dict(name='panels',weights=[.1,.2],primitives=[prim(attrs,{'POSITION':m1}),prim(dict(attrs,NORMAL=norm),{'POSITION':m1,'NORMAL':mn})])],
  materials=[dict(name='clay',pbrMetallicRoughness=dict(baseColorFactor=[.2,.4,.6,1],metallicFactor=.2,roughnessFactor=.7))],
  skins=[dict(name='arm',skeleton=2,joints=[2,0],inverseBindMatrices=ib)],animations=[
      dict(name='gesture',samplers=[dict(input=t,output=o,interpolation=i) for o,i in
            [(translation,'STEP'),(rot,'LINEAR'),(sc,'CUBICSPLINE'),(mout,'CUBICSPLINE')]],
           channels=[dict(sampler=i,target=dict(node=n,path=p)) for i,(n,p) in
                    enumerate([(0,'translation'),(2,'rotation'),(0,'scale'),(1,'weights')])])],
  buffers=[dict(byteLength=len(buf))],bufferViews=views,accessors=accessors)
s=json.dumps(doc,separators=(',',':')).encode()
s+=b' ' * ((-len(s))%4)
binary=bytes(buf)+b'\0'*((-len(buf))%4)
def chunk(t,b): return struct.pack('<II',len(b),t)+b
body=chunk(0x4e4f534a,s)+chunk(0x004e4942,binary)
(folder/'panels.glb').write_bytes(struct.pack('<III',0x46546c67,2,12+len(body))+body)
