#!/usr/bin/env python3
"""Independent P0/P1 CLI check. Uses Python standard library; no network, GPU, or external assets."""
import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
W, H = 128, 96


def need(value, reason):
    if not value:
        raise AssertionError(reason)


def ppm(path):
    data = path.read_bytes()
    token = re.compile(rb'(?:\s+|\#[^\r\n]*(?:\r\n|\r|\n))*([^\s#]+)')
    at = 0
    header = []
    for _ in range(4):
        m = token.match(data, at)
        need(m is not None, 'truncated PPM header')
        header.append(m[1]); at = m.end()
    fmt, width, height, maxval = header
    need((int(width), int(height), int(maxval)) == (W, H, 255), 'wrong PPM dimensions/range')
    if fmt == b'P6':
        delim = re.match(rb'(?:\r\n|[\s])', data[at:])
        need(delim is not None, 'missing P6 header delimiter')
        pixels = data[at + delim.end():]
    elif fmt == b'P3':
        pixels = bytes(int(x) for x in re.sub(rb'\#[^\n]*', b'', data[at:]).split())
    else:
        raise AssertionError('not a P6/P3 image')
    need(len(pixels) == W*H*3, 'truncated/long pixel payload')
    return pixels


def companion_png(pixels):
    """Lossless in-chat view of the native RGB PPM; does not render the scene."""
    def chunk(kind, value):
        return (struct.pack('>I',len(value)) + kind + value
                + struct.pack('>I',zlib.crc32(kind+value)))
    lines=b''.join(b'\0'+pixels[i:i+W*3] for i in range(0,len(pixels),W*3))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR',struct.pack('>IIBBBBB',W,H,8,2,0,0,0))
            + chunk(b'IDAT',zlib.compress(lines)) + chunk(b'IEND',b''))


def tiny_gltf():
    # Asymmetric triangle, two instances, one translated by an intermediate parent.
    positions = (-1, 0, 0,  1, 0, 0,  0, 1, 0)
    blob = struct.pack('<9f3H', *positions, 0, 1, 2)
    asset = {'asset': {'version':'2.0'}, 'scene':0, 'scenes':[{'nodes':[0,1]}],
             'nodes':[{'name':'origin','mesh':0}, {'name':'offset','translation':[1,0,1],'children':[2]},
                      {'name':'instance','mesh':0}],
             'materials':[{'name':'amber','pbrMetallicRoughness':{'baseColorFactor':[1,0.45,0.05,1]},'doubleSided':True}],
             'meshes':[{'name':'tri','primitives':[{'attributes':{'POSITION':0},'indices':1,'material':0}]}],
             'buffers':[{'uri':'tri.bin','byteLength':len(blob)}],
             'bufferViews':[{'buffer':0,'byteOffset':0,'byteLength':36},
                            {'buffer':0,'byteOffset':36,'byteLength':6}],
             'accessors':[{'bufferView':0,'componentType':5126,'count':3,'type':'VEC3',
                           'min':[-1,0,0],'max':[1,1,0]},
                          {'bufferView':1,'componentType':5123,'count':3,'type':'SCALAR'}]}
    attrs=asset['meshes'][0]['primitives'][0]['attributes']
    for semantic,n,values in [('NORMAL',3,(0,0,1)),('TANGENT',4,(1,0,0,-1))]:
        blob+=b'\0'*((-len(blob))%4)
        offset=len(blob)
        blob+=struct.pack('<'+'f'*n*3,*(values*3))
        attrs[semantic]=len(asset['accessors'])
        asset['accessors'].append({'bufferView':len(asset['bufferViews']),'componentType':5126,
                                   'count':3,'type':'VEC'+str(n)})
        asset['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(blob)-offset})
    asset['buffers'][0]['byteLength']=len(blob)
    return asset, blob


def as_glb(doc, blob):
    g = copy.deepcopy(doc)
    del g['buffers'][0]['uri']
    def chunk(kind,data,padding):
        body = data + padding*((-len(data))%4)
        return struct.pack('<I4s',len(body),kind) + body
    chunks = chunk(b'JSON', json.dumps(g,separators=(',',':')).encode(), b' ')
    chunks += chunk(b'BIN\x00', blob, b'\x00')
    return struct.pack('<4sII', b'glTF', 2, 12 + len(chunks)) + chunks


def run(binary, folder, keep):
    events=[]
    def call(ok,*args):
        argv=[str(binary), *(str(a) for a in args)]
        p=subprocess.run(argv,cwd=folder,capture_output=True,timeout=12)
        event={'command':[str(a) for a in args],'exit':p.returncode}
        events.append(event)
        diagnostic=(p.stderr or p.stdout).decode(errors='replace').strip()
        need(p.returncode>=0 and ((p.returncode==0)==ok),
             f"{event}: {diagnostic or 'no diagnostic'}")
        if not ok: need(diagnostic, f'no message for rejected input: {args}')
        return p.stdout.decode()
    def inspect(name):
        return json.loads(call(True,'inspect',name))
    def limits(record,lo,hi):
        for key,vec in [('min',lo),('max',hi)]:
            got=record['bounds'][key]
            need(len(got)==3 and all(math.isclose(a,b,abs_tol=2e-5) for a,b in zip(vec,got)),
                 f'world bounds {key}: expected {vec}, got {got}')
    p=Path(folder)
    def write(name,obj):
        (p/name).write_text(json.dumps(obj))
    def bad(name):
        call(False, 'inspect', name)
    baseline=call(True,'doctor')
    need('C++ core: ready' in baseline and 'CUDA' in baseline,'doctor omitted core or CUDA status')
    version=call(True,'--version').strip()
    need(version in baseline and version.startswith('Meshyni '),'unexpected/inconsistent version')
    call(False, 'undefined-command')
    (p/'beacon').mkdir()
    for asset_name in ('beacon.obj','beacon.mtl'):
        shutil.copy2(REPO/'examples/p1_demo'/asset_name,p/'beacon'/asset_name)
    doc,blob=tiny_gltf()
    fixtures=p/'gltf'; fixtures.mkdir()
    write('gltf/tri.gltf',doc)
    (fixtures/'tri.bin').write_bytes(blob)
    (fixtures/'tri.glb').write_bytes(as_glb(doc,blob))
    inspect0=inspect('beacon/beacon.obj')
    need(inspect0['triangle_count']==88 and inspect0['mesh_count']>=4,'landmark objects/triangles changed')
    limits(inspect0,[-1.45,-0.18,-1.45],[1.45,1.68,1.45])
    records={}
    for name in ['beacon/beacon.obj','gltf/tri.gltf','gltf/tri.glb']:
        label=Path(name).suffix[1:]
        record=inspect0 if label=='obj' else inspect(name)
        if label != 'obj':
            limits(record,[-1,0,0],[2,1,1])
            need(record['triangle_count'] in (1,2) and record['node_count']>=3,'wrong instancing counts')
        target=label+'.scene.json'
        call(True, 'convert', name, target)
        need((p/target).is_file(),'convert did not write output')
        if label!='obj':
            vertices=json.loads((p/target).read_text())['meshes'][0]['vertices']
            need(len(vertices)==3 and all(v.get('tangent')==[1,0,0,-1] for v in vertices),'lost tangent handedness')
            need(record.get('mesh_instances')==2,'wrong visible instance count')
        recovered=inspect(target)
        for key in ('triangle_count','mesh_count','material_count','node_count','vertex_count','bounds'):
            need(record[key]==recovered[key], f'{label}: {key} changed on reload')
        raw=label+'.ppm'
        call(True, 'render', name, raw, W,H)
        pixels=ppm(p/raw)
        triples=list(zip(*[iter(pixels)]*3))
        colors=len(set(triples))
        need(colors>=2 and sum(c!=triples[0] for c in triples)>24,
             f'{label}: empty or tiny silhouette')
        call(True,'render',target,label+'.reload.ppm',W,H)
        need((p/raw).read_bytes()==(p/(label+'.reload.ppm')).read_bytes(), f'{label}: scene roundtrip pixels differ')
        call(True,'render',name,label+'.repeat.ppm',W,H)
        need((p/raw).read_bytes()==(p/(label+'.repeat.ppm')).read_bytes(), f'{label}: render not deterministic')
        records[label]={'stats':record,'width':W,'height':H,'colors':colors,
                        'sha256':hashlib.sha256((p/raw).read_bytes()).hexdigest()}
    need(records['gltf']['sha256']==records['glb']['sha256'], 'equivalent glTF and GLB differ')
    (p/'bad.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n')
    bad('bad.obj')
    (p/'outside.bin').write_bytes(blob)
    bad_doc=copy.deepcopy(doc); bad_doc['buffers'][0]['uri']='../outside.bin'
    write('gltf/outside.gltf',bad_doc); bad('gltf/outside.gltf')
    bad_doc=copy.deepcopy(doc); bad_doc['accessors'][0]['count']=4
    write('gltf/truncated.gltf',bad_doc); bad('gltf/truncated.gltf')
    (fixtures/'truncated.glb').write_bytes(as_glb(doc,blob)[:-4]); bad('gltf/truncated.glb')
    (p/'malformed.scene.json').write_text('{')
    bad('malformed.scene.json')
    call(False,'convert','bad.obj','bad-output.scene.json')
    call(False,'render','bad.obj','bad-output.ppm',W,H)
    need(not (p/'bad-output.scene.json').exists() and not (p/'bad-output.ppm').exists(),'invalid input left output')
    sentinel=p/'existing.ppm'; sentinel.write_bytes(b'untouched')
    call(False,'render','beacon/beacon.obj',sentinel.name,W,H)
    need(sentinel.read_bytes()==b'untouched','an existing output was overwritten')
    call(False,'render','beacon/beacon.obj','invalid-size.ppm',0,H)
    need(not (p/'invalid-size.ppm').exists(),'invalid dimensions left output')
    need(not (p/'nothing.obj').exists(),'collision on not-found fixture')
    bad('nothing.obj')
    report={'doctor':baseline.strip(),'renders':records,'calls':events}
    if keep:
        # Never replace any existing user directory or file.
        keep.mkdir(parents=True,exist_ok=False)
        shutil.copy2(p/'obj.scene.json', keep/'beacon.scene.json')
        shutil.copy2(p/'obj.ppm', keep/'beacon.ppm')
        (keep/'beacon.png').write_bytes(companion_png(ppm(p/'obj.ppm')))
        (keep/'qa-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'PASS: {len(events)} independent CLI calls; 3 inputs × 3 verified renders; OBJ/glTF/GLB + negative cases.')
    for fmt,v in records.items():
        print(f"  {fmt}: {v['width']}x{v['height']}, {v['colors']} colours, sha256={v['sha256']}")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('binary',type=Path)
    cli.add_argument('--keep',type=Path,help='create a new directory containing scene, render and JSON result')
    a=cli.parse_args()
    with tempfile.TemporaryDirectory(prefix='meshyni-p1-qa-') as scratch:
        run(a.binary.resolve(strict=True),Path(scratch),a.keep)
if __name__=='__main__':
    try: main()
    except (AssertionError,OSError,KeyError,ValueError,subprocess.SubprocessError) as e:
        sys.exit('FAIL: '+str(e))
