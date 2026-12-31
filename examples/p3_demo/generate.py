#!/usr/bin/env python3
"""Build Beacon, an original CC0 articulated field robot, without dependencies."""
import json, math, struct
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict

def make():
    # Coordinates: Y up, nose +Z; named components are bound in model space.
    nodes=[{'name':'Beacon','children':[]}]; joints=[]; key={}; origins={}; geometry=defaultdict(lambda:[[],[],[],[],[],[]])
    def joint(name,xyz,parent):
        pid=key[parent] if parent else 0; origin=origins[parent] if parent else (0,0,0)
        idx=len(nodes); nodes.append({'name':name,'translation':[v-o for v,o in zip(xyz,origin)]})
        nodes[pid].setdefault('children',[]).append(idx); key[name]=idx; origins[name]=xyz; joints.append(idx); return idx
    joint('Pelvis',(0,.88,0),None);joint('Chest',(0,1.36,0),'Pelvis');joint('Head',(0,1.83,0),'Chest');joint('Antenna',(0,2.28,-.025),'Head')
    for side,s in [('L',1),('R',-1)]:
        for name,xyz,parent in [('Thigh',(.245,.90,0),'Pelvis'),('Shin',(.245,.51,-.015),'Thigh.'+side),('Ankle',(.245,.155,0),'Shin.'+side),
                                 ('Arm',(.54,1.62,0),'Chest'),('Forearm',(.64,1.30,0),'Arm.'+side),('Hand',(.68,1.04,.015),'Forearm.'+side)]:
            joint(name+'.'+side,(xyz[0]*s,*xyz[1:]),parent)
    mats=[('Deep petrol',(.018,.21,.22),.45,.26),('Sun gold',(1,.52,.065),.31,.29),('Porcelain',(.81,.89,.84),.21,.38),
          ('Graphite',(.035,.049,.061),.48,.38),('Visor glass',(.005,.028,.052),.45,.14),('Signal mint',(.12,1,.80),.04,.19),('Boot sole',(.045,.080,.083),.05,.7)]
    def blob(mat,j,c,r,exp=1,sides=12,belts=6,blink=False,blend=None):
        p,n,js,ws,delta,ix=geometry[mat]; offset=len(p)
        def signed(x,f):return math.copysign(abs(x)**f,x)
        def vert(a):
            shape=[signed(v,exp) for v in a]; pos=[c[k]+r[k]*shape[k] for k in range(3)]
            normal=[signed(shape[k],2/exp-1)/r[k] for k in range(3)]; mag=math.sqrt(sum(v*v for v in normal))
            p.append(pos);n.append([v/mag for v in normal]); idx=joints.index(key[j])
            js.append([idx,joints.index(key[blend]) if blend else 0,0,0]);ws.append([.85,.15,0,0] if blend else [1,0,0,0]);delta.append([0,-.83*(pos[1]-c[1]),0] if blink else [0,0,0])
        vert((0,-1,0))
        for iy in range(1,belts):
            lat=math.pi*(iy/belts-.5)
            for k in range(sides):
                t=2*math.pi*k/sides
                vert((math.cos(t)*math.cos(lat),math.sin(lat),math.sin(t)*math.cos(lat)))
        vert((0,1,0)); top=len(p)-1
        for k in range(sides):
            a=offset+1+k;b=offset+1+(k+1)%sides
            ix.extend([offset,a,b])
            for iy in range(belts-2):
                ix.extend([a,a+sides,b+sides,a,b+sides,b]);a+=sides;b+=sides
            ix.extend([a,top,b])
    B=blob
    B(3,'Pelvis',(0,.94,0),(.35,.17,.205),.55);B(1,'Pelvis',(0,1.045,.03),(.34,.065,.21),.65)
    B(0,'Chest',(0,1.40,-.015),(.44,.32,.26),.52,16,8);B(2,'Chest',(0,1.46,.174),(.322,.20,.131),.62)
    B(3,'Chest',(0,1.45,.296),(.104,.102,.026),.85);B(1,'Chest',(0,1.45,.32),(.067,.067,.015))
    for x in [-.203,.203]:B(0,'Chest',(x,1.575,.275),(.038,.013,.014),.55,8,4)
    B(3,'Chest',(0,1.76,0),(.155,.13,.15),.70)
    B(1,'Head',(0,2.025,-.01),(.397,.254,.237),.55,16,8)
    B(4,'Head',(0,2.04,.173),(.349,.169,.115),.49,16,8)
    for x in [-.138,.138]:B(5,'Head',(x,2.06,.278),(.047,.060,.018),.76,10,6,True)
    B(2,'Head',(0,1.967,.286),(.051,.011,.012),.6,8,4)
    for s in [-1,1]:
        B(3,'Head',(s*.38,2.015,-.01),(.066,.119,.107))
        B(2,'Head',(s*.425,2.015,-.01),(.028,.075,.073))
    B(3,'Antenna',(0,2.35,-.025),(.019,.103,.019),.85,8,4,False,'Head');B(5,'Antenna',(0,2.449,-.025),(.047,.046,.047),1,10,4)
    for side,s in [('L',1),('R',-1)]:
        def part(mat,b,c,r,e=1,ns=10,nb=5):B(mat,b+'.'+side,(s*c[0],*c[1:]),r,e,ns,nb)
        part(3,'Thigh',(.245,.89,0),(.102,.11,.113));part(2,'Thigh',(.245,.712,.006),(.124,.171,.124),.69)
        part(3,'Shin',(.245,.514,-.015),(.116,.111,.112));part(1,'Shin',(.245,.515,.077),(.086,.074,.046),.78)
        part(0,'Shin',(.245,.333,-.003),(.12,.146,.112),.65);part(3,'Ankle',(.245,.158,0),(.093,.073,.098))
        part(1,'Ankle',(.245,.104,.066),(.151,.082,.195),.57);part(6,'Ankle',(.245,.042,.065),(.155,.038,.202),.60)
        part(3,'Arm',(.54,1.62,0),(.12,.122,.123));part(1,'Arm',(.55,1.607,0),(.138,.111,.153),.79)
        part(2,'Arm',(.605,1.444,0),(.09,.117,.094),.73);part(3,'Forearm',(.64,1.30,0),(.10,.082,.097))
        part(0,'Forearm',(.664,1.169,0),(.103,.122,.112),.61)
        part(3,'Hand',(.68,1.017,.021),(.082,.085,.082));part(1,'Hand',(.683,.964,.026),(.106,.068,.098),.58)
    bone_mesh=len(nodes);nodes.append({'name':'Armor','mesh':0,'skin':0,'weights':[0.]});nodes[0]['children'].append(bone_mesh)
    buf=bytearray();views=[];acc=[]
    comp={'f':5126,'B':5121,'H':5123}; typ={1:'SCALAR',3:'VEC3',4:'VEC4',16:'MAT4'}
    def accessor(rows,code,width,bounds=False):
        while len(buf)%4:buf.append(0)
        start=len(buf); pack=struct.Struct('<'+code*width).pack
        for row in rows:buf.extend(pack(*row))
        vi=len(views);views.append({'buffer':0,'byteOffset':start,'byteLength':len(buf)-start})
        a={'bufferView':vi,'componentType':comp[code],'count':len(rows),'type':typ[width]}
        if bounds:a.update(min=[min(x) for x in zip(*rows)],max=[max(x) for x in zip(*rows)])
        acc.append(a);return len(acc)-1
    primitives=[]
    for mat,(p,n,js,ws,d,ix) in sorted(geometry.items()):
        attrs={'POSITION':accessor(p,'f',3,True),'NORMAL':accessor(n,'f',3),'JOINTS_0':accessor(js,'B',4),'WEIGHTS_0':accessor(ws,'f',4)}
        primitives.append({'attributes':attrs,'material':mat,'indices':accessor([(x,) for x in ix],'H',1),'targets':[{'POSITION':accessor(d,'f',3,True)}]})
    inverses=[]
    for node in joints:
        x,y,z=origins[nodes[node]['name']];inverses.append([1,0,0,0,0,1,0,0,0,0,1,0,-x,-y,-z,1])
    ib=accessor(inverses,'f',16)
    def quat(angle,axis):
        v=math.sin(math.radians(angle)/2);return [axis[0]*v,axis[1]*v,axis[2]*v,math.cos(math.radians(angle)/2)]
    def animation(name,time,defs):
        ind=accessor([(v,) for v in time],'f',1,True);sam=[];ch=[]
        for node,path,values in defs:
            timeline=ind
            if isinstance(values,dict):
                timeline=accessor([(v,) for v in values['times']],'f',1,True);values=values['values']
            ai=accessor(values,'f',len(values[0]));sam.append({'input':timeline,'output':ai,'interpolation':'LINEAR'});ch.append({'sampler':len(sam)-1,'target':{'node':node,'path':path}})
        return {'name':name,'samplers':sam,'channels':ch}
    def rot(b,a,axis=(1,0,0)):return key[b],'rotation',[quat(x,axis) for x in a]
    walk=[];t=[i*.2 for i in range(9)]
    walk.append((key['Pelvis'],'translation',[(0,.88+.02*(i%2),0) for i in range(9)]))
    walk.append(rot('Chest',[0,4,6,4,0,-4,-6,-4,0],(0,1,0)))
    walk.append(rot('Head',[0,-3,-5,-3,0,3,5,3,0],(0,1,0)))
    for side,off in [('L',0),('R',4)]:
        for b,curve in [('Thigh',[-27,-20,-3,16,26,13,-5,-23]),('Shin',[2,4,6,8,18,50,48,20]),('Ankle',[19,9,-3,-15,-21,-16,-18,0]),('Arm',[26,20,4,-16,-26,-19,-4,16]),('Forearm',[-8,-9,-13,-22,-31,-23,-13,-8])]:
            walk.append(rot(b+'.'+side,[curve[(i+off)%8] for i in range(9)]))
    walk.append((bone_mesh,'weights',[(0,),(0,),(0,),(0,),(0,),(0,),(1,),(0,),(0,)]))
    tj=[0,.32,.52,.77,1,1.24,1.48,1.69,2];jump=[(key['Pelvis'],'translation',[(0,.88+y,0) for y in [0,-.17,-.085,.37,.51,.37,.025,-.145,0]])]
    for side in ['L','R']:
        for b,c in [('Thigh',[0,-36,-14,-11,-31,-18,-5,-33,0]),('Shin',[0,74,24,28,65,38,9,69,0]),('Ankle',[0,-37,-10,10,3,7,-4,-34,0]),('Arm',[0,32,-10,-72,-88,-62,-9,28,0]),('Forearm',[-8,-26,-25,-32,-43,-26,-16,-21,-8])]:jump.append(rot(b+'.'+side,c))
    jump+= [rot('Antenna',[0,5,-5,-9,5,0,8,-7,0]),(bone_mesh,'weights',[(v,) for v in [0,.55,.15,0,0,0,.3,1,0]])]
    # Contact reference: exact Y of the lowest outsole vertex in each interpolated
    # leg chain. Dense translation keys suppress floor penetration between large
    # knee rotations, without solving or changing angles in the engine.
    def contact_keys(channel,times,air):
        angles={node:[math.degrees(2*math.atan2(q[0],q[3])) for q in qs]
                for node,path,qs in channel if path=='rotation'}
        feet=geometry[6][0]; ts=sorted({round(v,6) for v in [i*.02 for i in range(round(times[-1]/.02)+1)]+times})
        root=[]
        for t0 in ts:
            ix=next((k for k in range(len(times)-1) if times[k+1]>=t0),len(times)-2)
            f=(t0-times[ix])/(times[ix+1]-times[ix]);low=float('inf')
            for side,sign in [('L',1),('R',-1)]:
                a=[math.radians(angles[key[n+'.'+side]][ix]*(1-f)+angles[key[n+'.'+side]][ix+1]*f) for n in ('Thigh','Shin','Ankle')]
                origins_leg=[origins[n+'.'+side][1:] for n in ('Thigh','Shin','Ankle')]
                def dy(y,z,ang):return y*math.cos(ang)-z*math.sin(ang)
                hip,knee,ank=origins_leg
                pivot=(hip[0]-.88+dy(knee[0]-hip[0],knee[1]-hip[1],a[0])+
                                    dy(ank[0]-knee[0],ank[1]-knee[1],a[0]+a[1]))
                low=min(low,min(pivot+dy(y-ank[0],z-ank[1],sum(a)) for x,y,z in feet if x*sign>0))
            ht=0.
            if air and .52<t0<1.48:
                u=(t0-.52)/.96;ht=.51*4*u*(1-u)
            root.append([0,.004+ht-low,0])
        channel[0]=(key['Pelvis'],'translation',{'times':ts,'values':root})
    contact_keys(walk,t,False);contact_keys(jump,tj,True)
    anim=[animation('Walk',t,walk),animation('Jump',tj,jump)]
    doc={'asset':{'version':'2.0','generator':'Meshyni Beacon fixture (original, CC0)'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':nodes,'skins':[{'name':'Beacon FK','skeleton':key['Pelvis'],'joints':joints,'inverseBindMatrices':ib}],'animations':anim,'meshes':[{'name':'Beacon panels','primitives':primitives,'weights':[0.],'extras':{'targetNames':['Blink']}}],'materials':[{'name':name,'pbrMetallicRoughness':{'baseColorFactor':[*color,1.],'metallicFactor':metal,'roughnessFactor':rough}} for name,color,metal,rough in mats],'accessors':acc,'bufferViews':views,'buffers':[{'byteLength':len(buf)}]}
    js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4);buf.extend(b'\0'*(-len(buf)%4));total=12+8+len(js)+8+len(buf)
    return struct.pack('<4sII',b'glTF',2,total)+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf

if __name__=='__main__':
    ap=ArgumentParser();ap.add_argument('output',type=Path);a=ap.parse_args()
    with a.output.open('xb') as f:f.write(make())
