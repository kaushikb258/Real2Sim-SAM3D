"""Digit V4 + GenRobot assembly preview. Mount and control calibration are provisional."""
from pathlib import Path
import xml.etree.ElementTree as E,json,copy
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
from digit_visuals import apply_visuals
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'scene/digit_v4'
def fmt(v):return ' '.join(map(str,np.ravel(v)))
def quat(R):q=Rotation.from_matrix(R).as_quat();return q[[3,0,1,2]]
def camera(parent,name,pos,target,fovy):
 pos=np.array(pos);z=pos-np.array(target);z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
 return E.SubElement(parent,'camera',name=name,pos=fmt(pos),xyaxes=fmt(np.r_[x,y]),fovy=str(fovy))
r=E.parse(ROOT/'scene/layout.xml').getroot();r.set('model','digit_v4_genrobot_candidate');r.find('compiler').attrib.pop('meshdir',None)
for tag in ['actuator','equality','contact']: 
 for el in r.findall(tag):r.remove(el)
w=r.find('worldbody');w.remove(w.find("body[@name='pelvis']"));a=r.find('asset')
for el in list(a):
 if el.tag=='mesh':a.remove(el)
digit=E.parse(out/'robot.xml').getroot()
for mesh in digit.find('asset'):
 mesh.set('file',str(out/'meshes'/mesh.get('file')));a.append(mesh)
robot=digit.find('worldbody/body');w.append(robot)
for tag in ['actuator','contact']:r.append(digit.find(tag))
gen=E.parse(out/'genrobot_import.xml').getroot()
for el in gen.find('asset'):a.append(el)
gb=gen.find('worldbody/body');gb.set('name','genrobot_base')
# Match vendor flange frame to wrist frame for inspection only; real adapter transform unknown.
R=Rotation.from_euler('y',-.2618).as_matrix();p=np.array([-.067889,-3.8794e-5,-.097619]);gb.set('pos',fmt(-R.T@p));gb.set('quat',fmt(quat(R.T)))
r.find(".//body[@name='right_arm_wrist_yaw']").append(gb)
r.append(gen.find('equality'))
for g in gb.iter('geom'):
 if g.get('contype')!='0':g.set('rgba','0 0 0 0');g.set('group','3')
for j in gb.iter('joint'):j.set('damping','.05');j.set('armature','.0001')
# No command actuator is added until the source effort and linkage force mapping are verified.
for b in gb.iter('body'):
 for child in b.findall('body'):E.SubElement(r.find('contact'),'exclude',body1=b.get('name'),body2=child.get('name'))
torso=r.find(".//body[@name='torso_base']")
camera(torso,'chin_rgb',[.15,0,.50],[.60,-.12,-.30],50)
camera(w,'room_side',[1.65,-1.8,1.75],[.3,0,1.0],48)
# Cubemap inputs for an actual equidistant fisheye renderer, not a pinhole substitute.
for name,z,x in [('front',[0,0,1],[1,0,0]),('back',[0,0,-1],[-1,0,0]),('right',[-1,0,0],[0,0,1]),('left',[1,0,0],[0,0,-1]),('up',[0,-1,0],[1,0,0]),('down',[0,1,0],[1,0,0])]:
 y=np.cross(z,x);E.SubElement(gb,'camera',name='wrist_cube_'+name,pos='.02 0 .01',xyaxes=fmt(np.r_[x,y]),fovy='90')
apply_visuals(r);E.indent(r);E.ElementTree(r).write(out/'layout_candidate.xml',encoding='unicode')
m=mujoco.MjModel.from_xml_path(str(out/'layout_candidate.xml'));d=mujoco.MjData(m)
# Check all authored-rest robot collision envelopes against table geometry explicitly,
# since fixed-vs-fixed collision pairs are otherwise filtered by MuJoCo.
robot_geoms=[i for i in range(m.ngeom) if m.geom(i).name.endswith('_collision')]
table=[i for i in range(m.ngeom) if m.geom(i).name.startswith('table_')];bid=m.body('digit_base').id;checks=[]
for dx in [0,.03,.05,.08]:
 m.body_pos[bid,0]=dx;mujoco.mj_forward(m,d);bad=[]
 for i in robot_geoms:
  for j in table:
   dist=mujoco.mj_geomDistance(m,d,i,j,.02,None)
   if dist<-.001:bad.append({'robot_geom':m.geom(i).name,'table_geom':m.geom(j).name,'penetration_m':float(-dist)})
 checks.append({'robot_forward_shift_m':dx,'static_table_penetrations':bad})
valid=[c for c in checks if not c['static_table_penetrations']]
chosen=max([c['robot_forward_shift_m'] for c in valid if c['robot_forward_shift_m']<=.05],default=0.)
robot.set('pos',fmt([chosen,0,0]));E.ElementTree(r).write(out/'layout_candidate.xml',encoding='unicode')
meta={'status':'assembly_preview_only; no valid episode controller yet','robot':'Digit V4 USD; source metadata V4 Alpha','gripper':'Official GenRobot DAS Controller V3 with flange','robot_forward_shift_m':chosen,'distance_checks':checks,'camera_observations':['chin_rgb','wrist_fisheye_rgb'],'review_video_columns':['chin_rgb','wrist_fisheye_rgb','room_side'],'wrist_projection':'equidistant fisheye from six cubemap cameras; provisional 180-degree circular field of view','camera_calibration':'All camera poses/intrinsics provisional; requested chin mount added because source USD has chest/pelvis cameras only','mount_calibration':'GenRobot vendor flange aligned to wrist frame; office adapter transform unknown','limitations':['Finite Digit arm limits absent from downloaded source','Gripper actuator force/linkage calibration pending','Collision envelopes provisional; checks use authored rest pose, not arm approach paths','Base/torso/legs/left arm frozen','Candidate is not the active G1 benchmark scene']}
(out/'candidate_metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps({'forward_shift_m':chosen,'checks':[{k:(len(v) if k=='static_table_penetrations' else v) for k,v in c.items()} for c in checks]},indent=2))
