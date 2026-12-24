"""Compare fixed torso lean with re-aimed chin camera at identical chest-home joints."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import xml.etree.ElementTree as ET
import json
import argparse
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
from hybrid_renderer import HybridRenderer
from digit_visuals import apply_visuals,set_camera_near_plane
from digit_camera_config import CHIN_POSITION
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--angles',type=float,nargs='+',default=[0,3,5,8]);parser.add_argument('--output',default='digit_chin_forward_lean_comparison');args=parser.parse_args()
ANGLES=[int(a) if a.is_integer() else a for a in map(float,args.angles)]
OUT=ROOT/'outputs'/args.output;OUT.mkdir(exist_ok=True)
SOURCE=ROOT/'outputs/digit_refined_matched_replay/attempt_078'
W,H=1920,1080
TARGET=np.array([.45,0.,.84]) # Straight ahead: pitch only, no camera yaw or roll.
def fmt(a):return ' '.join(map(str,a))
def make(angle):
 root=apply_visuals(ET.parse(SOURCE/'scene.xml').getroot())
 base=root.find(".//body[@name='digit_base']");torso=base.find("body[@name='torso_base']")
 pivot=np.fromstring(torso.get('pos'),sep=' ');R=Rotation.from_euler('y',angle,degrees=True)
 for body in list(base.findall('body')):
  name=body.get('name','')
  if body is torso or name.startswith('left_arm_') or name in ['forward_chest_camera_mount','backward_pelvis_camera_mount','downward_pelvis_camera_mount']:
   p=np.fromstring(body.get('pos','0 0 0'),sep=' ')
   q=np.fromstring(body.get('quat','1 0 0 0'),sep=' ')
   body.set('pos',fmt(pivot+R.apply(p-pivot)))
   body.set('quat',fmt((R*Rotation.from_quat(q,scalar_first=True)).as_quat(scalar_first=True)))
 camera=torso.find("camera[@name='chin_rgb']")
 worldpivot=np.fromstring(base.get('pos'),sep=' ')+pivot
 target=R.inv().apply(TARGET-worldpivot)
 z=CHIN_POSITION-target;z/=np.linalg.norm(z)
 x=np.cross(R.inv().apply([0,0,1]),z);x/=np.linalg.norm(x);y=np.cross(z,x)
 camera.set('pos',fmt(CHIN_POSITION));camera.set('xyaxes',fmt(np.r_[x,y]));camera.set('fovy','50')
 return root
states=np.load(SOURCE/'trajectory.npz')
configs=[];needed=[]
for angle in ANGLES:
 root=make(angle);m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));d=mujoco.MjData(m)
 d.qpos[:]=states['qpos'][0];d.qpos[:7]=json.loads((ROOT/'scene/digit_v4/fixed_home.json').read_text())['arm_qpos'];mujoco.mj_forward(m,d)
 cid=m.camera('chin_rgb').id;points=[]
 assert np.allclose(d.cam_xmat[cid].reshape(3,3)[:,0],[0,-1,0],atol=1e-8), 'Camera horizontal axis must align with table'
 up=d.xmat[m.body('torso_base').id].reshape(3,3)[:,2]
 assert abs(up[1])<1e-10 and np.isclose(up[0],np.sin(np.deg2rad(angle))), 'Lean must be forward only'
 for name in ['blue_tote','gray_tote']:
  center=d.xpos[m.body(name).id]
  for dx in [-.1905,.1905]:
   for dy in [-.3048,.3048]:
    for dz in [0,.127]:points.append(center+[dx,dy,dz])
 cam=(np.array(points)-d.cam_xpos[cid])@d.cam_xmat[cid].reshape(3,3)
 ratios=np.maximum(np.abs(cam[:,1])/(-cam[:,2]),np.abs(cam[:,0])/(-cam[:,2])/(W/H))
 needed.append(float(np.rad2deg(2*np.arctan(max(ratios)/.90))))
 configs.append((angle,root,m,d))
fovy=max(50.,float(np.ceil(max(needed))))
metadata={'angles_deg':ANGLES,'fixed_home':True,'target_world_m':TARGET.tolist(),'common_vertical_fov_deg':fovy,'camera_reaimed_for_each_lean':True,'camera_yaw_deg':0,'camera_roll_deg':0,'torso_rotation_axis':'world +Y; +Z leans toward table at +X','source':str(SOURCE),'renders':[]}
thumbs=[]
for angle,root,m,d in configs:
 root.find(".//camera[@name='chin_rgb']").set('fovy',str(fovy));m.cam_fovy[m.camera('chin_rgb').id]=fovy
 ET.ElementTree(root).write(OUT/f'scene_lean_{angle:02d}.xml')
 set_camera_near_plane(m);m.vis.global_.offwidth=W;m.vis.global_.offheight=H
 bodies=[m.body(n).id for n in ['blue_tote','gray_tote','task_tool']]
 proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies or (m.geom_bodyid[g]==0 and (m.geom(g).name or '').startswith('table_'))]
 bindings=[dict(asset_id='globalindustrial_318912gy',position=[.46,0,0]),dict(asset_id='uline_s22723blu',body_name='blue_tote'),dict(asset_id='uline_s22723gr',body_name='gray_tote'),dict(asset_id='stanley_stht60039',body_name='task_tool')]
 h=HybridRenderer(m,bindings,proxy,W,H)
 try:im=Image.fromarray(h.render(d,'chin_rgb'))
 finally:h.close()
 name=f'chin_lean_{angle:02d}deg.png';im.save(OUT/name)
 thumb=im.resize((960,540));panel=Image.new('RGB',(960,580),'#17202b');panel.paste(thumb,(0,40));ImageDraw.Draw(panel).text((18,12),f'{angle} degrees FORWARD lean | pitch-only chin view | fixed chest home',fill='white');thumbs.append(panel)
 metadata['renders'].append({'angle_deg':angle,'file':name,'camera_world_position':d.cam_xpos[m.camera('chin_rgb').id].tolist()})
 print(name,flush=True)
canvas=Image.new('RGB',(960*min(2,len(thumbs)),580*((len(thumbs)+1)//2)))
for i,im in enumerate(thumbs):canvas.paste(im,((i%2)*960,(i//2)*580))
canvas.save(OUT/'chin_lean_comparison.jpg',quality=95)
(OUT/'metadata.json').write_text(json.dumps(metadata,indent=2));print('COMPLETE',OUT,flush=True)
