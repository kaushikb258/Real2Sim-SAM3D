"""Fixed room-side view of the saved 15-degree forward lean at chest home."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np,mujoco,json
from PIL import Image
from hybrid_renderer import HybridRenderer
from digit_visuals import apply_visuals,set_camera_near_plane
from digit_camera_config import apply_chin_camera
ROOT=Path(__file__).resolve().parents[1];episode=ROOT/'outputs/digit_refined_matched_replay/attempt_078';out=ROOT/'outputs/digit_chin_forward_lean_15deg';out.mkdir(exist_ok=True)
root=ET.parse(out/'scene_lean_15.xml').getroot()
pos=np.array([.15,-3.3,2.0]);target=np.array([.15,0.,.95]);z=pos-target;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
ET.SubElement(root.find('worldbody'),'camera',name='current_overview',pos=' '.join(map(str,pos)),xyaxes=' '.join(map(str,np.r_[x,y])),fovy='38')
ET.SubElement(root.find('worldbody'),'light',name='preview_fill',pos='2 -2 3',dir='-1 1 -1',directional='true',ambient='.08 .08 .08',diffuse='.65 .65 .65',specular='.1 .1 .1',castshadow='false')
m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));set_camera_near_plane(m);m.vis.headlight.ambient[:]=.35;m.vis.headlight.diffuse[:]=.6;m.vis.global_.offwidth=1920;m.vis.global_.offheight=1080;d=mujoco.MjData(m)
states=np.load(episode/'trajectory.npz');i=0;d.qpos[:]=states['qpos'][i];d.qpos[:7]=json.loads((ROOT/'scene/digit_v4/fixed_home.json').read_text())['arm_qpos'];mujoco.mj_forward(m,d)
bodies=[m.body(n).id for n in ['blue_tote','gray_tote','task_tool']];proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies or (m.geom_bodyid[g]==0 and m.geom(g).name.startswith('table_'))]
bindings=[dict(asset_id='globalindustrial_318912gy',position=[.46,0,0]),dict(asset_id='uline_s22723blu',body_name='blue_tote'),dict(asset_id='uline_s22723gr',body_name='gray_tote'),dict(asset_id='stanley_stht60039',body_name='task_tool')]
m.vis.map.znear=.01/m.stat.extent
h=HybridRenderer(m,bindings,proxy,1920,1080)
try:
 rr=h.renderer
 for label,opt in [('native',h.full),('hidden',h.hidden)]:
  rr.update_scene(d,camera='current_overview',scene_option=opt)
  Image.fromarray(rr.render().copy()).save(out/f'diagnostic_{label}.png')
  print(label,'scene geometry IDs',[int(g.objid) for g in rr.scene.geoms[:rr.scene.ngeom] if int(g.objid) in proxy],flush=True)
 print('proxy IDs',proxy,flush=True)
 print('model planes',m.stat.extent,m.vis.map.znear,m.vis.map.zfar,'sceneplanes',[(c.frustum_near,c.frustum_far) for c in rr.scene.camera],flush=True)
 rr.enable_depth_rendering();rr.update_scene(d,camera='current_overview',scene_option=h.hidden);dd=rr.render();rr.disable_depth_rendering();print('native depth percentiles',np.percentile(dd,[0,50,100]),flush=True)
 Image.fromarray(h.render(d,'current_overview')).save(out/'diagnostic_hybrid.png')
finally:h.close()
(out/'side_camera_high_metadata.json').write_text(json.dumps(dict(source=str(episode),frame=i,stage='fixed_chest_home',torso_lean_deg=15,camera_mount='fixed world camera on floor-supported mount; optical center 2.0m',resolution=[1920,1080],rendering='Native Digit/room plus Gaussian table, totes and screwdriver; preview-only fill lighting',camera_position=pos.tolist(),camera_target=target.tolist()),indent=2));print(out/'side_camera_high_15deg.png')
