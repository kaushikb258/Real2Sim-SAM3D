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
from room_visuals import apply_room_visuals
ROOT=Path(__file__).resolve().parents[1];episode=ROOT/'outputs/digit_refined_matched_replay/attempt_078';out=ROOT/'outputs/digit_chin_forward_lean_15deg';out.mkdir(exist_ok=True)
root=apply_room_visuals(ET.parse(out/'scene_lean_15.xml').getroot())
pos=np.array([.15,-1.8,2.0]);target=np.array([.15,0.,.95]);z=pos-target;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
ET.SubElement(root.find('worldbody'),'camera',name='current_overview',pos=' '.join(map(str,pos)),xyaxes=' '.join(map(str,np.r_[x,y])),fovy='60')
ET.ElementTree(root).write(out/'scene_lean_15_improved_room.xml')
m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));set_camera_near_plane(m);m.vis.global_.offwidth=1920;m.vis.global_.offheight=1080;d=mujoco.MjData(m)
states=np.load(episode/'trajectory.npz');i=0;d.qpos[:]=states['qpos'][i];d.qpos[:7]=json.loads((ROOT/'scene/digit_v4/fixed_home.json').read_text())['arm_qpos'];mujoco.mj_forward(m,d)
bodies=[m.body(n).id for n in ['blue_tote','gray_tote','task_tool']];proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies or (m.geom_bodyid[g]==0 and m.geom(g).name.startswith('table_'))]
bindings=[dict(asset_id='globalindustrial_318912gy',position=[.46,0,0]),dict(asset_id='uline_s22723blu',body_name='blue_tote'),dict(asset_id='uline_s22723gr',body_name='gray_tote'),dict(asset_id='stanley_stht60039',body_name='task_tool')]
h=HybridRenderer(m,bindings,proxy,1920,1080)
try:Image.fromarray(h.render(d,'current_overview')).save(out/'side_camera_high_15deg_improved_room.png')
finally:h.close()
(out/'improved_room_metadata.json').write_text(json.dumps(dict(source=str(episode),frame=i,stage='fixed_chest_home',torso_lean_deg=15,camera_mount='fixed world camera on floor-supported mount; optical center 2.0m',resolution=[1920,1080],rendering='Native Digit/room plus Gaussian table, totes and screwdriver; pale tile floor, textured plaster walls, balanced ceiling lighting',camera_position=pos.tolist(),camera_target=target.tolist()),indent=2));print(out/'side_camera_high_15deg_improved_room.png')
