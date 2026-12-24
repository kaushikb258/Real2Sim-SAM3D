import os
os.environ['MUJOCO_GL']='egl'
import sys,xml.etree.ElementTree as E,numpy as np,mujoco
from pathlib import Path
from PIL import Image
from digit_camera_config import apply_chin_camera
from digit_visuals import apply_visuals,set_camera_near_plane
p=Path('outputs/digit_screwdriver_focus_20/stanley_stht60039/attempt_000');r=apply_chin_camera(apply_visuals(E.parse(p/'scene.xml').getroot()));m=mujoco.MjModel.from_xml_string(E.tostring(r,encoding='unicode'));set_camera_near_plane(m);m.vis.global_.offwidth=1280;m.vis.global_.offheight=720;d=mujoco.MjData(m);d.qpos[:]=np.load(p/'trajectory.npz')['qpos'][0];mujoco.mj_forward(m,d)
out=Path('outputs/digit_review');out.mkdir(exist_ok=True)
with mujoco.Renderer(m,720,1280) as renderer:
 c=mujoco.MjvCamera();c.lookat[:]=[.03,0,1.55];c.distance=1.3;c.azimuth=0;c.elevation=-5
 renderer.update_scene(d,camera=c);Image.fromarray(renderer.render()).save(out/'corrected_head_body.jpg')

with mujoco.Renderer(m,720,1280) as renderer:
 renderer.update_scene(d,camera='chin_rgb');Image.fromarray(renderer.render()).save(out/'corrected_chin.jpg')
for n in ['digit_visual_41_0','digit_visual_43_0','digit_visual_45_0']:
 g=m.geom(n).id;print(n,m.geom_rgba[g],m.mat_rgba[m.geom_matid[g]])
