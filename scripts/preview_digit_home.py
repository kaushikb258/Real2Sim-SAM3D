import os
os.environ['MUJOCO_GL']='egl'
from pathlib import Path
import mujoco,numpy as np
from PIL import Image,ImageDraw
from benchmark_digit import build,Episode,ASSET
from digit_visuals import set_camera_near_plane
_,m,mesh=build(ASSET);e=Episode(m,mesh,ASSET,130);set_camera_near_plane(m);m.vis.global_.offwidth=1000;m.vis.global_.offheight=900;mujoco.mj_forward(m,e.d)
out=Path('outputs/digit_review');out.mkdir(exist_ok=True);canvas=Image.new('RGB',(2000,940),(17,23,31));draw=ImageDraw.Draw(canvas)
with mujoco.Renderer(m,900,1000) as r:
 for i,az in enumerate([0,-65]):
  camera=mujoco.MjvCamera();camera.lookat[:]=[.14,-.05,1.35];camera.distance=1.5;camera.azimuth=az;camera.elevation=-8;r.update_scene(e.d,camera=camera);canvas.paste(Image.fromarray(r.render()),(i*1000,40));draw.text((i*1000+20,14),['Fixed home: front','Fixed home: side'][i],fill='white')
canvas.save(out/'chest_home_pose.jpg',quality=95)
