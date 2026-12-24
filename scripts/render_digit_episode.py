"""Render saved contact episode: chin RGB | actual fisheye RGB | room side."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import argparse,json,numpy as np,mujoco,imageio.v2 as imageio
from PIL import Image,ImageDraw
from hybrid_renderer import HybridRenderer
from digit_cameras import fisheye
from digit_camera_config import apply_chin_camera
from digit_visuals import apply_visuals,set_camera_near_plane
import xml.etree.ElementTree as ET
p=argparse.ArgumentParser();p.add_argument('episode');p.add_argument('--fps',type=int,default=10);p.add_argument('--out');p.add_argument('--preview-only',action='store_true');a=p.parse_args();episode=Path(a.episode).resolve();out=Path(a.out).resolve() if a.out else episode;out.mkdir(parents=True,exist_ok=True);result=json.loads((episode/'result.json').read_text());aid=result['asset_id']
root=apply_chin_camera(apply_visuals(ET.parse(episode/'scene.xml').getroot()));m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));set_camera_near_plane(m);m.vis.global_.offwidth=1280;m.vis.global_.offheight=720;d=mujoco.MjData(m);states=np.load(episode/'trajectory.npz')
bodies=[m.body(n).id for n in ['blue_tote','gray_tote','task_tool']];proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies or (m.geom_bodyid[g]==0 and m.geom(g).name.startswith('table_'))]
bindings=[dict(asset_id='globalindustrial_318912gy',position=[.46,0,0]),dict(asset_id='uline_s22723blu',body_name='blue_tote'),dict(asset_id='uline_s22723gr',body_name='gray_tote'),dict(asset_id=aid,body_name='task_tool')]
h=HybridRenderer(m,bindings,proxy,1280,720);cube=HybridRenderer(m,bindings,proxy,720,720)
class Adapter:
 def update_scene(self,data,camera):self.data=data;self.camera=camera
 def render(self):return cube.render(self.data,self.camera)
adapter=Adapter();times=np.arange(states['time'][0],states['time'][-1],1/a.fps);indices=np.minimum(np.searchsorted(states['time'],times),len(states['time'])-1)
if a.preview_only:
 indices=np.array([0,len(states['time'])//2,len(states['time'])-1]);times=states['time'][indices]
for name in ['chin_rgb','wrist_fisheye_rgb']:(out/name).mkdir(exist_ok=True)
writer=None if a.preview_only else imageio.get_writer(out/'three_views.mp4',fps=a.fps,codec='libx264',quality=8,macro_block_size=16)
try:
 for n,i in enumerate(indices):
  d.qpos[:]=states['qpos'][i];mujoco.mj_forward(m,d)
  chin=h.render(d,'chin_rgb');wrist=fisheye(adapter,m,d);side=h.render(d,'room_side');canvas=Image.new('RGB',(3840,784),(17,23,31));draw=ImageDraw.Draw(canvas)
  for col,(label,rgb) in enumerate(zip(['Digit chin RGB','Right wrist fisheye RGB — assumed 180 deg','Room side RGB'],[chin,wrist,side])):
   im=Image.fromarray(rgb);canvas.paste(im,(col*1280+(280 if col==1 else 0),32));draw.text((col*1280+12,8),label,fill='white')
   if col<2:im.save(out/['chin_rgb','wrist_fisheye_rgb'][col]/f'{n:06d}.jpg',quality=92)
  draw.text((12,760),f"{aid} | {states['stage'][i]} | {times[n]-times[0]:.1f} s | simulation assumptions",fill='white');
  if writer is not None:writer.append_data(np.asarray(canvas))
  if a.preview_only or n==0 or n==len(indices)-1:canvas.save(out/f'preview_{n:04d}.jpg')
  if n%25==0:print('FRAME',n,'/',len(indices),flush=True)
finally:
 if writer is not None:writer.close()
 cube.close();h.close()
np.savez_compressed(out/'rgb_alignment.npz',time=times,trajectory_index=indices)
(out/'render_complete.json').write_text(json.dumps(dict(source_episode=str(episode),preview_only=a.preview_only,visual_materials='Digit USD subsets',near_plane_m=.001,frames=len(indices),fps=a.fps,size=[3840,784],cameras=['chin_rgb','wrist_fisheye_rgb','room_side'],fisheye='equidistant180deg; calibration assumed',rendering='Gaussian assets + native robot/room; approximate depth occlusion'),indent=2))
