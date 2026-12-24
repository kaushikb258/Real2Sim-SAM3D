import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import json,xml.etree.ElementTree as ET
import numpy as np,mujoco
from PIL import Image,ImageDraw
from hybrid_renderer import HybridRenderer
from digit_visuals import set_camera_near_plane
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_right_offset_home'
m=mujoco.MjModel.from_xml_path(str(OUT/'scene.xml'));set_camera_near_plane(m);m.vis.global_.offwidth=1920;m.vis.global_.offheight=1080;d=mujoco.MjData(m)
bodies=[m.body(n).id for n in ['blue_tote','gray_tote','task_tool']];proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies or (m.geom_bodyid[g]==0 and (m.geom(g).name or '').startswith('table_'))]
bindings=[dict(asset_id='globalindustrial_318912gy',position=[.46,0,0]),dict(asset_id='uline_s22723blu',body_name='blue_tote'),dict(asset_id='uline_s22723gr',body_name='gray_tote'),dict(asset_id='stanley_stht60039',body_name='task_tool')]
robot=m.body('digit_base').id
robotids=[]
for g in range(m.ngeom):
 b=int(m.geom_bodyid[g])
 while b and b!=robot:b=int(m.body_parentid[b])
 if b==robot and m.geom_group[g] in [0,1,2]:robotids.append(g)
original_groups=m.geom_group.copy();m.geom_group[robotids]=4
h=HybridRenderer(m,bindings,proxy,1920,1080)
h.hidden.geomgroup[4]=1;h.full.geomgroup[4]=1
meta=json.loads((OUT/'candidates.json').read_text());cases=[('original',0)]+[(r['label'],r['right_shift_m']) for r in meta['candidates'] if r['feasible']];stats=[];thumbs=[]
try:
 for label,shift in cases:
  d.qpos[:]=np.load(OUT/f'home_{label}_qpos.npy');mujoco.mj_forward(m,d)
  im=Image.fromarray(h.render(d,'chin_rgb'));im.save(OUT/f'chin_home_{label}.png')
  masks=[]
  for show in [False,True]:
   opt=mujoco.MjvOption();opt.geomgroup[5]=1;opt.geomgroup[4]=int(show)
   h.renderer.enable_segmentation_rendering();h.renderer.update_scene(d,camera='chin_rgb',scene_option=opt);seg=h.renderer.render().copy();h.renderer.disable_segmentation_rendering()
   masks.append(seg)
  ratios={}
  for name in ['blue_tote','gray_tote']:
   ids=np.where(m.geom_bodyid==m.body(name).id)[0]
   full=np.isin(masks[0][:,:,0],ids)&(masks[0][:,:,1]==mujoco.mjtObj.mjOBJ_GEOM)
   visible=np.isin(masks[1][:,:,0],ids)&(masks[1][:,:,1]==mujoco.mjtObj.mjOBJ_GEOM)
   ratios[name]=float(np.sum(visible&full)/max(1,np.sum(full)))
  stats.append({'label':label,'right_shift_m':shift,'unoccluded_tote_fraction':ratios})
  thumb=Image.new('RGB',(960,580),'#17202b');thumb.paste(im.resize((960,540)),(0,40));ImageDraw.Draw(thumb).text((15,12),f'Home shift right: {round(shift*100)} cm | chin camera',fill='white');thumbs.append(thumb)
  print(label,ratios,flush=True)
finally:h.close();m.geom_group[:]=original_groups
canvas=Image.new('RGB',(1920,580*((len(thumbs)+1)//2)))
for i,im in enumerate(thumbs):canvas.paste(im,((i%2)*960,(i//2)*580))
canvas.save(OUT/'chin_home_comparison.jpg',quality=95);(OUT/'visibility.json').write_text(json.dumps(stats,indent=2))
