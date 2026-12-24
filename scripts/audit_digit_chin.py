"""Check actual torso visibility in sampled successful states without hiding geometry."""
import os
os.environ['MUJOCO_GL']='egl'
from pathlib import Path
import json,xml.etree.ElementTree as E,numpy as np,mujoco
from digit_visuals import apply_visuals,set_camera_near_plane
from digit_camera_config import apply_chin_camera
ROOT=Path(__file__).resolve().parents[1];run=ROOT/'outputs/digit_screwdriver_focus_20';audit=[]
for attempt in [0,1]:
 p=run/f'stanley_stht60039/attempt_{attempt:03d}';root=apply_chin_camera(apply_visuals(E.parse(p/'scene.xml').getroot()));m=mujoco.MjModel.from_xml_string(E.tostring(root,encoding='unicode'));set_camera_near_plane(m);d=mujoco.MjData(m);t=np.load(p/'trajectory.npz');torso=m.body('torso_base').id
 out=run/'review'/f'episode_{1 if attempt==0 else 2:02d}';E.ElementTree(root).write(out/'render_scene.xml',encoding='unicode')
 ids=[g for g in range(m.ngeom) if m.geom_bodyid[g]==torso]
 with mujoco.Renderer(m,360,640) as r:
  r.enable_segmentation_rendering()
  for i in np.unique(np.linspace(0,len(t['qpos'])-1,12,dtype=int)):
   d.qpos[:]=t['qpos'][i];mujoco.mj_forward(m,d);r.update_scene(d,camera='chin_rgb');seg=r.render();visible=np.isin(seg[...,0],ids)&(seg[...,1]==mujoco.mjtObj.mjOBJ_GEOM);audit.append(dict(attempt=attempt,frame=int(i),stage=str(t['stage'][i]),torso_pixels=int(visible.sum())))
(run/'review/chin_visibility_audit.json').write_text(json.dumps(audit,indent=2));print('Maximum torso pixels:',max(x['torso_pixels'] for x in audit),'across',len(audit),'sampled states')
