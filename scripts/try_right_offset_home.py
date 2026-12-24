"""Find chest-height lateral home candidates in the 15-degree lean scene."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import json,xml.etree.ElementTree as ET
import numpy as np,mujoco,trimesh
from benchmark_digit import Episode,ASSET
from digit_home_motion import CollisionChecker,plan
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_right_offset_home';OUT.mkdir(exist_ok=True)
source=ROOT/'outputs/digit_chin_forward_lean_15deg/scene_lean_15_improved_room.xml'
root=ET.parse(source).getroot();m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
states=np.load(ROOT/'outputs/digit_refined_matched_replay/attempt_078/trajectory.npz');q=states['qpos'][0].copy();q[:7]=json.loads((ROOT/'scene/digit_v4/fixed_home.json').read_text())['arm_qpos']
mesh=trimesh.load(ROOT/'assets'/ASSET/'reconstruction/mesh_metric.obj',force='mesh')
e=Episode(m,mesh,ASSET,600,spawn_override={'position':q[13:16].tolist(),'quaternion_wxyz':q[16:20].tolist()});e.d.qpos[:]=q;e.command=q[:13].copy();mujoco.mj_forward(m,e.d)
e.R=e.d.site_xmat[e.site].reshape(3,3).copy();start=e.d.site_xpos[e.site].copy();e.ik_max_iterations=600
checker=CollisionChecker(e);rng=np.random.default_rng(600);results=[]
np.save(OUT/'home_original_qpos.npy',q)
for shift in [.10,.16,.22,.28]:
 target=start+[0,-shift,0];best=None
 for trial in range(24):
  initial=e.command.copy()
  if trial:initial[:7]=np.clip(q[:7]+rng.normal(0,.45,7),m.jnt_range[:7,0]+.01,m.jnt_range[:7,1]-.01)
  try:sol=e.ik(target,initial)
  except Exception:continue
  if not checker.clear(sol[:7]):continue
  try:route=plan(e,sol)
  except Exception:continue
  cost=np.linalg.norm(sol[:7]-q[:7])
  if best is None or cost<best[0]:best=(cost,sol,route)
 if best is None:
  results.append({'right_shift_m':shift,'feasible':False});print(shift,'no candidate',flush=True);continue
 _,sol,route=best;newq=q.copy();newq[:13]=sol
 label=f'{round(shift*100):02d}cm';np.save(OUT/f'home_{label}_qpos.npy',newq)
 results.append({'right_shift_m':shift,'feasible':True,'label':label,'arm_qpos':sol[:7].tolist(),'target_world':target.tolist(),'home_route':[x.tolist() for x in route]})
 print(shift,'candidate found',flush=True)
ET.ElementTree(root).write(OUT/'scene.xml')
(OUT/'candidates.json').write_text(json.dumps({'source':str(source),'original_tcp_world':start.tolist(),'rotation_world':e.R.tolist(),'candidates':results},indent=2))
