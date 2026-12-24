"""Fresh IID uniform XY/yaw trials; retain every rejected start."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing,collections,xml.etree.ElementTree as ET,hashlib
import numpy as np,mujoco
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import benchmark_digit as b
from refined_pickup_workspace import screen_refined
from pickup_workspace import POLICY
from tote_layout import source_xy_bounds,TOTE_CENTERS,BASE_THICKNESS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_uniform_xy_1000_lean15_right_home';SEED=202612241000

def init():
 global model,mesh,hull,home
 model=mujoco.MjModel.from_xml_path(str(OUT/'scenes/stanley_stht60039.xml'));mesh=b.base.trimesh.load(ROOT/'assets'/b.ASSET/'reconstruction/mesh_metric.glb',force='mesh');home=json.loads((OUT/'fixed_home.json').read_text());hull=mesh.vertices[ConvexHull(mesh.vertices[:,:2]).vertices,:2]

def episode(seed,spawn):
 e=b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn)
 e.home=home;e.d.qpos[:7]=home['arm_qpos'];e.command=e.d.qpos[:13].copy();mujoco.mj_forward(model,e.d)
 return e

def run(spawn):
 attempt=spawn['attempt'];seed=spawn['seed'];folder=OUT/b.ASSET/f'attempt_{attempt:04d}';folder.mkdir(parents=True)
 yaw=np.deg2rad(spawn['yaw_deg']);c,s=np.cos(yaw),np.sin(yaw);v=hull@np.array([[c,-s],[s,c]]).T;lo,hi=source_xy_bounds(.03);xy=np.array(spawn['position'][:2]);e=None
 if np.any(v.min(0)+xy<lo) or np.any(v.max(0)+xy>hi):check=dict(green=False,reason='initial_boundary_clearance')
 else:
  e=episode(seed,spawn);e.step('home',steps=0);check=screen_refined(e,starts=48,iterations=600,path_step=.005)
 result=dict(attempt=attempt,asset_id=b.ASSET,seed=seed,spawn=spawn,planning=check,motion_started=False,success=False,pickup_verified=False,reason=check['reason'])
 if check['green']:
  e=episode(seed,spawn);e.ik_max_iterations=600
  def selected(target,R):
   if np.linalg.norm(np.array(check['rotation'])-R)<1e-6 and np.linalg.norm(np.array(check['high'])-target)<1e-6:
    d=mujoco.MjData(model);d.qpos[:]=check['pregrasp_qpos'];mujoco.mj_forward(model,d)
    pe=float(np.linalg.norm(d.site_xpos[e.site]-target));re=float(Rotation.from_matrix(R@d.site_xmat[e.site].reshape(3,3).T).magnitude())
    return dict(qpos=np.array(check['pregrasp_qpos']),position_error=pe,orientation_error=re,penetration=0.,score=pe+.15*re)
   return dict(qpos=e.d.qpos.copy(),position_error=999.,orientation_error=999.,penetration=999.,score=999.)
  e.pregrasp=selected;result.update(e.execute());result['motion_started']=True;result['pickup_verified']=bool(result.get('handle_grasp_established') and result.get('hold_fraction',0)>=.8 and any(s['stage']=='hold' for s in result.get('stages',[])))
 (folder/'result.json').write_text(json.dumps(result,indent=2));(folder/'scene.xml').symlink_to('../../scenes/stanley_stht60039.xml')
 if e is not None and e.records:
  r=e.records;np.savez_compressed(folder/'trajectory.npz',time=[x[0] for x in r],qpos=[x[1] for x in r],qvel=[x[2] for x in r],actions=[x[3] for x in r],actuator_controls=[x[5] for x in r],stage=[x[6] for x in r],contact_force_N=[x[7] for x in r],grasp_position=[x[8] for x in r])
 return result

def main():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();root=ET.parse(ROOT/'outputs/digit_chin_forward_lean_15deg/scene_lean_15_improved_room.xml').getroot();mesh=b.base.trimesh.load(ROOT/'assets'/b.ASSET/'reconstruction/mesh_metric.glb',force='mesh');ET.ElementTree(root).write(OUT/'scenes/stanley_stht60039.xml',encoding='unicode');(OUT/'fixed_home.json').write_bytes((ROOT/'scene/digit_v4/fixed_home.json').read_bytes())
 rng=np.random.default_rng(SEED);draws=rng.random((1000,3));schedule=[];z=float(TOTE_CENTERS['blue'][2]+BASE_THICKNESS-mesh.vertices[:,2].min()+.002)
 for i,(ux,uy,ua) in enumerate(draws):
  px=.02+.23*ux;py=-.15+.25*uy;yaw=2*np.pi*ua;seed=SEED+i
  schedule.append(dict(attempt=i,seed=seed,planner_seed=seed,plot_x=float(px),plot_y=float(py),yaw_deg=float(360*ua),position=[float(.45+py),float(.1648-px),z],quaternion_wxyz=[float(np.cos(yaw/2)),0,0,float(np.sin(yaw/2))]))
 (OUT/'schedule.json').write_text(json.dumps(schedule,indent=2));(OUT/'protocol.json').write_text(json.dumps(dict(trials=1000,seed=SEED,plot_x_range_m=[.02,.25],plot_y_range_m=[-.15,.1],yaw_range_deg=[0,360],sampling='Fresh simulations of the identical predeclared 1000 IID uniform X/Y/yaw starts used in the upright baseline, including all rejected starts. No resampling or replacement; no prior trajectory reuse.',baseline='outputs/digit_uniform_xy_1000',torso_forward_lean_deg=15,home_right_shift_m=.16,comparison='Paired starts and planner seeds; lean plus new home are changed together; not a lean-only ablation.',coordinates='plot X = 0.1648 - world Y; plot Y = world X - 0.45; tool origin coordinates.',policy=POLICY,ik_iterations=600,starts_per_vertical_orientation=48,path_waypoint_spacing_m=.005,plot_cell_size_m=.005,interpretation='1000 sampled trial starts; clearance and planning rejections are retained and reported separately from physically executed episodes.',training='Not started'),indent=2))
 for name in ['study_uniform_1000_lean15.py','refined_pickup_workspace.py','benchmark_digit.py','pickup_workspace.py','digit_home_motion.py','screwdriver_grasp.py']:(OUT/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 assert schedule==json.loads((ROOT/'outputs/digit_uniform_xy_1000/schedule.json').read_text()), 'Paired schedule mismatch'
 rows=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  futures=[pool.submit(run,s) for s in schedule]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();rows.append(r)
   with (OUT/'attempts.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary=dict(completed=len(rows),planned=1000,physical_episodes=sum(r['motion_started'] for r in rows),verified_pickups=sum(r['pickup_verified'] for r in rows),full_task_successes=sum(r['success'] for r in rows),reasons=dict(collections.Counter(r['reason'] for r in rows)));(OUT/'summary.json').write_text(json.dumps(summary))
   if len(rows)%25==0:print(summary,flush=True)
 (OUT/'complete.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
