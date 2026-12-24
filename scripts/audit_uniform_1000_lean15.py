import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing
import numpy as np,mujoco,trimesh
from scipy.spatial.transform import Rotation
from tote_layout import contains
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_uniform_xy_1000_lean15_right_home'
def init():
 global m,mesh,home
 m=mujoco.MjModel.from_xml_path(str(OUT/'scenes/stanley_stht60039.xml'));mesh=trimesh.load(ROOT/'assets/stanley_stht60039/reconstruction/mesh_metric.glb',force='mesh');home=np.array(json.loads((OUT/'fixed_home.json').read_text())['arm_qpos'])
def one(r):
 t=np.load(OUT/r['asset_id']/f"attempt_{r['attempt']:04d}"/'trajectory.npz');q=t['qpos'];np.testing.assert_array_equal(q[0,:7],home);assert t['time'][0]==0 and t['stage'][0]=='home';assert np.all(np.diff(t['time'])>0) and np.isfinite(q).all();assert r['home_to_pregrasp_executed'];assert r['planning']['max_extension_ratio']<=.90 and r['planning']['candidates_evaluated']<=96
 result=dict(attempt=r['attempt'],identical_home=True,pickup_verified=r['pickup_verified'],success=r['success'])
 if r['pickup_verified']:
  assert r['handle_grasp_established'] and r['grasp_region']=='black_handle_only' and not r['artificial_attachment'];lo,hi=r['handle_contact_x_range_m'];assert .025<=lo<=hi<=.073;assert np.max(np.abs(np.diff(q[:,:7],axis=0)))<.1
  d=mujoco.MjData(m);bid=m.body('task_tool').id;sid=m.site('right_grasp').id;R=np.array(r['rotation']);target=np.array(r['grasp_world']);errors=[];xy=[];held=[]
  for state,stage in zip(q,t['stage']):
   if stage not in ['approach','lift','hold'] and not (stage=='lower' and r['success']):continue
   d.qpos[:]=state;mujoco.mj_forward(m,d)
   if stage in ['approach','lift','lower']:errors.append(Rotation.from_matrix(R@d.site_xmat[sid].reshape(3,3).T).magnitude())
   if stage=='approach':xy.append(np.linalg.norm(d.site_xpos[sid,:2]-target[:2]))
   if stage=='hold':held.append((mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid])[:,2].min()>.777875+.127+.005)
  result.update(max_vertical_error_deg=float(np.rad2deg(max(errors))),max_approach_xy_error_m=float(max(xy)),suspended_fraction=float(np.mean(held)))
  assert result['max_vertical_error_deg']<=5.01 and result['max_approach_xy_error_m']<=.00801 and result['suspended_fraction']>=.8
  if r['success']:
   d.qpos[:]=q[-1];mujoco.mj_forward(m,d);vertices=mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid];assert contains(vertices,m,d,'gray',left_half=True,check_height=True)
 result['passed']=True;return result
def main():
 rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];schedule=json.loads((OUT/'schedule.json').read_text());assert len(rows)==len(schedule)==1000 and {r['attempt'] for r in rows}==set(range(1000));draws=np.random.default_rng(202612241000).random((1000,3))
 for s,u in zip(schedule,draws):
  assert s['plot_x']==float(.02+.23*u[0]) and s['plot_y']==float(-.15+.25*u[1]) and s['yaw_deg']==float(360*u[2]);np.testing.assert_allclose(s['position'][:2],[.45+s['plot_y'],.1648-s['plot_x']],atol=0,rtol=0)
 for r in rows:assert r['spawn']==schedule[r['attempt']]
 physical=[r for r in rows if r['motion_started']]
 with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:audits=list(pool.map(one,physical))
 summary=dict(all_1000_match_predeclared_uniform_schedule=True,physical_trajectories_checked=len(audits),verified_pickups_checked=sum(r['pickup_verified'] for r in audits),full_successes_checked=sum(r['success'] for r in audits),all_passed=all(r['passed'] for r in audits));(OUT/'sampling_and_trajectory_audit.json').write_text(json.dumps(dict(summary=summary,trajectories=audits),indent=2));print(summary)
if __name__=='__main__':main()
