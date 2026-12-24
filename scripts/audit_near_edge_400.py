import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing
import numpy as np,mujoco,trimesh
from scipy.spatial.transform import Rotation
from tote_layout import contains
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_near_edge_400_physics'
def init():
 global m,mesh,home
 m=mujoco.MjModel.from_xml_path(str(OUT/'scenes/stanley_stht60039.xml'));mesh=trimesh.load(ROOT/'assets/stanley_stht60039/reconstruction/mesh_metric.glb',force='mesh');home=np.array(json.loads((OUT/'fixed_home.json').read_text())['arm_qpos'])
def one(r):
 folder=OUT/r['asset_id']/f"attempt_{r['attempt']:03d}";t=np.load(folder/'trajectory.npz');q=t['qpos'];np.testing.assert_array_equal(q[0,:7],home);assert t['time'][0]==0 and t['stage'][0]=='home';assert np.all(np.diff(t['time'])>0) and np.isfinite(q).all();assert .1648-r['spawn']['position'][1]>=.02 and r['spawn']['position'][0]-.45<-.05
 result=dict(attempt=r['attempt'],identical_home=True,requested_region=True,success=r['success'])
 if r['success']:
  assert r['home_to_pregrasp_executed'] and r['handle_grasp_established'] and r['grasp_region']=='black_handle_only' and not r['artificial_attachment'];np.testing.assert_allclose(r['grasp_local'],[.048,0,0]);lo,hi=r['handle_contact_x_range_m'];assert .025<=lo<=hi<=.073;assert np.max(np.abs(np.diff(q[:,:7],axis=0)))<.1
  d=mujoco.MjData(m);bid=m.body('task_tool').id;sid=m.site('right_grasp').id;R=np.array(r['rotation']);target=np.array(r['grasp_world']);errors=[];xy=[];held=[]
  for state,stage in zip(q,t['stage']):
   if stage not in ['approach','lift','lower','hold']:continue
   d.qpos[:]=state;mujoco.mj_forward(m,d)
   if stage in ['approach','lift','lower']:errors.append(Rotation.from_matrix(R@d.site_xmat[sid].reshape(3,3).T).magnitude())
   if stage=='approach':xy.append(np.linalg.norm(d.site_xpos[sid,:2]-target[:2]))
   if stage=='hold':held.append((mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid])[:,2].min()>.777875+.127+.005)
  d.qpos[:]=q[-1];mujoco.mj_forward(m,d);vertices=mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid]
  result.update(max_vertical_error_deg=float(np.rad2deg(max(errors))),max_approach_xy_error_m=float(max(xy)),suspended_fraction=float(np.mean(held)),final_containment=bool(contains(vertices,m,d,'gray',left_half=True,check_height=True)))
  assert result['max_vertical_error_deg']<=5.01 and result['max_approach_xy_error_m']<=.00801 and result['suspended_fraction']>=.8 and result['final_containment']
 result['passed']=True;return result
def main():
 rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];assert len(rows)==400 and len({r['attempt'] for r in rows})==400;assert len({tuple(r['spawn']['position'])+tuple(r['spawn']['quaternion_wxyz']) for r in rows})==400
 (OUT/'fixed_home.json').write_bytes((ROOT/'scene/digit_v4/fixed_home.json').read_bytes())
 with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:audits=list(pool.map(one,rows))
 (OUT/'saved_state_audit.json').write_text(json.dumps(audits,indent=2));print(dict(episodes_audited=len(audits),successful_trajectories_audited=sum(r['success'] for r in audits),all_passed=all(r['passed'] for r in audits)))
if __name__=='__main__':main()
