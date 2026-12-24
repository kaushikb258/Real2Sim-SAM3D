from pathlib import Path
import json,numpy as np,mujoco,trimesh
from scipy.spatial.transform import Rotation
from tote_layout import contains
from benchmark_digit import SIGNS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_handle_offset_failures_50'
rows=[json.loads(l) for l in (OUT/'results.jsonl').read_text().splitlines()];selected=json.loads((OUT/'selected_failures.json').read_text());original={r['attempt']:r for r in selected};assert len(rows)==len(selected)==50 and len({r['source_attempt'] for r in rows})==50
m=mujoco.MjModel.from_xml_path(str(OUT/'scene.xml'));mesh=trimesh.load(ROOT/'assets/stanley_stht60039/reconstruction/mesh_metric.glb',force='mesh');home=np.array(json.loads((OUT/'fixed_home.json').read_text())['arm_qpos']);bid=m.body('task_tool').id;sid=m.site('right_grasp').id;audits=[]
for row in rows:
 assert row['spawn']==original[row['source_attempt']]['spawn'];assert row['seed']==original[row['source_attempt']]['seed'];assert not row['baseline']['green']
 for test in row['offset_tests']:
  if test['physical'] is None:continue
  r=test['physical'];offset=test['offset_m'];folder=OUT/f"attempt_{row['source_attempt']:04d}"/f'offset_{offset:+.3f}';t=np.load(folder/'trajectory.npz');q=t['qpos'];np.testing.assert_array_equal(q[0,:7],home);assert t['time'][0]==0 and np.all(np.diff(t['time'])>0)
  approach=t['stage']=='approach'
  if approach.any():np.testing.assert_allclose(t['actions'][approach,7:13],np.tile(.4*SIGNS,(int(approach.sum()),1)),atol=1e-12)
  a=dict(source_attempt=row['source_attempt'],offset_m=offset,identical_home=True,open_fingers_during_descent=bool(approach.any()),pickup_verified=test['pickup_verified'],full_task_success=r['success'])
  if test['pickup_verified']:
   np.testing.assert_allclose(r['grasp_local'],[.048+offset,0,0]);lo,hi=r['handle_contact_x_range_m'];assert .025<=lo<=hi<=.073;assert not r['artificial_attachment'];assert r['home_to_pregrasp_executed']
   d=mujoco.MjData(m);R=np.array(r['rotation']);target=np.array(r['grasp_world']);errors=[];before=[];xy=[];held=[]
   for state,stage in zip(q,t['stage']):
    if stage not in ['above_handle','approach','lift','hold'] and not (r['success'] and stage=='lower'):continue
    d.qpos[:]=state;mujoco.mj_forward(m,d)
    err=Rotation.from_matrix(R@d.site_xmat[sid].reshape(3,3).T).magnitude()
    if stage=='above_handle':before.append(err)
    if stage in ['approach','lift','lower']:errors.append(err)
    if stage=='approach':xy.append(np.linalg.norm(d.site_xpos[sid,:2]-target[:2]))
    if stage=='hold':held.append((mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid])[:,2].min()>.777875+.127+.005)
   a.update(max_before_descent_orientation_error_deg=float(np.rad2deg(max(before))),max_vertical_error_deg=float(np.rad2deg(max(errors))),max_approach_xy_error_m=float(max(xy)),suspended_hold_fraction=float(np.mean(held)))
   assert a['max_before_descent_orientation_error_deg']<=5.01 and a['max_vertical_error_deg']<=5.01 and a['max_approach_xy_error_m']<=.00801 and a['suspended_hold_fraction']>=.8
   if r['success']:
    d.qpos[:]=q[-1];mujoco.mj_forward(m,d);v=mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid];assert contains(v,m,d,'gray',left_half=True,check_height=True)
  a['passed']=True;audits.append(a)
result=dict(unchanged_original_poses_verified=50,physical_trajectories_audited=len(audits),all_passed=all(a['passed'] for a in audits),trajectories=audits);(OUT/'saved_state_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
