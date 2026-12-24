"""Independent saved-state checks for successful Digit episodes."""
from pathlib import Path
import json,argparse,numpy as np,mujoco,trimesh
from scipy.spatial.transform import Rotation
from tote_layout import contains
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--run',default='digit_evaluation_100');a=p.parse_args();run=ROOT/'outputs'/a.run
rows=[json.loads(l) for l in (run/'attempts.jsonl').read_text().splitlines()];audits=[]
for r in rows:
 if not r['success']:continue
 folder=run/r['asset_id']/f"attempt_{r['attempt']:03d}";m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));d=mujoco.MjData(m);trajectory=np.load(folder/'trajectory.npz');mesh=trimesh.load(ROOT/'assets'/r['asset_id']/'reconstruction/mesh_metric.glb',force='mesh');bid=m.body('task_tool').id;sid=m.site('right_grasp').id;target=np.array(r['grasp_world']);R=np.array(r['rotation']);orientation=[];xy=[];held=[]
 for q,stage in zip(trajectory['qpos'],trajectory['stage']):
  d.qpos[:]=q;mujoco.mj_forward(m,d)
  if stage in ['approach','lift','lower']:orientation.append(Rotation.from_matrix(R@d.site_xmat[sid].reshape(3,3).T).magnitude())
  if stage=='approach':xy.append(np.linalg.norm(d.site_xpos[sid,:2]-target[:2]))
  if stage=='hold':held.append((mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid])[:,2].min()>.777875+.127+.005)
 vertices=mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid];inside=contains(vertices,m,d,'gray',left_half=True,check_height=True)
 item=dict(asset_id=r['asset_id'],attempt=r['attempt'],max_vertical_pose_error_deg=float(np.rad2deg(max(orientation))),max_approach_xy_error_m=float(max(xy)),suspended_hold_fraction=float(np.mean(held)),final_destination_containment=bool(inside),no_tool_attachment=all(int(m.eq_type[i])!=int(mujoco.mjtEq.mjEQ_WELD) for i in range(m.neq)),fixed_robot_body=all(m.joint(i).name=='tool_free' for i in range(m.njnt) if m.jnt_type[i]==mujoco.mjtJoint.mjJNT_FREE))
 item['passed']=bool(item['max_vertical_pose_error_deg']<=5.01 and item['max_approach_xy_error_m']<=.00801 and item['suspended_hold_fraction']>=.8 and inside and item['no_tool_attachment'] and item['fixed_robot_body']);audits.append(item);print(r['asset_id'],r['attempt'],item['passed'],flush=True)
(run/'saved_state_audit.json').write_text(json.dumps(audits,indent=2));assert all(r['passed'] for r in audits)
