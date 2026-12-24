"""Audit accepted proposals against the recorded non-dexterity sampling policy."""
from pathlib import Path
import argparse,json,numpy as np,trimesh
from scipy.spatial.transform import Rotation
from tote_layout import source_xy_bounds
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--run',default='digit_screwdriver_reach_margin_200');a=p.parse_args();out=ROOT/'outputs'/a.run
rows=json.loads((out/'schedule.json').read_text());assert len(rows)==200;mesh=trimesh.load(ROOT/'assets/stanley_stht60039/reconstruction/mesh_metric.glb',force='mesh');lo,hi=source_xy_bounds(.03);counts=np.bincount([r['yaw_bin'] for r in rows],minlength=12);assert all(16<=n<=17 for n in counts);audit=[]
for r in rows:
 s=r['pickup_workspace'];p=s['policy'];assert p['dexterity_constraints_enforced'] is False;assert p['max_extension_ratio']==.9 and p['source_clearance_m']==.03;assert s['green'] and s['max_extension_ratio']<=.9
 assert r['yaw_bin']*30<=r['yaw_deg']<(r['yaw_bin']+1)*30
 q=np.array(r['quaternion_wxyz']);v=Rotation.from_quat(q[[1,2,3,0]]).apply(mesh.vertices)+r['position'];assert np.all(v[:,:2].min(0)>=lo-1e-10) and np.all(v[:,:2].max(0)<=hi+1e-10)
 audit.append(dict(attempt=r['attempt'],passed=True,planned_max_extension=s['max_extension_ratio'],proposal_draws=s['proposal_draws'],diagnostic_joint_margin_rad=s['min_joint_margin_rad'],diagnostic_sigma=s['min_sigma']))
result=dict(passed=True,episodes=200,yaw_bin_counts=counts.tolist(),dexterity_constraints_enforced=False,minimum_planned_joint_margin_rad=min(r['diagnostic_joint_margin_rad'] for r in audit),minimum_planned_sigma=min(r['diagnostic_sigma'] for r in audit),maximum_planned_extension=max(r['planned_max_extension'] for r in audit),attempts=audit)
(out/'sampling_policy_audit.json').write_text(json.dumps(result,indent=2));print('All 200 accepted spawns pass sampling policy; every yaw bin represented; dexterity disabled.')
