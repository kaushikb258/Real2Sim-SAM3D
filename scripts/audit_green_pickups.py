"""Independent saved trajectory validation of the green-zone pilot."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,numpy as np,mujoco,xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
import benchmark_digit as b
from pickup_workspace import posture
from tote_layout import contains
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_green_zones';root,m,mesh=b.build(b.ASSET);ET.ElementTree(root).write(OUT/'validation_scene.xml',encoding='unicode');audits=[]
for folder in sorted((OUT/'validation').iterdir()):
 r=json.loads((folder/'result.json').read_text());t=np.load(folder/'trajectory.npz');d=mujoco.MjData(m);bid=m.body('task_tool').id;site=m.site('right_grasp').id;rot=np.array(r['rotation']);target=np.array(r['grasp_world']);errors=[];xy=[];held=[];metrics=[]
 for i,(q,stage) in enumerate(zip(t['qpos'],t['stage'])):
  d.qpos[:]=q;mujoco.mj_forward(m,d)
  if stage in ['approach','lift','lower']:errors.append(Rotation.from_matrix(rot@d.site_xmat[site].reshape(3,3).T).magnitude())
  if stage=='approach':xy.append(np.linalg.norm(d.site_xpos[site,:2]-target[:2]))
  if stage in ['approach','lift']:metrics.append(posture(m,d,site))
  if stage=='hold':held.append((mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid])[:,2].min()>.777875+.127+.005)
 vertices=mesh.vertices@d.xmat[bid].reshape(3,3).T+d.xpos[bid]
 item=dict(folder=folder.name,max_vertical_error_deg=float(np.rad2deg(max(errors))),max_descent_xy_error_m=float(max(xy)),suspended_fraction=float(np.mean(held)),contained=contains(vertices,m,d,'gray',left_half=True,check_height=True),fixed_home=bool(np.allclose(t['qpos'][0,:7],r['home_arm_qpos'],atol=1e-12)),max_extension_ratio=max(x['extension_ratio'] for x in metrics),min_joint_margin_rad=min(x['joint_margin_rad'] for x in metrics),min_sigma=min(x['sigma_min'] for x in metrics),handle_contact_range=r['handle_contact_x_range_m'])
 item['passed']=bool(item['max_vertical_error_deg']<=5.01 and item['max_descent_xy_error_m']<=.00801 and item['suspended_fraction']>=.8 and item['contained'] and item['fixed_home'] and r['handle_grasp_established'] and r['home_to_pregrasp_executed'] and not r['artificial_attachment'])
 audits.append(item)
(OUT/'validation_audit.json').write_text(json.dumps(audits,indent=2));assert all(x['passed'] for x in audits)
print('Audited',len(audits),'all passed. Actual maximum pickup extension:',max(x['max_extension_ratio'] for x in audits))
