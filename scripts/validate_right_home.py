from pathlib import Path
import json,xml.etree.ElementTree as ET
import numpy as np,mujoco,trimesh
from benchmark_digit import Episode,ASSET
from digit_home_motion import collision
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_right_offset_home'
meta=json.loads((OUT/'candidates.json').read_text());candidate=next(r for r in meta['candidates'] if r.get('label')=='16cm');q=np.load(OUT/'home_16cm_qpos.npy');mesh=trimesh.load(ROOT/'assets'/ASSET/'reconstruction/mesh_metric.obj',force='mesh');reports=[]
for name,file in [('lean15',OUT/'scene.xml'),('upright',ROOT/'outputs/digit_refined_matched_replay/attempt_078/scene.xml')]:
 m=mujoco.MjModel.from_xml_path(str(file));e=Episode(m,mesh,ASSET,600,spawn_override={'position':q[13:16].tolist(),'quaternion_wxyz':q[16:20].tolist()});e.d.qpos[:]=q;e.command=q[:13].copy();mujoco.mj_forward(m,e.d);initial=e.d.site_xpos[e.site].copy();initialR=e.d.site_xmat[e.site].reshape(3,3).copy()
 assert not collision(e,e.d,.00005),name
 e.hold('home_validation',1.0)
 bad=collision(e,e.d,.0005);drift=float(np.linalg.norm(e.d.site_xpos[e.site]-initial));joint_error=float(np.max(np.abs(e.d.qpos[:7]-q[:7])))
 assert not bad and drift<.005 and joint_error<.03,(name,bad,drift,joint_error)
 reports.append({'scene':name,'collision_free':not bad,'hold_seconds':1,'tcp_drift_m':drift,'max_joint_error_rad':joint_error,'initial_tcp_world':initial.tolist(),'initial_tcp_rotation':initialR.tolist()})
 if name=='lean15':np.save(OUT/'home_16cm_settled_qpos.npy',e.d.qpos)
(OUT/'home_hold_validation.json').write_text(json.dumps(reports,indent=2))
p=ROOT/'scene/digit_v4/fixed_home.json';old=json.loads(p.read_text());(OUT/'previous_fixed_home.json').write_text(json.dumps(old,indent=2))
new={'arm_qpos':candidate['arm_qpos'],'tcp_position':reports[1]['initial_tcp_world'],'tcp_rotation':reports[1]['initial_tcp_rotation'],'note':'Fixed chest-height home shifted 16 cm toward robot right for chin-camera visibility. World TCP metadata refers to upright scene; joint home also validated at fixed 15-degree lean. Collision checked and held for 1 second in both scenes. Pickup success from this home not yet measured.','right_shift_m':.16,'validation':str(OUT/'home_hold_validation.json')}
p.write_text(json.dumps(new,indent=2));(OUT/'selected_home.json').write_text(json.dumps(new,indent=2));print(json.dumps(reports,indent=2))
