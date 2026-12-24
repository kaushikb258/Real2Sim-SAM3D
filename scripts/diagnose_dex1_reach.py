"""Separate bounded position/pose IK and collision diagnostics. Not episode validation."""
from pathlib import Path
import json
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from benchmark_dex1 import build, Episode
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/dex1_reach_diagnostic'
root,m,mesh=build('stanley_stht60083');d=mujoco.MjData(m)
trial=Episode(m,mesh,'stanley_stht60083',2026121900)
for _ in range(300):
 trial.d.ctrl[:]=trial.command+trial.d.qfrc_bias[:9]/m.actuator_gainprm[:,0];mujoco.mj_step(m,trial.d)
mujoco.mj_forward(m,trial.d)
d.qpos[:]=trial.d.qpos
site=m.site('right_grasp').id
lo=m.jnt_range[:7,0]+.002;hi=m.jnt_range[:7,1]-.002
rng=np.random.default_rng(271828)
starts=[np.clip(np.zeros(7),lo,hi)]+[rng.uniform(lo,hi) for _ in range(11)]
axis=trial.d.xmat[trial.tool].reshape(3,3)[:,0].copy();axis[2]=0;axis/=np.linalg.norm(axis)
x=np.array([0.,0.,-1.]);R=np.column_stack([x,np.cross(axis,x),axis])
g=trial.d.xpos[trial.tool]+trial.d.xmat[trial.tool].reshape(3,3)@(mesh.bounds.mean(axis=0));g[2]+=.001
high=g.copy();high[2]=max(trial.vertices()[:,2].max()+.10,.95)
targets=[('actual_source_pregrasp',high),('actual_source_grasp',g)]
for label,xy in [('blue_near',[.34,.05]),('blue_center',[.40,.13]),('gray_near',[.34,-.12]),('gray_center',[.40,-.20])]:
 for z in [.82,.95]:targets.append((label+('_low' if z<.9 else '_high'),np.r_[xy,z]))

def contacts():
 rows=[]
 for c in d.contact:
  if c.dist>=-.0005:continue
  a=int(m.geom_bodyid[c.geom1]);b=int(m.geom_bodyid[c.geom2])
  jp=np.zeros((3,m.nv));jq=np.zeros_like(jp)
  mujoco.mj_jac(m,d,jp,None,c.pos,a);mujoco.mj_jac(m,d,jq,None,c.pos,b)
  if np.linalg.norm((jp-jq)[:,:7])<1e-8:continue
  rows.append({'body1':m.body(a).name,'body2':m.body(b).name,'geom1':m.geom(c.geom1).name,'geom2':m.geom(c.geom2).name,'penetration_m':float(-c.dist)})
 return sorted(rows,key=lambda r:-r['penetration_m'])

def solve(target,rot=None):
 def fun(q):
  d.qpos[:7]=q;mujoco.mj_forward(m,d)
  ep=d.site_xpos[site]-target
  return ep if rot is None else np.r_[ep,.20*Rotation.from_matrix(rot@d.site_xmat[site].reshape(3,3).T).as_rotvec()]
 best=None
 for q in starts:
  sol=least_squares(fun,q,bounds=(lo,hi),max_nfev=160,ftol=1e-9,xtol=1e-9,gtol=1e-9)
  fun(sol.x);pe=float(np.linalg.norm(d.site_xpos[site]-target));re=0. if rot is None else float(Rotation.from_matrix(rot@d.site_xmat[site].reshape(3,3).T).magnitude())
  cs=contacts();pen=max([c['penetration_m'] for c in cs],default=0.)
  result={'position_error_m':pe,'angle_error_deg':float(np.degrees(re)),'pose_pass':bool(pe<.005 and re<np.deg2rad(5)),'max_penetration_m':pen,'contacts':cs[:6],'qpos':d.qpos.tolist(),'nearest_joint_limit_rad':float(np.min(np.minimum(sol.x-lo,hi-sol.x)))}
  score=pe+.2*re
  if best is None or score<best[0]:best=(score,result)
  if result['pose_pass'] and pen<.001:return result
 return best[1]

mujoco.mj_forward(m,d)
chain=[]
for name in ['right_shoulder_pitch_link','right_elbow_link','right_wrist_yaw_link']:
 chain.append({'name':name,'world_pos_at_initial':d.xpos[m.body(name).id].tolist(),'local_pos':m.body_pos[m.body(name).id].tolist()})
report={'method':'12 deterministic bounded least-squares starts; position only then full rotation-vector orientation; collision checks reported separately; no collision avoidance optimization','chain':chain,'tcp_wrist_local':m.site_pos[site].tolist(),'targets':[]}
for label,target in targets:
 row={'label':label,'target':target.tolist(),'position_only':solve(target)}
 row['vertical_pose']=solve(target,R)
 row['vertical_pose_flipped']=solve(target,R@np.diag([1.,-1.,-1.]))
 report['targets'].append(row)
 (out/'results.json').write_text(json.dumps(report,indent=2))
 print(label,[(k,round(row[k]['position_error_m'],4),round(row[k]['angle_error_deg'],2),round(row[k]['max_penetration_m'],4)) for k in ['position_only','vertical_pose','vertical_pose_flipped']],flush=True)
