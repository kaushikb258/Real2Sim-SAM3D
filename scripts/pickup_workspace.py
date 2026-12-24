"""Simulation-only pickup screening; thresholds are planning heuristics, not specs."""
import numpy as np
import mujoco
from screwdriver_grasp import SOURCE_CLEARANCE_M
from tote_layout import source_xy_bounds
MAX_EXTENSION=.90
POLICY=dict(max_extension_ratio=MAX_EXTENSION,dexterity_constraints_enforced=False,joint_margin_and_jacobian='diagnostic_only',jacobian_length_scale_m=.5,source_clearance_m=SOURCE_CLEARANCE_M)
def posture(m,d,site):
 s=d.xpos[m.body('right_arm_shoulder_yaw').id];e=d.xpos[m.body('right_arm_elbow').id];w=d.xpos[m.body('right_arm_wrist_pitch').id]
 extension=np.linalg.norm(w-s)/(np.linalg.norm(e-s)+np.linalg.norm(w-e))
 margin=np.min(np.minimum(d.qpos[:7]-m.jnt_range[:7,0],m.jnt_range[:7,1]-d.qpos[:7]))
 jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacSite(m,d,jp,jr,site)
 sigma=np.linalg.svd(np.vstack([jp[:,:7]/.5,jr[:,:7]]),compute_uv=False)[-1]
 return dict(extension_ratio=float(extension),joint_margin_rad=float(margin),sigma_min=float(sigma))
def screen(e,check_home=True):
 """Check a settled spawn and the existing planner's selected vertical solution."""
 from benchmark_digit import grasp_local,Reject
 from digit_home_motion import plan
 e.hold('home_settle',.6)
 lo,hi=source_xy_bounds(SOURCE_CLEARANCE_M);v=e.vertices()
 if np.any(v[:,:2].min(0)<lo) or np.any(v[:,:2].max(0)>hi):return dict(green=False,reason='settled_boundary_clearance')
 g=e.d.xpos[e.tool]+e.d.xmat[e.tool].reshape(3,3)@grasp_local(e.aid,e.mesh);g[2]=max(g[2]+.001,e.table_top+.015875+.011)
 high=g.copy();high[2]=max(v[:,2].max()+.10,.95+e.height_shift);e.planned_grasp=g.copy()
 long=e.d.xmat[e.tool].reshape(3,3)[:,0].copy();long[2]=0;long/=np.linalg.norm(long);candidates=[]
 for sign in [1,-1]:
  x=np.array([0.,0.,-1.]);z=long*sign;rot=np.column_stack([x,np.cross(z,x),z]);sol=e.pregrasp(high,rot);candidates.append((sol,rot))
 sol,e.R=min(candidates,key=lambda x:x[0]['score'])
 result=dict(green=False,grasp_xy=g[:2].tolist())
 if sol['position_error']>.005 or sol['orientation_error']>.0873 or sol['penetration']>.001:return dict(result,reason='vertical_plan_or_collision')
 d=mujoco.MjData(e.m);d.qpos[:]=e.d.qpos;qi=sol['qpos'][:13].copy();metrics=[]
 lift=g.copy();lift[2]=1.04+e.height_shift
 # <= 1 cm Cartesian spacing, descent then reverse-direction lift to hold height.
 points=np.concatenate([np.linspace(high,g,int(np.ceil(np.linalg.norm(high-g)/.01))+1),np.linspace(g,lift,int(np.ceil(np.linalg.norm(lift-g)/.01))+1)[1:]])
 for pt in points:
  try:qi=e.ik(pt,qi)
  except Reject:return dict(result,reason='pickup_path_ik')
  d.qpos[:13]=qi;mujoco.mj_forward(e.m,d)
  # Tool contacts excluded here: grip physics is evaluated in actual rollouts.
  if any(c.dist<-.00005 for c in d.contact if e.tool not in (e.m.geom_bodyid[c.geom1],e.m.geom_bodyid[c.geom2])):return dict(result,reason='pickup_path_collision')
  metrics.append(posture(e.m,d,e.site))
 result.update(max_extension_ratio=max(x['extension_ratio'] for x in metrics),min_joint_margin_rad=min(x['joint_margin_rad'] for x in metrics),min_sigma=min(x['sigma_min'] for x in metrics))
 if result['max_extension_ratio']>MAX_EXTENSION:return dict(result,reason='near_extension')
 # Joint margin and Jacobian values are recorded only; neither rejects a spawn.
 if check_home:
  try:plan(e,sol['qpos'])
  except Reject:return dict(result,reason='home_path_not_found')
 return dict(result,green=True,reason='screen_pass')
def sample_green(model,mesh,aid,seed,proposal,max_draws=200):
 from benchmark_digit import Episode
 from collections import Counter
 rejected=Counter()
 for draw in range(max_draws):
  draw_seed=seed+draw*100003
  candidate=dict(proposal(draw_seed));candidate.setdefault('planner_seed',draw_seed)
  # Persist the varied planner seed so physical execution reproduces screening.
  e=Episode(model,mesh,aid,seed,spawn_override=candidate);check=screen(e)
  if check['green']:
   candidate=dict(candidate);candidate['pickup_workspace']=dict(check,policy=POLICY,proposal_draws=draw+1,rejected_proposals=dict(rejected));return candidate
  rejected[check['reason']]+=1
 raise ValueError(f'No green pickup found in {max_draws} proposals: {dict(rejected)}')
