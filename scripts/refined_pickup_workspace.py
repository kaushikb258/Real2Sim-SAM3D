"""Higher-budget full pickup-path feasibility, without premature branch selection."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from collections import Counter
from benchmark_digit import grasp_local,Reject
from pickup_workspace import posture,MAX_EXTENSION
from tote_layout import source_xy_bounds
from digit_home_motion import plan

def screen_refined(e,starts=24,iterations=300,path_step=.01):
 e.ik_max_iterations=iterations;e.hold('home_settle',.6)
 lo,hi=source_xy_bounds(.03);v=e.vertices()
 if np.any(v[:,:2].min(0)<lo) or np.any(v[:,:2].max(0)>hi):return dict(green=False,reason='settled_boundary_clearance')
 g=e.d.xpos[e.tool]+e.d.xmat[e.tool].reshape(3,3)@grasp_local(e.aid,e.mesh);g[2]=max(g[2]+.001,e.table_top+.015875+.011)
 high=g.copy();high[2]=max(v[:,2].max()+.10,.95+e.height_shift);lift=g.copy();lift[2]=1.04+e.height_shift;e.planned_grasp=g.copy()
 long=e.d.xmat[e.tool].reshape(3,3)[:,0].copy();long[2]=0;long/=np.linalg.norm(long)
 points=np.concatenate([np.linspace(high,g,int(np.ceil(np.linalg.norm(high-g)/path_step))+1),np.linspace(g,lift,int(np.ceil(np.linalg.norm(lift-g)/path_step))+1)[1:]])
 rng=np.random.default_rng(e.seed);initials=[e.command.copy()]
 for _ in range(starts-1):
  q=e.command.copy();q[:7]=rng.uniform(-2.6,2.6,7);initials.append(q)
 reasons=Counter();n=0;d=mujoco.MjData(e.m);d.qpos[:]=e.d.qpos
 # Interleave both equivalent vertical orientations, each with all starting configurations.
 for initial in initials:
  for sign in [1,-1]:
   n+=1;x=np.array([0.,0.,-1.]);z=long*sign;e.R=np.column_stack([x,np.cross(z,x),z])
   try:q=e.ik(high,initial)
   except Reject:reasons['endpoint_ik']+=1;continue
   qi=q.copy();metrics=[];failure=None
   for pt in points:
    try:qi=e.ik(pt,qi)
    except Reject:failure='pickup_path_ik';break
    d.qpos[:13]=qi;mujoco.mj_forward(e.m,d)
    if any(c.dist<-.00005 for c in d.contact if e.tool not in (e.m.geom_bodyid[c.geom1],e.m.geom_bodyid[c.geom2])):failure='pickup_path_collision';break
    metric=posture(e.m,d,e.site);metrics.append(metric)
    if metric['extension_ratio']>MAX_EXTENSION:failure='near_extension';break
   if failure:reasons[failure]+=1;continue
   sol=dict(qpos=np.r_[q,e.d.qpos[13:]],position_error=0.,orientation_error=0.,penetration=0.,score=0.)
   try:plan(e,sol['qpos'])
   except Reject:reasons['home_path_not_found']+=1;continue
   return dict(green=True,reason='screen_pass',grasp_xy=g[:2].tolist(),candidates_evaluated=n,rejected_candidates=dict(reasons),max_extension_ratio=max(t['extension_ratio'] for t in metrics),min_joint_margin_rad=min(t['joint_margin_rad'] for t in metrics),min_sigma=min(t['sigma_min'] for t in metrics),pregrasp_qpos=sol['qpos'].tolist(),rotation=e.R.tolist(),grasp_world=g.tolist(),high=high.tolist(),seed=e.seed)
 return dict(green=False,reason='all_candidates_rejected',grasp_xy=g[:2].tolist(),candidates_evaluated=n,rejected_candidates=dict(reasons))
