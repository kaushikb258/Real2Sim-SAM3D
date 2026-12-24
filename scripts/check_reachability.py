"""IK feasibility probe, not a collision-free trajectory or demonstration."""
import mujoco
import numpy as np
import json
from pathlib import Path
m=mujoco.MjModel.from_xml_path('scene/layout.xml');d=mujoco.MjData(m)
arm=np.array([j for j in range(m.njnt) if 'hand' not in m.joint(j).name])
qi=m.jnt_qposadr[arm];vi=m.jnt_dofadr[arm];limits=m.jnt_range[arm]
site=m.site('right_grasp').id
Rgoal=np.array([[0,0,1],[-1,0,0],[0,-1,0]],float)
rng=np.random.default_rng(42)
def solve(target):
    best=None
    for attempt in range(12):
        d.qpos[:]=0
        for j in range(m.njnt):
            name=m.joint(j).name
            if 'hand' in name and 'thumb_0' not in name:d.qpos[m.jnt_qposadr[j]]=-.55 if 'thumb' in name else .55
        d.qpos[qi]=rng.uniform(limits[:,0]*.4,limits[:,1]*.4)
        for step in range(220):
            mujoco.mj_forward(m,d)
            R=d.site_xmat[site].reshape(3,3)
            ep=np.array(target)-d.site_xpos[site]
            er=sum(np.cross(R[:,k],Rgoal[:,k]) for k in range(3))*.5
            err=np.r_[ep,er*.3]
            jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacSite(m,d,jp,jr,site)
            J=np.vstack((jp[:,vi],jr[:,vi]*.3))
            delta=J.T@np.linalg.solve(J@J.T+np.eye(6)*.001,err)
            d.qpos[qi]=np.clip(d.qpos[qi]+np.clip(delta,-.12,.12),limits[:,0]+.001,limits[:,1]-.001)
            angle=np.arccos(np.clip((np.trace(Rgoal@R.T)-1)/2,-1,1))
            if np.linalg.norm(ep)<.003 and angle<.05:break
        mujoco.mj_forward(m,d)
        error=float(np.linalg.norm(np.array(target)-d.site_xpos[site]));angle=float(np.arccos(np.clip((np.trace(Rgoal@d.site_xmat[site].reshape(3,3).T)-1)/2,-1,1)))
        record={'target':target,'position_error_m':error,'orientation_error_rad':angle,'qpos':d.qpos.tolist()}
        if best is None or error+angle*.1<best['position_error_m']+best['orientation_error_rad']*.1:best=record
        if error<.003 and angle<.05:return best
    return best
records=[solve(p) for p in [[.25,-.28,.83],[.25,-.28,.93],[.25,.10,.93],[.25,.10,.95]]]
Path('outputs/setup/reachability.json').write_text(json.dumps(records,indent=2))
for r in records:print(r['target'],'position error',round(r['position_error_m'],4),'angle error',round(r['orientation_error_rad'],3))
