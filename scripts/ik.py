"""Damped Jacobian IK with contact-penetration penalties and joint limits.
Endpoint feasibility only: every interpolated motion still needs checking.
"""
import numpy as np
import mujoco

def solve_pose(model, initial_qpos, target, rotation, site_name='right_grasp', attempts=24, seed=42):
    d=mujoco.MjData(model);rng=np.random.default_rng(seed)
    joints=np.array([j for j in range(model.njnt) if model.joint(j).name.startswith('right_') and 'hand' not in model.joint(j).name and 'dex1' not in model.joint(j).name])
    qi=model.jnt_qposadr[joints];vi=model.jnt_dofadr[joints];bounds=model.jnt_range[joints]
    site=model.site(site_name).id
    best=None
    for attempt in range(attempts):
        d.qpos[:]=initial_qpos
        if attempt:d.qpos[qi]=rng.uniform(bounds[:,0],bounds[:,1])
        for step in range(300):
            mujoco.mj_forward(model,d)
            R=d.site_xmat[site].reshape(3,3);ep=np.asarray(target)-d.site_xpos[site]
            er=.5*sum(np.cross(R[:,k],rotation[:,k]) for k in range(3))
            jp=np.zeros((3,model.nv));jr=np.zeros_like(jp);mujoco.mj_jacSite(model,d,jp,jr,site)
            rows=[jp[:,vi],.25*jr[:,vi]];errors=[ep,.25*er];penetration=0.
            for c in d.contact:
                b1=model.geom_bodyid[c.geom1];b2=model.geom_bodyid[c.geom2]
                if c.dist>=-.0005:continue
                j1=np.zeros((3,model.nv));j2=np.zeros_like(j1)
                mujoco.mj_jac(model,d,j1,None,c.pos,b1);mujoco.mj_jac(model,d,j2,None,c.pos,b2)
                grad=c.frame[:3]@(j2[:,vi]-j1[:,vi])
                if np.linalg.norm(grad)<1e-7:continue
                penetration=max(penetration,-float(c.dist))
                rows.append(3*grad[None]);errors.append(np.array([3*(.001-c.dist)]))
            J=np.vstack(rows);e=np.concatenate(errors)
            dq=np.linalg.solve(J.T@J+np.eye(len(vi))*.0005,J.T@e)
            angle=float(np.arccos(np.clip((np.trace(rotation@R.T)-1)/2,-1,1)))
            score=float(np.linalg.norm(ep)+.1*angle+penetration*10)
            if best is None or score<best['score']:
                best={'qpos':d.qpos.copy(),'position_error':float(np.linalg.norm(ep)),'orientation_error':angle,'penetration':penetration,'score':score}
            if np.linalg.norm(ep)<.002 and angle<.035 and penetration<.001:return best
            d.qpos[qi]=np.clip(d.qpos[qi]+np.clip(dq,-.08,.08),bounds[:,0]+.002,bounds[:,1]-.002)
    return best
