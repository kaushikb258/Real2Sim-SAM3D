"""Optimize contact geometry for a floor-level grasp, then test dynamically."""
from generate_episodes import *
from scipy.optimize import least_squares
import sys
id=sys.argv[1];root,m,mesh=build(id);rng=np.random.default_rng(5);p=None
while p is None:p=proposal(id,mesh,rng,0)
p['position'][0]+=.28-p['grasp'][0];p['grasp'][0]=.28;p['site']=np.array([.15,.05,0]);ang=np.deg2rad(25);p['R']=np.array([[0,0,1],[-np.sin(ang),np.cos(ang),0],[-np.cos(ang),-np.sin(ang),0]])
t=Trial(m,mesh,p);high=p['grasp'].copy();high[2]=.91;t.run('settle',high,0,0,.6)
d=mujoco.MjData(m);d.qpos[:]=t.d.qpos
q,err=t.pose(p['grasp']);q[7:]=[0,-.95,-.5,.5,1.2,.5,1.2];initial=q.copy();d.qpos[:14]=q;mujoco.mj_forward(m,d)
tools=[g for g in range(m.ngeom) if m.geom_bodyid[g]==t.tool and m.geom_contype[g]]
digits=[[g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name==n and m.geom_contype[g]] for n in ['right_hand_thumb_2_link','right_hand_middle_1_link','right_hand_index_1_link']]
robot=[b for b in range(m.nbody) if m.body(b).name.startswith('right_')]
count=0
def fun(q):
 global count
 d.qpos[:14]=q;mujoco.mj_forward(m,d);res=[];normals=[]
 for gs in digits:
  best=(1e3,None)
  for g in gs:
   for h in tools:
    ft=np.zeros(6);dist=mujoco.mj_geomDistance(m,d,g,h,.1,ft)
    if dist<best[0]:best=(dist,ft.copy())
  dist,ft=best;res.append((dist-.0002)*10)
  v=ft[3:]-ft[:3];normals.append(v/max(np.linalg.norm(v),1e-6))
 res.extend(.01*(normals[0]+(normals[1]+normals[2])/2))
 penetration=np.zeros(m.ngeom)
 for c in d.contact:
  if c.dist>=0:continue
  bs=[m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]]
  if t.tool in bs:continue
  if any(b in robot for b in bs):penetration[c.geom1]=max(penetration[c.geom1],-c.dist)
 res.extend(penetration*20)
 res.extend((d.site_xpos[t.site]-p['grasp'])*.15)
 res.extend((q[:7]-initial[:7])*.0005)
 count+=1
 return np.array(res)
lo=m.jnt_range[:14,0]+.001;hi=m.jnt_range[:14,1]-.001;q=np.clip(q,lo,hi)
sol=least_squares(fun,q,bounds=(lo,hi),max_nfev=150,diff_step=1e-4,verbose=0,ftol=1e-8)
print('FIT',sol.cost,sol.nfev,sol.x,flush=True)
d.qpos[:14]=sol.x;mujoco.mj_forward(m,d)
print('targetsite',p['grasp'],'actualsite',d.site_xpos[t.site],'contacts',[(m.body(m.geom_bodyid[c.geom1]).name,m.body(m.geom_bodyid[c.geom2]).name,c.dist) for c in d.contact if c.dist<.001],flush=True)
np.savez(ROOT/'outputs'/f'fit_{id}.npz',qpos=d.qpos.copy(),grasp=d.site_xpos[t.site].copy(),R=d.site_xmat[t.site].reshape(3,3).copy(),site=p['site'])
