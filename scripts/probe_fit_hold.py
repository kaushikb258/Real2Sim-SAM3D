from generate_episodes import *
import sys
id=sys.argv[1];r,m,mesh=build(id);a=np.load(ROOT/'outputs'/f'fit_{id}.npz');rng=np.random.default_rng(12)
for k in range(60):
 q=a['qpos'].copy();p={'position':q[14:17],'quat':q[17:21],'grasp':a['grasp'],'R':a['R'],'site':a['site'],'thumb':1,'finger':1,'opening':1}
 # Start exactly at the fitted contact geometry for this grasp-only diagnostic.
 t=Trial.__new__(Trial);t.m=m;t.mesh=mesh;t.p=p;t.d=mujoco.MjData(m);t.tool=m.body('task_tool').id;t.site=m.site('right_grasp').id;m.site_pos[t.site]=p['site'];t.d.qpos[:]=q;mujoco.mj_forward(m,t.d)
 closed=q[7:14].copy();closed[1]+=rng.uniform(-.03,.02);closed[2]+=rng.uniform(-.25,.25);closed[3]+=rng.uniform(-.15,.15);closed[4]+=rng.uniform(-.25,.25);closed[5:7]=closed[3:5];closed=np.clip(closed,m.jnt_range[7:14,0]+.002,m.jnt_range[7:14,1]-.002)
 command=q[:14].copy();command[7:]=closed
 for i in range(400):t.d.ctrl[:]=command+t.d.qfrc_bias[:14]/m.actuator_gainprm[:,0];mujoco.mj_step(m,t.d)
 fingers,ext=t.contacts()
 if fingers<2:continue
 # Retract using physical arm actuation; do not set the tool pose.
 cmd2=command.copy();cmd2[0]-=.3
 for i in range(700):
  u=min(1,i/500);c=command*(1-u)+cmd2*u;t.d.ctrl[:]=c+t.d.qfrc_bias[:14]/m.actuator_gainprm[:,0];mujoco.mj_step(m,t.d)
 if t.d.xpos[t.tool,2]>.86:
  print('CANDIDATE',k,'height',t.d.xpos[t.tool,2],'closed',closed.tolist(),'contacts',t.contacts(),flush=True);np.savez(ROOT/'outputs'/f'hold_candidate_{id}.npz',qpos=q,closed_hand=closed);break
else:print('NO_HOLD',flush=True)
