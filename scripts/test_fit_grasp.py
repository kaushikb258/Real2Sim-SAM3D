from generate_episodes import *
import sys
id=sys.argv[1];root,m,mesh=build(id);a=np.load(ROOT/'outputs'/f'fit_{id}.npz');q=a['qpos'];closed=q[7:14].copy();closed[1]=max(-1.045,closed[1]-.025);closed[2]+=.12;closed[4]+=.12;closed[6]+=.12;opened=closed.copy();opened[2]-=.3;opened[4]-=.2;opened[6]-=.2
p={'position':q[14:17].copy(),'quat':q[17:21].copy(),'grasp':a['grasp'],'R':a['R'],'site':a['site'],'thumb':1.,'finger':1.,'opening':1.,'closed_hand':closed,'open_hand':opened}
t=Trial(m,mesh,p);res=t.execute();print(json.dumps(res),flush=True);print(json.dumps(t.stages),flush=True)
rows=t.records;np.savez_compressed(ROOT/'outputs'/f'fit_trial_{id}.npz',time=[r[0] for r in rows],qpos=[r[1] for r in rows],qvel=[r[2] for r in rows],actions=[r[3] for r in rows],tool_position=[r[4] for r in rows],actuator_controls=[r[5] for r in rows],stage=[r[6] for r in rows]);
