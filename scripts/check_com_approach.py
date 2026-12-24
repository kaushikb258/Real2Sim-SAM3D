"""Bounded diagnostics for the new planner; never overwrite accepted episodes."""
import json
from pathlib import Path
import numpy as np
import mujoco
import generate_episodes as G
from com_approach import CenterOfMassTrial

out=G.ROOT/'outputs/com_approach_checks';out.mkdir(exist_ok=True)
reports=[]
for aid in ['stanley_stht60083', 'stanley_stht84401']:
 root,m,mesh=G.build(aid)
 saved=G.OUT/aid/'success.json'
 if saved.exists():
  old=json.loads(saved.read_text())
  saved_model=mujoco.MjModel.from_xml_path(str(saved.parent/'scene.xml'))
  saved_data=mujoco.MjData(saved_model)
  track=np.load(saved.parent/'trajectory.npz')
  frame=int(np.where(track['stage']=='close')[0][-1])
  saved_data.qpos[:]=track['qpos'][frame];mujoco.mj_forward(saved_model,saved_data)
  site=saved_model.site('right_grasp').id
  p={'position':np.array(old['spawn_position']), 'quat':np.array(old['spawn_quaternion']),
     'grasp':np.array(old['grasp_target']), 'R':saved_data.site_xmat[site].reshape(3,3).copy(),
     'site':saved_model.site_pos[site].copy(), 'thumb':old['thumb'],'finger':old['finger'],
     'opening':old.get('opening',.65)}
 else:
  from slip_episodes import propose
  p=propose(aid,mesh,np.random.default_rng(20270502),0)
 if aid=='stanley_stht84401':
  p['local_grasp']=G.handle(aid,mesh);p['grasp_mode']='single_handle'
  p['quat']=np.array([1.,0.,0.,0.]);p['position']=np.array([.325,-.28,G.BASE-mesh.bounds[0,2]+.0015])
  a=np.deg2rad(52.);p['R']=np.array([[0,0,1],[-np.sin(a),np.cos(a),0],[-np.cos(a),-np.sin(a),0]])
 if aid=='stanley_stht60083':p['position'][:2]=[.31,-.275]
 trial=CenterOfMassTrial(m,mesh,p)
 result=trial.execute()
 result.update(asset_id=aid, stages=trial.stages)
 reports.append(result)
 trace=np.asarray(trial.approach_trace)
 np.savez_compressed(out/(aid+'.npz'),approach_trace=trace,
                     trace_columns=['time','target_x','target_y','target_z','actual_x','actual_y','actual_z','speed','clearance','xy_error','com_drift'],
                     time=[r[0] for r in trial.records],qpos=[r[1] for r in trial.records],
                     stage=[r[6] for r in trial.records])
 (out/'results.json').write_text(json.dumps(reports,indent=2))
 print(json.dumps(result),flush=True)
