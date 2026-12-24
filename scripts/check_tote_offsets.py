"""Bounded endpoint IK comparison, not an episode success-rate experiment."""
from pathlib import Path
import json
import numpy as np,mujoco
from ik import solve_pose
ROOT=Path(__file__).resolve().parents[1]
m=mujoco.MjModel.from_xml_path(str(ROOT/'scene/layout.xml'))
R=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
q=np.zeros(m.nq);q[7:]=.005
results=[]
for offset in [0.,-.04,-.08,-.12]:
 for color,sign in [('blue',1),('gray',-1)]:m.body_pos[m.body(color+'_tote').id,1]=sign*.3048+offset
 rows=[]
 for color,sign in [('blue',1),('gray',-1)]:
  y=offset+sign*(.3048-.145)
  for x in [.37,.43]:
   for z in [.82,.96]:
    sol=solve_pose(m,q,[x,y,z],R,attempts=3,seed=42)
    ok=sol['position_error']<.005 and sol['orientation_error']<.0873 and sol['penetration']<.001
    rows.append({'tote':color,'target':[x,y,z],'passed':bool(ok),**{k:float(sol[k]) for k in ['position_error','orientation_error','penetration','score']}})
 result={'offset_y_m':offset,'passed':sum(r['passed'] for r in rows),'tested':len(rows),'mean_score':float(np.mean([r['score'] for r in rows])),'targets':rows}
 results.append(result);print(json.dumps({k:v for k,v in result.items() if k!='targets'}),flush=True)
 out=ROOT/'outputs/layout_offset_checks';out.mkdir(exist_ok=True)
 (out/'results.json').write_text(json.dumps({'method':'endpoint IK only; fixed vertical gripper orientation; three deterministic starts per pose','results':results},indent=2))
best=min(results,key=lambda r:(-r['passed'],r['mean_score']))
print('SELECTED_OFFSET',best['offset_y_m'],flush=True)
