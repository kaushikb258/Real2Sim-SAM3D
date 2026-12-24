"""Physics diagnostic using an explicitly synthetic capsule tool, not training data."""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco,numpy as np,json
from ik import solve_pose
root=ET.parse('scene/layout.xml').getroot();w=root.find('worldbody')
b=ET.SubElement(w,'body',name='debug_tool',pos='.25 -.28 .82')
ET.SubElement(b,'freejoint',name='debug_tool_free')
ET.SubElement(b,'geom',name='debug_handle',type='capsule',fromto='-.05 0 0 .035 0 0',size='.016',mass='.12',rgba='.9 .65 .05 1',friction='.8 .01 .001',condim='4')
ET.SubElement(b,'geom',name='debug_shaft',type='capsule',fromto='.035 0 0 .13 0 0',size='.004',mass='.03',rgba='.7 .7 .7 1',friction='.5 .01 .001')
ET.ElementTree(root).write('scene/grasp_debug.xml',encoding='unicode')
m=mujoco.MjModel.from_xml_path('scene/grasp_debug.xml');d=mujoco.MjData(m)
arm=np.array([j for j in range(m.njnt) if m.joint(j).name.startswith('right_') and 'hand' not in m.joint(j).name]);qa=m.jnt_qposadr[arm];va=m.jnt_dofadr[arm];lim=m.jnt_range[arm]
site=m.site('right_grasp').id;tool=m.body('debug_tool').id
Rgoal=np.array([[0,0,1],[-1,0,0],[0,-1,0]],float)
def sethand(q,f):
 for j in range(m.njnt):
  name=m.joint(j).name
  if 'right_hand' in name:q[m.jnt_qposadr[j]]=0 if 'thumb_0' in name else (-.4 if 'thumb_1' in name else (-.8 if 'thumb_2' in name else f))
def ik(q,target,weight=.3):
 scratch=mujoco.MjData(m);scratch.qpos[:]=q
 for _ in range(250):
  mujoco.mj_forward(m,scratch);R=scratch.site_xmat[site].reshape(3,3)
  ep=np.array(target)-scratch.site_xpos[site];er=sum(np.cross(R[:,i],Rgoal[:,i]) for i in range(3))*.5
  jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacSite(m,scratch,jp,jr,site)
  J=np.vstack([jp[:,va],jr[:,va]*weight]);e=np.r_[ep,er*weight]
  dq=J.T@np.linalg.solve(J@J.T+np.eye(6)*.0001,e)
  scratch.qpos[qa]=np.clip(scratch.qpos[qa]+np.clip(dq,-.08,.08),lim[:,0]+.001,lim[:,1]-.001)
  if np.linalg.norm(ep)<.001 and (weight<.1 or np.linalg.norm(er)<.03):break
 return scratch.qpos.copy(),float(np.linalg.norm(ep))
# Use the previously solved source pose only as an initialization.
initial=solve_pose(m,d.qpos,[.25,-.28,.84],Rgoal,attempts=24)['qpos'][:14]
d.qpos[:14]=initial;sethand(d.qpos,.4);d.ctrl[:]=d.qpos[:14]
# Begin above the tote and approach under position control.
mujoco.mj_forward(m,d)
records=[]
def move(target,f,duration,weight=.03):
 q,e=ik(d.qpos,target,weight);sethand(q,f);start=d.ctrl.copy()
 for n in range(int(duration/m.opt.timestep)):
  t=min(1,(n+1)/(duration/m.opt.timestep));a=t*t*(3-2*t);d.ctrl[:]=(1-a)*start+a*q[:14]+d.qfrc_bias[:14]/m.actuator_gainprm[:,0];mujoco.mj_step(m,d)
  if n%25==0:records.append((float(d.time),d.qpos.copy(),d.xpos[tool].copy()))
 return e
hold=d.qpos[:14].copy()
for _ in range(300):
 d.ctrl[:]=hold+d.qfrc_bias[:14]/m.actuator_gainprm[:,0];mujoco.mj_step(m,d)
print('settled tool',d.xpos[tool],flush=True)
print('approach error',move([.25,-.28,.82],.55,2,.3),flush=True)
print('close error',move([.25,-.28,.82],.85,1,.3),flush=True)
print('lift error',move([.25,-.28,.96],.85,2,.01),flush=True)
print('tool after lift',d.xpos[tool],flush=True)
np.savez_compressed('outputs/setup/grasp_diagnostic.npz',time=np.array([r[0] for r in records]),qpos=np.array([r[1] for r in records]),tool_position=np.array([r[2] for r in records]))
print('Diagnostic only: no success label or training data generated.',flush=True)
