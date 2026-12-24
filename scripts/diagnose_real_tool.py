"""Contact-only real reconstructed screwdriver grasp diagnostic, not a demo."""
from pathlib import Path
import sys,json,xml.etree.ElementTree as ET
import numpy as np,mujoco
from ik import solve_pose
ROOT=Path(__file__).resolve().parents[1]
r=ET.parse(ROOT/'scene/layout.xml').getroot();a=r.find('asset');w=r.find('worldbody')
dir=ROOT/'assets/stanley_stht60083/reconstruction'
default=ET.SubElement(r,'default');ET.SubElement(default,'geom',solref='.006 1',solimp='.95 .99 .001')
b=ET.SubElement(w,'body',name='task_tool',pos='.347 -.258 .814',quat='0 0 0 1');ET.SubElement(b,'freejoint',name='tool_free')
files=sorted((dir/'collision').glob('part_*.obj'))
for i,path in enumerate(files):
 name=f'tool_hull_{i}';ET.SubElement(a,'mesh',name=name,file=str(path));ET.SubElement(b,'geom',name=name,type='mesh',mesh=name,mass=str(.15/len(files)),rgba='0 0 0 0',friction='.8 .01 .001',condim='4')
ET.SubElement(a,'mesh',name='tool_visual',file=str(dir/'mesh_metric.obj'));ET.SubElement(b,'geom',name='tool_visual',type='mesh',mesh='tool_visual',contype='0',conaffinity='0',mass='0',rgba='.85 .65 .05 1')
path=ROOT/'scene/real_tool_diagnostic.xml';ET.ElementTree(r).write(path,encoding='unicode')
m=mujoco.MjModel.from_xml_path(str(path));d=mujoco.MjData(m)
a=np.deg2rad(52);R=np.array([[0,0,1],[-np.sin(a),np.cos(a),0],[-np.cos(a),-np.sin(a),0]],float);tool=m.body('task_tool').id
q=d.qpos.copy();q[7:14]=[0,0,0,0,0,0,0]
sol=solve_pose(m,q,[.30,-.258,.91],R,attempts=24);d.qpos[:]=sol['qpos'];mujoco.mj_forward(m,d)
print('initial',sol['position_error'],sol['orientation_error'],sol['penetration'],flush=True)
command=d.qpos[:14].copy();records=[];results=[];max_penetration=0.
# Local pose IK, with limit enforcement. Physical contacts are resolved by MuJoCo.
def pose(target):
 s=mujoco.MjData(m);s.qpos[:]=d.qpos
 site=m.site('right_grasp').id
 for _ in range(400):
  mujoco.mj_forward(m,s);rot=s.site_xmat[site].reshape(3,3);ep=np.asarray(target)-s.site_xpos[site];er=.5*sum(np.cross(rot[:,i],R[:,i]) for i in range(3))
  jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacSite(m,s,jp,jr,site);J=np.vstack([jp[:,:7],.25*jr[:,:7]]);e=np.r_[ep,.25*er]
  if np.linalg.norm(ep)<.0005 and np.linalg.norm(er)<.01:break
  delta=np.linalg.solve(J.T@J+np.eye(7)*.0001,J.T@e);s.qpos[:7]=np.clip(s.qpos[:7]+np.clip(delta,-.06,.06),m.jnt_range[:7,0]+.002,m.jnt_range[:7,1]-.002)
 return s.qpos[:14].copy(),float(np.linalg.norm(ep))
def run(name,target,thumb,finger,seconds):
 global command,max_penetration
 q,err=pose(target);q[7:]=[0,thumb,thumb,finger,finger,finger,finger];start=command.copy()
 for i in range(round(seconds/m.opt.timestep)):
  t=(i+1)/round(seconds/m.opt.timestep);u=t*t*(3-2*t);command=(1-u)*start+u*q
  d.ctrl[:]=command+d.qfrc_bias[:14]/m.actuator_gainprm[:,0];mujoco.mj_step(m,d)
  max_penetration=max(max_penetration,max((-float(c.dist) for c in d.contact),default=0.))
  if i%10==0:records.append((d.time,d.qpos.copy(),d.qvel.copy(),command.copy(),d.xpos[tool].copy(),d.ctrl.copy()))
 result={'stage':name,'ik_position_error':err,'tool_position':d.xpos[tool].tolist(),'grasp_position':d.site_xpos[m.site('right_grasp').id].tolist(),'contacts':[(m.geom(c.geom1).name,m.geom(c.geom2).name,float(c.dist)) for c in d.contact if tool in [m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]]]};results.append(result);print(json.dumps(result),flush=True)
run('settle',[.30,-.258,.91],0,0,.6)
run('approach',[.30,-.258,.813],0,0,2)
run('close',[.30,-.258,.813],-.85,.85,1)
run('lift',[.30,-.258,.94],-.85,.85,2)
run('hold',[.30,-.258,.94],-.85,.85,1)
run('transfer',[.30,.12,.94],-.85,.85,3)
run('lower',[.30,.12,.84],-.85,.85,2)
run('release',[.30,.12,.84],0,0,1)
run('settle_destination',[.30,.12,.96],0,0,2)
run('final_settle',[.30,.12,.96],0,0,3)
out=ROOT/'outputs/real_tool_diagnostic';out.mkdir(exist_ok=True)
np.savez_compressed(out/'trajectory.npz',time=[v[0] for v in records],qpos=[v[1] for v in records],qvel=[v[2] for v in records],actions=[v[3] for v in records],tool_position=[v[4] for v in records],actuator_controls=[v[5] for v in records])
(out/'report.json').write_text(json.dumps({'accepted':False,'max_penetration_m':max_penetration,'initial_ik_position_error_m':sol['position_error'],'initial_ik_orientation_error_rad':sol['orientation_error'],'purpose':'diagnostic only; no successful transfer validated','stages':results},indent=2))
print('SAVED_DIAGNOSTIC',flush=True)
