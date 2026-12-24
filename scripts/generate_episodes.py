"""Generate one verified contact-based transfer per asset, retrying random poses.
Failed attempts retain audit metadata only; accepted motions are rendered later.
"""
from pathlib import Path
import argparse,json,math,xml.etree.ElementTree as ET
import numpy as np,trimesh,mujoco
from ik import solve_pose
from tote_layout import source_xy_bounds, contains, TOTE_CENTERS, sample_reference_xy
ROOT=Path(__file__).resolve().parents[1]
BASE=.777875+.015875
MASS={'dewalt_dwht82821':.45,'klein_11046':.15,'milwaukee_48_22_6500':.4,'milwaukee_48_22_7406':.17,'milwaukee_48_22_7410':.55,'precision_twist_5999406':.012,'stanley_90_947':.17,'stanley_stht60039':.07,'stanley_stht60083':.15,'stanley_stht84401':.16}
CAT=json.loads((ROOT/'assets/catalog.json').read_text())['assets']
MASS_SOURCE={aid:'provisional estimate' for aid in MASS}
for entry in CAT:
 manifest=json.loads((ROOT/'assets'/entry['manifest']).read_text())
 if manifest.get('mass_kg') is not None:
  MASS[entry['id']]=float(manifest['mass_kg']);MASS_SOURCE[entry['id']]=manifest.get('mass_source','asset manifest')
OUT=ROOT/'outputs/episodes_10';OUT.mkdir(exist_ok=True)

def build(aid):
 r=ET.parse(ROOT/'scene/layout.xml').getroot()
 if r.find(".//joint[@name='right_dex1_finger_joint_1']") is not None:raise RuntimeError('Legacy Dex3 episode generator cannot control Dex1. Adapt the controller before generating new episodes.')
 a=r.find('asset');w=r.find('worldbody')
 default=ET.SubElement(r,'default');ET.SubElement(default,'geom',solref='.006 1',solimp='.95 .99 .001')
 camera=ET.fromstring(ET.tostring(w.find("camera[@name='overview']")));camera.set('name','room_side');w.append(camera)
 directory=ROOT/'assets'/aid/'reconstruction'
 b=ET.SubElement(w,'body',name='task_tool',pos='.35 -.28 .83');ET.SubElement(b,'freejoint',name='tool_free')
 files=sorted((directory/'collision').glob('part_*.obj'))
 for i,path in enumerate(files):
  name=f'tool_hull_{i}';ET.SubElement(a,'mesh',name=name,file=str(path));ET.SubElement(b,'geom',name=name,type='mesh',mesh=name,mass=str(MASS[aid]/len(files)),rgba='0 0 0 0',friction='.8 .01 .001',condim='4')
 ET.SubElement(a,'mesh',name='tool_visual',file=str(directory/'mesh_metric.obj'));ET.SubElement(b,'geom',name='tool_visual',type='mesh',mesh='tool_visual',contype='0',conaffinity='0',mass='0',rgba='.7 .6 .15 1')
 if aid=='precision_twist_5999406':
  for o in r.findall('option'):o.set('timestep','.001')
  for actuator in r.find('actuator'):
   if actuator.get('name')=='right_hand_thumb_0_joint':actuator.set('forcerange','-.3 .3')
 m=mujoco.MjModel.from_xml_string(ET.tostring(r,encoding='unicode'))
 mesh=trimesh.load(directory/'mesh_metric.glb',force='mesh')
 return r,m,mesh

def handle(aid,mesh):
 v=mesh.vertices;c=mesh.visual.vertex_colors[:,:3].astype(float)/255
 colored=(c.max(1)-c.min(1)>.25)&(c.max(1)>.35)
 if colored.mean()>.06:x=float(v[colored,0].mean())
 elif aid=='stanley_stht60039':x=float(v[c.mean(1)<.25,0].mean())
 elif aid=='stanley_stht84401':x=-.035
 elif aid=='precision_twist_5999406':x=0.
 else:x=0.
 split=aid in ['dewalt_dwht82821','klein_11046','milwaukee_48_22_6500','stanley_stht84401']
 y=0.
 if split:
  section=v[abs(v[:,0]-x)<.014]
  sign=-1 if x>=0 else 1
  section=section[section[:,1]*sign>0]
  if len(section):y=float(np.median(section[:,1]))
 return np.array([x,y,0.])

def proposal(aid,mesh,rng,attempt):
 g=handle(aid,mesh);g[0]+=rng.uniform(-.006,.006)
 delta=rng.uniform(-.10,.10);yaw=(math.pi if g[0]>=0 else 0)+delta
 c,s=np.cos(yaw),np.sin(yaw);rot=np.array([[c,-s,0],[s,c,0],[0,0,1]])
 v=mesh.vertices@rot.T;gp=rot@g
 lo,hi=v.min(0),v.max(0)
 # Draw grasp locations in the reachable portion, preserving whole-tool margins.
 spawn_low,spawn_high=source_xy_bounds(.006)
 center_low=spawn_low-lo[:2]
 center_high=spawn_high-hi[:2]
 grasp_low=center_low+gp[:2];grasp_high=center_high+gp[:2]
 if np.any(grasp_high<=grasp_low):return None
 xy=rng.uniform(grasp_low,grasp_high);pos=np.r_[xy-gp[:2],BASE-lo[2]+.0015]
 thick=float(mesh.extents[2]);f=.85+max(0,.036-thick)*9;t=.85+max(0,.036-thick)*4
 if attempt: f+=rng.uniform(-.12,.16);t+=rng.uniform(-.12,.16)
 f=float(np.clip(f,.65,1.4));t=float(np.clip(t,.55,1.04))
 angle=np.deg2rad(rng.uniform(-5,30));R=np.array([[0,0,1],[-np.sin(angle),np.cos(angle),0],[-np.cos(angle),-np.sin(angle),0]],float)
 rz=np.array([[np.cos(delta),-np.sin(delta),0],[np.sin(delta),np.cos(delta),0],[0,0,1]])
 # Keep the successful screwdriver site as baseline; adapt to tighter closure.
 def mid(t,f):
  th=np.array([.0645+.0458*np.sin(t)+.03*np.sin(2*t),.0163+.0458*np.cos(t)+.03*np.cos(2*t)])
  fi=np.array([.1192+.0458*np.cos(f)+.03*np.cos(2*f),-.0046+.0458*np.sin(f)+.03*np.sin(2*f)])
  return (th+fi)/2
 site=np.array([rng.uniform(.142,.157),rng.uniform(.025,.05),0.]);t=float(rng.uniform(.8,1.04));f=float(rng.uniform(.85,1.2))
 target=pos+gp;target[2]+=rng.uniform(-.003,.007)
 return {'position':pos,'quat':np.array([np.cos(yaw/2),0,0,np.sin(yaw/2)]),'grasp':target,'R':rz@R,'site':site,'thumb':t,'finger':f,'yaw':yaw,'opening':float(rng.uniform(.55,.72))}

class Trial:
 def __init__(self,m,mesh,p):
  self.m=m;self.mesh=mesh;self.p=p;self.d=mujoco.MjData(m);self.tool=m.body('task_tool').id;self.site=m.site('right_grasp').id
  m.site_pos[self.site]=p['site'];self.d.qpos[14:17]=p['position'];self.d.qpos[17:21]=p['quat']
  initial=np.load(ROOT/'outputs/real_tool_diagnostic/trajectory.npz')['qpos'][0,:14]
  self.d.qpos[:14]=initial;self.d.qpos[7:14]=0
  high=p['grasp'].copy();high[2]=p.get('preheight',.91)
  if 'closed_hand' in p:
   self.d.qpos[7:14]=p['closed_hand'];low=solve_pose(m,self.d.qpos,p['grasp'],p['R'],attempts=4);self.d.qpos[:]=low['qpos']
  sol=solve_pose(m,self.d.qpos,high,p['R'],attempts=4)
  self.d.qpos[:]=sol['qpos'];mujoco.mj_forward(m,self.d)
  self.command=self.d.qpos[:14].copy();self.records=[];self.stages=[];self.pen=0.;self.worst_contact=None;self.hold_checks=[]
 def pose(self,target):
  m=self.m;s=mujoco.MjData(m);s.qpos[:]=self.d.qpos;s.qpos[:14]=self.command;best=None
  for _ in range(300):
   mujoco.mj_forward(m,s);rot=s.site_xmat[self.site].reshape(3,3);ep=np.asarray(target)-s.site_xpos[self.site];er=.5*sum(np.cross(rot[:,i],self.p['R'][:,i]) for i in range(3))
   angle=float(np.arccos(np.clip((np.trace(self.p['R']@rot.T)-1)/2,-1,1)));score=np.linalg.norm(ep)+.15*angle
   if best is None or score<best[0]:best=(score,s.qpos[:14].copy(),float(np.linalg.norm(ep)))
   jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacSite(m,s,jp,jr,self.site);J=np.vstack([jp[:,:7],.25*jr[:,:7]]);e=np.r_[ep,.25*er]
   if np.linalg.norm(ep)<.0005 and np.linalg.norm(er)<.01:break
   delta=np.linalg.solve(J.T@J+np.eye(7)*.0001,J.T@e);s.qpos[:7]=np.clip(s.qpos[:7]+np.clip(delta,-.06,.06),m.jnt_range[:7,0]+.002,m.jnt_range[:7,1]-.002)
  return best[1],best[2]
 def vertices(self):return self.mesh.vertices@self.d.xmat[self.tool].reshape(3,3).T+self.d.xpos[self.tool]
 def contacts(self):
  fingers=set();external=[]
  for c in self.d.contact:
   if c.dist>.001:continue
   bodies=[self.m.geom_bodyid[c.geom1],self.m.geom_bodyid[c.geom2]]
   if self.tool not in bodies:continue
   other=bodies[1] if bodies[0]==self.tool else bodies[0];name=self.m.body(other).name
   if 'right_hand' in name:fingers.add(name)
   else:external.append(name)
  return len(fingers),external
 def run(self,name,target,t,f,seconds):
  m=self.m;d=self.d;q,err=self.pose(target);q[7:]=[0,-t,-t,f,f,f,f]
  if self.p.get('pinch') and t>0:
   q[7:]=[0,-t,-self.p['td'],f,self.p['fd'],f,self.p['fd']]
   if name in ['preshape','approach']:q[7:]=[0,-.5,-.4,self.p['finger'],self.p['fd'],self.p['finger'],self.p['fd']]
  if 'closed_hand' in self.p and t>0:q[7:]=self.p['open_hand'] if name in ['preshape','approach'] else self.p['closed_hand']
  start=self.command.copy();steps=round(seconds/m.opt.timestep)
  for i in range(steps):
   u=(i+1)/steps;u=u*u*(3-2*u);self.command=(1-u)*start+u*q
   d.ctrl[:]=self.command+d.qfrc_bias[:14]/m.actuator_gainprm[:,0];mujoco.mj_step(m,d)
   for contact in d.contact:
    if -float(contact.dist)>self.pen:
     self.pen=-float(contact.dist);self.worst_contact=[m.body(m.geom_bodyid[contact.geom1]).name,m.body(m.geom_bodyid[contact.geom2]).name]
   
   if i%round(.02/m.opt.timestep)==0:
    self.records.append((float(d.time),d.qpos.copy(),d.qvel.copy(),self.command.copy(),d.xpos[self.tool].copy(),d.ctrl.copy(),name))
    if name=='hold':
     fingers,ext=self.contacts();self.hold_checks.append(fingers>=2 and not ext and d.xpos[self.tool,2]>BASE+.07)
  self.stages.append({'stage':name,'time':float(d.time),'tool_position':d.xpos[self.tool].tolist(),'ik_error':err})
 def prepare_grasp(self):
  """Hook for planners that retarget using the settled object state."""
  pass
 def execute(self):
  p=self.p;g=p['grasp'];high=g.copy();high[2]=p.get('preheight',.91);lift=g.copy();lift[2]=p.get('liftheight',.94);t=p['thumb'];f=p['finger']
  self.run('settle',high,0,0,.6)
  v=self.vertices();lo,hi=v.min(0),v.max(0)
  source=contains(v,self.m,self.d,'blue',right_half=True)
  if not source:return {'success':False,'reason':'source_containment'}
  self.prepare_grasp();g=p['grasp'];high=g.copy();high[2]=p.get('preheight',.91);lift=g.copy();lift[2]=p.get('liftheight',.94)
  self.run('align_above',high,0,0,1.5)
  self.run('preshape',high,p['opening'],p['opening'],.5);self.run('approach',g,p['opening'],p['opening'],2);self.run('close',g,t,f,1);self.run('squeeze',g,t,f,.6);self.run('lift',lift,t,f,2);self.run('hold',lift,t,f,1)
  if np.mean(self.hold_checks)<.8:return {'success':False,'reason':'grasp_or_lift','hold_fraction':float(np.mean(self.hold_checks)),'stages':self.stages}
  try:place_xy=sample_reference_xy(self.vertices()-self.d.site_xpos[self.site],np.random.default_rng(p.get('placement_seed',0)),destination=True)
  except ValueError:return {'success':False,'reason':'destination_half_does_not_fit'}
  self.run('transfer',[*place_xy,p.get('liftheight',.94)],t,f,3);self.run('lower',[*place_xy,p.get('placeheight',.84)],t,f,2);self.run('release',[*place_xy,p.get('placeheight',.84)],0,0,1);self.run('retreat',[*place_xy,p.get('liftheight',.96)],0,0,2);self.run('final_settle',[*place_xy,p.get('liftheight',.96)],0,0,3)
  v=self.vertices();lo,hi=v.min(0),v.max(0);positions=np.array([r[4] for r in self.records[-25:]])
  inside=contains(v,self.m,self.d,'gray',check_height=True,left_half=True)
  stable=bool(np.ptp(positions,axis=0).max()<.003 and np.linalg.norm(self.d.qvel[14:17])<.015 and np.linalg.norm(self.d.qvel[17:20])<.1)
  released=self.contacts()[0]==0
  success=inside and stable and released and self.pen<.0035
  return {'success':bool(success),'reason':'verified' if success else 'placement_or_physics','source_right_half':source,'destination_whole_tool_inside':inside,'destination_left_half':inside,'settled':stable,'released':released,'hold_fraction':float(np.mean(self.hold_checks)),'max_penetration_m':self.pen,'worst_contact':self.worst_contact,'final_bounds':[lo.tolist(),hi.tolist()],'final_linear_speed':float(np.linalg.norm(self.d.qvel[14:17])),'final_angular_speed':float(np.linalg.norm(self.d.qvel[17:20])),'artificial_attachment':False}

def generate(aid,attempts,seed):
 out=OUT/aid;out.mkdir(exist_ok=True)
 if (out/'success.json').exists():return
 root,m,mesh=build(aid);rng=np.random.default_rng(seed);audit=out/'attempts.jsonl'
 for attempt in range(attempts):
  p=proposal(aid,mesh,rng,attempt)
  if p is None:continue
  trial=Trial(m,mesh,p);result=trial.execute();record={'attempt':attempt,'seed':seed,'asset_id':aid,'spawn_position':p['position'].tolist(),'spawn_quaternion':p['quat'].tolist(),'grasp_target':p['grasp'].tolist(),'thumb':p['thumb'],'finger':p['finger'],**result}
  with audit.open('a') as file:file.write(json.dumps(record)+'\n')
  print(aid,attempt,result['reason'],result.get('hold_fraction'),flush=True)
  if result['success']:
   root.find(".//site[@name='right_grasp']").set('pos',' '.join(map(str,p['site'])))
   b=root.find(".//body[@name='task_tool']");b.set('pos',' '.join(map(str,p['position'])));b.set('quat',' '.join(map(str,p['quat'])))
   ET.ElementTree(root).write(out/'scene.xml',encoding='unicode')
   rows=trial.records;np.savez_compressed(out/'trajectory.npz',time=[r[0] for r in rows],qpos=[r[1] for r in rows],qvel=[r[2] for r in rows],actions=[r[3] for r in rows],tool_position=[r[4] for r in rows],actuator_controls=[r[5] for r in rows],stage=[r[6] for r in rows])
   record['grasp_site']=p['site'].tolist();record['grasp_rotation']=p['R'].tolist();record['opening']=p['opening'];record['mass_kg']=MASS[aid];record['mass_source']=MASS_SOURCE[aid];record['friction']=[.8,.01,.001];record['stages']=trial.stages
   (out/'success.json').write_text(json.dumps(record,indent=2));print('SUCCESS',aid,flush=True);return
 print('NEEDS_MORE_ATTEMPTS',aid,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--asset',nargs='*');p.add_argument('--attempts',type=int,default=30);p.add_argument('--seed',type=int,default=20261219);args=p.parse_args()
 for i,e in enumerate(CAT):
  if args.asset and e['id'] not in args.asset:continue
  generate(e['id'],args.attempts,args.seed+i*1000)
