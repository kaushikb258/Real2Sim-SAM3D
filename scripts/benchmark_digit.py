"""Simulation-only Digit/GenRobot contact benchmark, derived from audited Dex1 stages."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json, numpy as np, mujoco
from scipy.spatial.transform import Rotation
import benchmark_dex1 as base
from screwdriver_grasp import ASSET,SOURCE_CLEARANCE_M,HANDLE_CENTER,HANDLE_LOW,HANDLE_HIGH,GUARDED_STAGES,in_handle,handle_contacts
from digit_home_motion import move_to_pregrasp
ROOT=base.ROOT
def grasp_local(aid,mesh):
 if aid==ASSET:return HANDLE_CENTER.copy()
 return base.handle(aid,mesh) if aid in ['dewalt_dwht82821','klein_11046','milwaukee_48_22_6500','stanley_stht84401'] else mesh.bounds.mean(0)
SIGNS=np.array([1,-1,-1,1,1,-1.])

def build(aid):
 r=ET.parse(ROOT/'scene/digit_v4/layout_candidate.xml').getroot();r.find('option').set('timestep','.001');r.find('option').set('iterations','150')
 for i,j in enumerate(r.findall(".//joint")):
  if j.get('name','').startswith('right_arm_'):
   # Broad finite simulation ranges; these are NOT manufacturer specifications.
   j.set('limited','true');j.set('range','-2.8 2.8');j.set('damping','4')
 for i,a in enumerate(r.find('actuator')):
  a.set('kp','2500' if i<4 else '700');a.set('kv','100' if i<4 else '30');a.set('forcerange','-100 100' if i<4 else '-25 25');a.set('forcelimited','true')
 ET.SubElement(r.find('actuator'),'position',name='genrobot_close',joint='joint1',kp='15',kv='.3',ctrlrange='0 .925',forcerange='-2.3 2.3')
 gb=r.find(".//body[@name='genrobot_base']")
 ET.SubElement(gb,'site',name='right_grasp',pos='.133 -.000039 -.035',quat='.991445 0 -.130526 0',size='.004',rgba='1 0 0 0')
 # Simulation assumption: 5 mm elastomer pads on opposing distal finger faces.
 for name,sign in [('link3',-1),('link4',1)]:
  finger=gb.find(".//body[@name='"+name+"']")
  ET.SubElement(finger,'geom',name=name+'_grip_pad',type='box',pos=f'.047 {sign*.0365} -.00945',size='.016 .0025 .0095',mass='0',rgba='.08 .08 .08 1',friction='1.0 .02 .002',condim='6')
 # Use source rigid geometry and its mimic joints; no attachment constraints.
 for g in gb.iter('geom'):
  if g.get('contype')!='0' and not g.get('name','').endswith('_grip_pad'):g.set('friction','.8 .01 .001');g.set('condim','4')
 for geom in r.iter('geom'):
  if geom.get('contype')!='0':geom.set('solref','.004 1');geom.set('solimp','.95 .99 .001')
 for eq in r.find('equality'):eq.set('solref','.004 1')
 # Adjacent imported wrist/flange parts share a rigid mounting boundary.
 contact=r.find('contact')
 for x,y in [('right_arm_shoulder_pitch','right_arm_shoulder_yaw'),('right_arm_wrist_roll','right_arm_wrist_yaw')]:
  ET.SubElement(contact,'exclude',body1=x,body2=y)
 # Shoulder housings intersect the convex torso envelope around their mounting socket.
 for name in ['right_arm_shoulder_pitch','right_arm_shoulder_roll','right_arm_shoulder_yaw']:
  ET.SubElement(contact,'exclude',body1='torso_base',body2=name)
 for x,y in [('link3','link5'),('link4','link6'),('link1','link5'),('link2','link6')]:
  ET.SubElement(contact,'exclude',body1=x,body2=y)
 # Small camera shell is visual-only; its convex hull intersects the shoulder housing.
 for body in r.findall('.//body'):
  if 'camera_mount' in body.get('name',''):
   for geom in body.findall('geom'):geom.set('contype','0');geom.set('conaffinity','0')
 for b in ['genrobot_base','link_Flange']:
  ET.SubElement(contact,'exclude',body1='right_arm_wrist_yaw',body2=b)
 directory=ROOT/'assets'/aid/'reconstruction';files=sorted((directory/'collision').glob('part_*.obj'));asset=r.find('asset');world=r.find('worldbody')
 body=ET.SubElement(world,'body',name='task_tool');ET.SubElement(body,'freejoint',name='tool_free')
 for i,path in enumerate(files):
  name=f'tool_hull_{i}';ET.SubElement(asset,'mesh',name=name,file=str(path))
  ET.SubElement(body,'geom',name=name,type='mesh',mesh=name,mass=str(base.MASS[aid]/len(files)),rgba='0 0 0 0',friction='.8 .01 .001',condim='4')
 ET.SubElement(asset,'mesh',name='tool_visual',file=str(directory/'mesh_metric.obj'))
 ET.SubElement(body,'geom',name='tool_visual',type='mesh',mesh='tool_visual',mass='0',contype='0',conaffinity='0',rgba='.7 .6 .15 1')
 for geom in r.iter('geom'):
  if geom.get('contype')!='0':geom.set('solref','.002 1');geom.set('solimp','.95 .99 .001')
 return r,mujoco.MjModel.from_xml_string(ET.tostring(r,encoding='unicode')),base.trimesh.load(directory/'mesh_metric.glb',force='mesh')


Reject=base.Reject
MASS=base.MASS
MASS_SOURCE=base.MASS_SOURCE
contains=base.contains
handle=base.handle
def conditioned_spawn(seed,aid):
 from tote_layout import source_xy_bounds
 mesh=base.trimesh.load(ROOT/'assets'/aid/'reconstruction/mesh_metric.glb',force='mesh')
 result=base.propose(seed,aid);rng=np.random.default_rng(seed+19);yaw=rng.choice([0.,np.pi])+rng.uniform(-.45,.45);result['quaternion_wxyz']=[float(np.cos(yaw/2)),0,0,float(np.sin(yaw/2))];q=np.array(result['quaternion_wxyz']);R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();v=mesh.vertices@R.T
 local=grasp_local(aid,mesh)
 offset=(R@local)[:2];margin=SOURCE_CLEARANCE_M if aid==ASSET else .008;lo,hi=source_xy_bounds(margin);lo=lo-v[:,:2].min(0);hi=hi-v[:,:2].max(0)
 fit_lo,fit_hi=lo.copy(),hi.copy()
 lo=np.maximum(lo,np.array([.40,.005])-offset);hi=np.minimum(hi,np.array([.49,.095])-offset)
 if np.all(lo<hi):
  result['position'][:2]=np.random.default_rng(seed+71).uniform(lo,hi).tolist()
 elif aid==ASSET:
  if np.any(fit_lo>=fit_hi):raise ValueError('Screwdriver does not fit with required source clearance')
  result['position'][:2]=np.random.default_rng(seed+71).uniform(fit_lo,fit_hi).tolist()
 if aid==ASSET:result['source_clearance_m']=SOURCE_CLEARANCE_M
 result['gripper_clearance_conditioning']='Grasp center in x .40-.49, y .005-.095 when whole-tool half-tote fit permits; open linkage .4 rad'
 return result
def destination_sample(rel,rng,destination=False):
 if not destination:return base.sample_reference_xy(rel,rng,destination=False)
 from tote_layout import destination_xy_bounds
 lo,hi=destination_xy_bounds(.008);lo=np.maximum(lo-rel[:,:2].min(0),[.40,-.35]);hi=np.minimum(hi-rel[:,:2].max(0),[.50,-.27])
 if np.any(lo>hi):raise ValueError('No destination gripper clearance')
 return rng.uniform(lo,hi)

propose=conditioned_spawn
sample_reference_xy=destination_sample
class Episode:
 def __init__(self,m,mesh,aid,seed,spawn_override=None):
  self.m=m;self.d=mujoco.MjData(m);self.mesh=mesh;self.aid=aid;self.seed=seed
  self.table_top=float(m.body_pos[m.body('blue_tote').id,2]);self.height_shift=self.table_top-.777875
  self.tool=m.body('task_tool').id;self.site=m.site('right_grasp').id;self.adr=int(m.jnt_qposadr[m.joint('tool_free').id]);self.vadr=int(m.jnt_dofadr[m.joint('tool_free').id])
  assert self.adr==13 and m.nu==8
  if spawn_override is None and aid==ASSET:
   from pickup_workspace import sample_green
   self.spawn=sample_green(m,mesh,aid,seed,lambda draw_seed:propose(draw_seed,aid))
  else:self.spawn=propose(seed,aid) if spawn_override is None else spawn_override
  self.seed=int(self.spawn.get('planner_seed',seed))
  self.d.qpos[self.adr:self.adr+3]=self.spawn['position'];self.d.qpos[self.adr+3:self.adr+7]=self.spawn['quaternion_wxyz'];self.d.qpos[7:13]=.4*SIGNS
  self.home=json.loads((ROOT/'scene/digit_v4/fixed_home.json').read_text());self.d.qpos[:7]=self.home['arm_qpos'];self.m.actuator_forcerange[7]=[-2.3,2.3];mujoco.mj_forward(self.m,self.d)
  self.command=self.d.qpos[:13].copy();self.records=[];self.stages=[];self.pen=0.;self.held=[];self.trace=[];self.R=None;self.handle_contact_samples=0;self.handle_x_range=[float('inf'),float('-inf')];self.handle_verified=False
  self.grip_force=min(40.,max(12.,4*MASS[aid]*(9.81+.5)/.4))
  self.result={'asset_id':aid,'seed':seed,'planner_seed':self.seed,'mass_kg':MASS[aid],'mass_source':MASS_SOURCE[aid],'grip_target_total_N':self.grip_force,'force_model':'4*m*(9.81+0.5)/0.4; minimum 12 N, cap 40 N; assumed friction','success':False}
 def vertices(self):return self.mesh.vertices@self.d.xmat[self.tool].reshape(3,3).T+self.d.xpos[self.tool]
 def contact_info(self):
  fingers=set();external=[];force=0.
  for i,c in enumerate(self.d.contact):
   if c.dist>.001:continue
   bodies=[self.m.geom_bodyid[c.geom1],self.m.geom_bodyid[c.geom2]]
   if self.tool not in bodies:continue
   name=self.m.body(bodies[1] if bodies[0]==self.tool else bodies[0]).name
   if name in ['link3','link4']:
    f=np.zeros(6);mujoco.mj_contactForce(self.m,self.d,i,f);force+=max(0.,f[0])
    local=(c.pos-self.d.xpos[self.tool])@self.d.xmat[self.tool].reshape(3,3)
    if self.aid!=ASSET or (f[0]>=.1 and in_handle(local)):fingers.add(name)
   else:external.append(name)
  return len(fingers),external,force
 def step(self,stage,steps=20,monitor=True):
  for _ in range(steps):
   self.d.ctrl[:7]=self.command[:7]+self.d.qfrc_bias[:7]/self.m.actuator_gainprm[:7,0];self.d.ctrl[7]=self.command[7]
   self.d.ctrl[7]=self.command[7]
   mujoco.mj_step(self.m,self.d)
   if self.aid==ASSET and stage in GUARDED_STAGES:
    valid,invalid,points=handle_contacts(self.m,self.d,self.tool)
    self.handle_contact_samples+=len(points)
    if points:
     xs=[p[0] for p in points];self.handle_x_range=[min(self.handle_x_range[0],min(xs)),max(self.handle_x_range[1],max(xs))]
    if invalid:
     self.result['invalid_grasp_contact']=invalid[0];raise Reject('non_handle_grasp_contact')
   if monitor:
    for c in self.d.contact:
     self.pen=max(self.pen,-float(c.dist))
  mujoco.mj_forward(self.m,self.d)
  n,ext,force=self.contact_info()
  self.records.append((self.d.time,self.d.qpos.copy(),self.d.qvel.copy(),self.command.copy(),self.d.xpos[self.tool].copy(),self.d.ctrl.copy(),stage,force,self.d.site_xpos[self.site].copy()))
  if stage=='hold':self.held.append(n==2 and not ext and self.vertices()[:,2].min()>self.table_top+.127+.005)
 def hold(self,stage,seconds,monitor=True):
  for _ in range(round(seconds/.02)):self.step(stage,monitor=monitor)
  self.stages.append({'stage':stage,'time':self.d.time,'tool_position':self.d.xpos[self.tool].tolist()})
 def ik(self,target,initial=None):
  m=self.m;d=mujoco.MjData(m);d.qpos[:]=self.d.qpos;d.qpos[:13]=self.command if initial is None else initial
  for _ in range(getattr(self,"ik_max_iterations",100)):
   mujoco.mj_forward(m,d);rot=d.site_xmat[self.site].reshape(3,3);ep=np.asarray(target)-d.site_xpos[self.site]
   er=Rotation.from_matrix(self.R@rot.T).as_rotvec()
   if np.linalg.norm(ep)<.0005 and np.linalg.norm(er)<.01:return d.qpos[:13].copy()
   jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacSite(m,d,jp,jr,self.site)
   J=np.vstack([jp[:,:7],.15*jr[:,:7]]);e=np.r_[ep,.15*er]
   dq=np.linalg.solve(J.T@J+np.eye(7)*.0001,J.T@e)
   d.qpos[:7]=np.clip(d.qpos[:7]+np.clip(dq,-.06,.06),m.jnt_range[:7,0]+.002,m.jnt_range[:7,1]-.002)
  mujoco.mj_forward(m,d)
  pe=np.linalg.norm(d.site_xpos[self.site]-target);re=Rotation.from_matrix(self.R@d.site_xmat[self.site].reshape(3,3).T).magnitude()
  if pe>.005 or re>.0873:raise Reject('cartesian_ik_unreachable')
  return d.qpos[:13].copy()
 def move(self,stage,target,speed=.04,vertical=False):
  start=self.d.site_xpos[self.site].copy();target=np.asarray(target,dtype=float)
  if vertical and np.linalg.norm(start[:2]-target[:2])>.005:raise Reject('not_aligned_above_target')
  if vertical:start[:2]=target[:2]
  delta=target-start;length=float(np.linalg.norm(delta));progress=0.;velocity=0.
  initial_object=self.d.xpos[self.tool].copy()
  for _ in range(1500):
   remaining=length-progress
   limit=min(speed,np.sqrt(max(0.,2*.08*remaining)))
   if stage=='approach':
    z=start[2]+delta[2]*(progress/max(length,1e-9));clearance=z-self.top
    limit=min(limit,.008+.032*np.clip((clearance-.03)/.03,0,1))
   velocity=float(np.clip(limit,max(0.,velocity-.08*.02),velocity+.08*.02))
   progress=min(length,progress+velocity*.02)
   waypoint=start+delta*(progress/max(length,1e-9))
   hand=self.command[7:].copy();self.command=self.ik(waypoint);self.command[7:]=hand;self.step(stage)
   if stage=='transfer' and self.contact_info()[0]<2 and self.vertices()[:,2].min()<self.table_top+.127:raise Reject('lost_grasp_during_transfer')
   if stage in ['approach','lift','lower'] and Rotation.from_matrix(self.R@self.d.site_xmat[self.site].reshape(3,3).T).magnitude()>.0873:raise Reject('vertical_orientation_tracking')
   if stage=='approach':
    error=float(np.linalg.norm(self.d.site_xpos[self.site,:2]-target[:2]));self.trace.append([self.d.time,*waypoint,*self.d.site_xpos[self.site],velocity,error])
    if error>.008:raise Reject('descent_tracking_error')
    if np.linalg.norm(self.d.xpos[self.tool]-initial_object)>.01:raise Reject('tool_pushed_before_closure')
   if self.pen>.0035:raise Reject('excess_contact_penetration')
   if progress>=length-1e-6:break
  else:raise Reject('motion_timeout')
  self.hold(stage,.25)
  if np.linalg.norm(self.d.site_xpos[self.site]-target)>.008:raise Reject('endpoint_tracking_error')
 def execute(self):
  try:
   # The same home is initialized once; all subsequent arm motion uses actuators.
   self.result['home_arm_qpos']=self.home['arm_qpos'];self.result['home_to_pregrasp_executed']=False
   self.step('home',steps=0);self.hold('home_settle',.6)
   if not contains(self.vertices(),self.m,self.d,'blue',right_half=True):raise Reject('source_containment')
   local=grasp_local(self.aid,self.mesh)
   g=self.d.xpos[self.tool]+self.d.xmat[self.tool].reshape(3,3)@local;g[2]=max(g[2]+.001,self.table_top+.015875+.011)
   self.top=float(self.vertices()[:,2].max());high=g.copy();high[2]=max(self.top+.10,.95+self.height_shift)
   long=self.d.xmat[self.tool].reshape(3,3)[:,0].copy();long[2]=0.;long/=np.linalg.norm(long)
   self.planned_grasp=g.copy();candidates=[]
   for sign in [1,-1]:
    z=long*sign;x=np.array([0.,0.,-1.]);y=np.cross(z,x);rot=np.column_stack([x,y,z])
    sol=self.pregrasp(high,rot)
    candidates.append((sol,rot))
   sol,self.R=min(candidates,key=lambda r:r[0]['score'])
   self.result['pregrasp_position_error_m']=sol['position_error'];self.result['pregrasp_orientation_error_rad']=sol['orientation_error']
   if sol['position_error']>.005 or sol['orientation_error']>.0873 or sol['penetration']>.001:raise Reject('pregrasp_ik_unreachable')
   move_to_pregrasp(self,sol,high)
   self.result['grasp_local']=local.tolist();self.result['grasp_world']=g.tolist();self.result['rotation']=self.R.tolist()
   self.hold('above_handle',.2)
   self.move('approach',g,vertical=True)
   torque=self.grip_force*.057;self.m.actuator_forcerange[7]=[-torque,torque]
   q=self.command[7:].copy()
   for i in range(75):
    self.command[7:]=q+(i+1)/75*(.925*SIGNS-q);self.step('close')
   self.hold('squeeze',.5)
   if self.aid==ASSET:
    valid,invalid,_=handle_contacts(self.m,self.d,self.tool)
    if valid!={'link3','link4'} or invalid:raise Reject('handle_grasp_not_established')
    self.handle_verified=True
   lift=g.copy();lift[2]=1.04+self.height_shift
   self.move('lift',lift,speed=.035,vertical=True);self.hold('hold',.7)
   if not self.held or np.mean(self.held)<.8:raise Reject('grasp_or_lift')
   rel=self.vertices()-self.d.site_xpos[self.site]
   try:xy=sample_reference_xy(rel,np.random.default_rng(self.seed+104729),destination=True)
   except ValueError:raise Reject('destination_pose_does_not_fit')
   self.result['destination_grasp_xy']=xy.tolist()
   self.move('transfer',np.r_[xy,1.04+self.height_shift],speed=.025)
   # Keep the tool above the tote floor before release.
   relative_bottom=float(rel[:,2].min());release_z=max(.825+self.height_shift,self.table_top+.015875+.018-relative_bottom)
   self.move('lower',np.r_[xy,release_z],speed=.025,vertical=True)
   q=self.command[7:].copy()
   for i in range(50):self.command[7:]=q+(i+1)/50*(.4*SIGNS-q);self.step('release')
   self.move('retreat',np.r_[xy,1.04+self.height_shift],speed=.04,vertical=True);self.hold('final_settle',2.)
   v=self.vertices();inside=contains(v,self.m,self.d,'gray',left_half=True,check_height=True)
   speed=float(np.linalg.norm(self.d.qvel[self.vadr:self.vadr+3]));angular=float(np.linalg.norm(self.d.qvel[self.vadr+3:self.vadr+6]))
   released=self.contact_info()[0]==0;positions=np.array([r[4] for r in self.records[-25:]])
   stable=speed<.015 and angular<.1 and np.ptp(positions,axis=0).max()<.003
   self.result.update(success=bool(inside and stable and released and self.pen<.0035),destination_left_half=inside,settled=bool(stable),released=released,final_linear_speed=speed,final_angular_speed=angular)
   self.result['reason']='verified' if self.result['success'] else 'placement_or_physics'
  except Reject as e:self.result['reason']=str(e)
  if self.aid==ASSET:self.result.update(grasp_region='black_handle_only',handle_grasp_established=self.handle_verified,handle_contact_samples=self.handle_contact_samples,handle_contact_x_range_m=self.handle_x_range if self.handle_contact_samples else None,handle_bounds_local_m=[HANDLE_LOW.tolist(),HANDLE_HIGH.tolist()])
  self.result.update(max_penetration_m=self.pen,hold_fraction=float(np.mean(self.held)) if self.held else 0.,stages=self.stages,artificial_attachment=False)
  return self.result

def pregrasp(self,target,R):
 self.R=R;best=None;rng=np.random.default_rng(self.seed)
 for i in range(12):
  initial=self.command.copy()
  if i:initial[:7]=rng.uniform(-2,2,7)
  try:q=self.ik(target,initial)
  except base.Reject:continue
  d=mujoco.MjData(self.m);d.qpos[:]=self.d.qpos;d.qpos[:13]=q;mujoco.mj_forward(self.m,d)
  # Ignore object-floor contacts; reject robot/environment or self interpenetration.
  pen=max([max(0.,-c.dist) for c in d.contact if self.tool not in [self.m.geom_bodyid[c.geom1],self.m.geom_bodyid[c.geom2]]]+[0.])
  pe=float(np.linalg.norm(d.site_xpos[self.site]-target));re=float(Rotation.from_matrix(R@d.site_xmat[self.site].reshape(3,3).T).magnitude())
  sol=dict(qpos=d.qpos.copy(),position_error=pe,orientation_error=re,penetration=pen,score=pe+.15*re+10*pen)
  if best is None or sol['score']<best['score']:best=sol
  if pen<.00005:
   path_ok=True;qi=q.copy()
   for point in np.linspace(target,self.planned_grasp,8)[1:]:
    try:qi=self.ik(point,qi)
    except base.Reject:path_ok=False;break
    d.qpos[:13]=qi;mujoco.mj_forward(self.m,d)
    if any(c.dist<-.00005 for c in d.contact if self.tool not in [self.m.geom_bodyid[c.geom1],self.m.geom_bodyid[c.geom2]]):path_ok=False;break
   if path_ok:return sol
   # Preserve endpoint diagnostics, but reject an approach that fails preflight.
   sol['penetration']=max(sol['penetration'],.002);sol['score']+=1.
   if best is sol:best=sol
 return best or dict(qpos=self.d.qpos.copy(),position_error=999.,orientation_error=999.,penetration=999.,score=999.)
Episode.pregrasp=pregrasp

def main():
 import argparse,hashlib
 p=argparse.ArgumentParser();p.add_argument('--attempts',type=int,default=3);p.add_argument('--out',default='digit_v1');p.add_argument('--assets',nargs='*');p.add_argument('--seed',type=int,default=2026122000);args=p.parse_args()
 out=ROOT/'outputs'/args.out;out.mkdir(parents=True,exist_ok=False)
 (out/'controller_source.py').write_text(Path(__file__).read_text());(out/'episode_source.py').write_text(__import__('inspect').getsource(Episode));(out/'screwdriver_grasp_source.py').write_text((ROOT/'scripts/screwdriver_grasp.py').read_text())
 (out/'fixed_home.json').write_text((ROOT/'scene/digit_v4/fixed_home.json').read_text());(out/'home_motion_source.py').write_text((ROOT/'scripts/digit_home_motion.py').read_text())
 ids=list(base.MASS) if not args.assets else args.assets
 (out/'protocol.json').write_text(json.dumps(dict(assets=ids,attempts_per_tool=args.attempts,assumptions='simulation-only: arm ranges +/-2.8 rad; arm PD 2500/100 proximal,700/30 distal; torque limits100/25Nm; gripper total force12-40N, linkage lever .057m; provisional mount and cameras',seed=args.seed,physics_timestep_s=.001,start_pose='fixed_home.json; actuator-driven collision-checked move to pregrasp',source_orientation='uniform +/- .45 rad about 0 or pi',source_grasp_xy_limits=[[.40,.005],[.49,.095]],destination_grasp_xy_limits=[[.40,-.35],[.50,-.27]],tcp_local=[.133,-.000039,-.035],open_linkage_rad=.4,success='black-handle-only for Stanley slotted screwdriver; contact grasp, suspended hold, release, stable placement; all failures counted',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
 results=[]
 for idx,aid in enumerate(ids):
  root,m,mesh=build(aid);sd=out/'scenes';sd.mkdir(exist_ok=True);ET.ElementTree(root).write(sd/(aid+'.xml'),encoding='unicode')
  for attempt in range(args.attempts):
   trial=Episode(m,mesh,aid,args.seed+list(base.MASS).index(aid)*1000+attempt);r=trial.execute();r.update(attempt=attempt,spawn=trial.spawn);results.append(r)
   with (out/'attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   print(aid,attempt,r['reason'],r.get('pregrasp_position_error_m'),r['max_penetration_m'],flush=True)
   # Save first attempt for diagnostics, plus every successful trajectory.
   if attempt==0 or r['success']:
    dest=out/aid/f'attempt_{attempt:03d}';dest.mkdir(parents=True);ET.ElementTree(root).write(dest/'scene.xml',encoding='unicode');(dest/'result.json').write_text(json.dumps(r,indent=2))
    if trial.records:
     rows=trial.records;np.savez_compressed(dest/'trajectory.npz',time=[x[0] for x in rows],qpos=[x[1] for x in rows],qvel=[x[2] for x in rows],actions=[x[3] for x in rows],actuator_controls=[x[5] for x in rows],stage=[x[6] for x in rows],contact_force_N=[x[7] for x in rows],grasp_position=[x[8] for x in rows])
   (out/'summary.json').write_text(json.dumps({a:dict(attempts=sum(r['asset_id']==a for r in results),successes=sum(r['asset_id']==a and r['success'] for r in results)) for a in ids},indent=2))
if __name__=='__main__':main()
