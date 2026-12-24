"""Fixed-seed Dex1 contact-based pick/place benchmark. Every attempt is counted."""
from pathlib import Path
import argparse,json,hashlib,xml.etree.ElementTree as ET
import numpy as np,trimesh,mujoco
from scipy.spatial.transform import Rotation
from ik import solve_pose
from sample_spawn import propose
from tote_layout import contains,sample_reference_xy,TOTE_CENTERS,TOTE_GAP,TABLE_TOP
from generate_episodes import MASS,MASS_SOURCE,handle
ROOT=Path(__file__).resolve().parents[1]

class Reject(Exception):pass

def build(aid):
 root=ET.parse(ROOT/'scene/layout.xml').getroot();asset=root.find('asset');world=root.find('worldbody')
 for color,pos in TOTE_CENTERS.items():root.find(f".//body[@name='{color}_tote']").set('pos',' '.join(map(str,pos)))
 for geom in world.findall('geom'):
  name=geom.get('name','')
  if name=='table_top' or name.startswith('table_leg_'):
   pos=list(map(float,geom.get('pos').split()));size=list(map(float,geom.get('size').split()))
   if name=='table_top':pos[2]=TABLE_TOP-size[2]
   else:pos[2]=(TABLE_TOP-.0381)/2;size[2]=pos[2]
   geom.set('pos',' '.join(map(str,pos)));geom.set('size',' '.join(map(str,size)))
 root.find(".//site[@name='right_grasp']").set('pos','.1815 0 0')
 default=ET.SubElement(root,'default');ET.SubElement(default,'geom',solref='.006 1',solimp='.95 .99 .001')
 camera=ET.fromstring(ET.tostring(world.find("camera[@name='overview']")));camera.set('name','room_side');world.append(camera)
 directory=ROOT/'assets'/aid/'reconstruction';files=sorted((directory/'collision').glob('part_*.obj'))
 body=ET.SubElement(world,'body',name='task_tool');ET.SubElement(body,'freejoint',name='tool_free')
 for i,path in enumerate(files):
  name=f'tool_hull_{i}';ET.SubElement(asset,'mesh',name=name,file=str(path))
  ET.SubElement(body,'geom',name=name,type='mesh',mesh=name,mass=str(MASS[aid]/len(files)),rgba='0 0 0 0',friction='.8 .01 .001',condim='4')
 ET.SubElement(asset,'mesh',name='tool_visual',file=str(directory/'mesh_metric.obj'))
 ET.SubElement(body,'geom',name='tool_visual',type='mesh',mesh='tool_visual',mass='0',contype='0',conaffinity='0',rgba='.7 .6 .15 1')
 return root,mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')),trimesh.load(directory/'mesh_metric.glb',force='mesh')

class Episode:
 def __init__(self,m,mesh,aid,seed):
  self.m=m;self.d=mujoco.MjData(m);self.mesh=mesh;self.aid=aid;self.seed=seed
  self.table_top=float(m.body_pos[m.body('blue_tote').id,2]);self.height_shift=self.table_top-.777875
  self.tool=m.body('task_tool').id;self.site=m.site('right_grasp').id;self.adr=int(m.jnt_qposadr[m.joint('tool_free').id]);self.vadr=int(m.jnt_dofadr[m.joint('tool_free').id])
  assert self.adr==9 and m.nu==9
  self.spawn=propose(seed,aid);self.d.qpos[self.adr:self.adr+3]=self.spawn['position'];self.d.qpos[self.adr+3:self.adr+7]=self.spawn['quaternion_wxyz'];self.d.qpos[7:9]=.015
  self.command=self.d.qpos[:9].copy();self.records=[];self.stages=[];self.pen=0.;self.held=[];self.trace=[];self.R=None
  self.grip_force=min(40.,max(5.,2*MASS[aid]*(9.81+.5)/.4))
  self.result={'asset_id':aid,'seed':seed,'mass_kg':MASS[aid],'mass_source':MASS_SOURCE[aid],'grip_target_total_N':self.grip_force,'force_model':'2*m*(9.81+0.5)/0.4; minimum 5 N, cap 40 N; assumed friction','success':False}
 def vertices(self):return self.mesh.vertices@self.d.xmat[self.tool].reshape(3,3).T+self.d.xpos[self.tool]
 def contact_info(self):
  fingers=set();external=[];force=0.
  for i,c in enumerate(self.d.contact):
   if c.dist>.001:continue
   bodies=[self.m.geom_bodyid[c.geom1],self.m.geom_bodyid[c.geom2]]
   if self.tool not in bodies:continue
   name=self.m.body(bodies[1] if bodies[0]==self.tool else bodies[0]).name
   if 'right_dex1_finger' in name:
    fingers.add(name);f=np.zeros(6);mujoco.mj_contactForce(self.m,self.d,i,f);force+=max(0.,f[0])
   else:external.append(name)
  return len(fingers),external,force
 def step(self,stage,steps=10,monitor=True):
  for _ in range(steps):
   self.d.ctrl[:]=self.command+self.d.qfrc_bias[:9]/self.m.actuator_gainprm[:,0]
   self.d.ctrl[7:]=self.command[7:]
   mujoco.mj_step(self.m,self.d)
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
  m=self.m;d=mujoco.MjData(m);d.qpos[:]=self.d.qpos;d.qpos[:9]=self.command if initial is None else initial
  for _ in range(100):
   mujoco.mj_forward(m,d);rot=d.site_xmat[self.site].reshape(3,3);ep=np.asarray(target)-d.site_xpos[self.site]
   er=Rotation.from_matrix(self.R@rot.T).as_rotvec()
   if np.linalg.norm(ep)<.0005 and np.linalg.norm(er)<.01:return d.qpos[:9].copy()
   jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacSite(m,d,jp,jr,self.site)
   J=np.vstack([jp[:,:7],.15*jr[:,:7]]);e=np.r_[ep,.15*er]
   dq=np.linalg.solve(J.T@J+np.eye(7)*.0001,J.T@e)
   d.qpos[:7]=np.clip(d.qpos[:7]+np.clip(dq,-.06,.06),m.jnt_range[:7,0]+.002,m.jnt_range[:7,1]-.002)
  mujoco.mj_forward(m,d)
  pe=np.linalg.norm(d.site_xpos[self.site]-target);re=Rotation.from_matrix(self.R@d.site_xmat[self.site].reshape(3,3).T).magnitude()
  if pe>.005 or re>.0873:raise Reject('cartesian_ik_unreachable')
  return d.qpos[:9].copy()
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
   # Object settles before planning. The robot starts at a planned open pregrasp.
   # Arm states are initialized only before the recorded motion; tool state is never reset.
   for _ in range(300):
    self.d.ctrl[:]=self.command+self.d.qfrc_bias[:9]/self.m.actuator_gainprm[:,0];mujoco.mj_step(self.m,self.d)
   mujoco.mj_forward(self.m,self.d)
   if not contains(self.vertices(),self.m,self.d,'blue',right_half=True):raise Reject('source_containment')
   local=handle(self.aid,self.mesh) if self.aid in ['dewalt_dwht82821','klein_11046','milwaukee_48_22_6500','stanley_stht84401'] else (self.mesh.bounds[0]+self.mesh.bounds[1])/2
   g=self.d.xpos[self.tool]+self.d.xmat[self.tool].reshape(3,3)@local;g[2]+=.001
   self.top=float(self.vertices()[:,2].max());high=g.copy();high[2]=max(self.top+.10,.95+self.height_shift)
   long=self.d.xmat[self.tool].reshape(3,3)[:,0].copy();long[2]=0.;long/=np.linalg.norm(long)
   candidates=[]
   for sign in [1,-1]:
    z=long*sign;x=np.array([0.,0.,-1.]);y=np.cross(z,x);rot=np.column_stack([x,y,z])
    sol=solve_pose(self.m,self.d.qpos,high,rot,attempts=5,seed=self.seed)
    candidates.append((sol,rot))
   sol,self.R=min(candidates,key=lambda r:r[0]['score'])
   self.result['pregrasp_position_error_m']=sol['position_error'];self.result['pregrasp_orientation_error_rad']=sol['orientation_error']
   if sol['position_error']>.005 or sol['orientation_error']>.0873 or sol['penetration']>.001:raise Reject('pregrasp_ik_unreachable')
   self.d.qpos[:7]=sol['qpos'][:7];self.d.qvel[:9]=0.;self.command=self.d.qpos[:9].copy();mujoco.mj_forward(self.m,self.d)
   self.result['grasp_local']=local.tolist();self.result['grasp_world']=g.tolist();self.result['rotation']=self.R.tolist()
   self.hold('settle',.5)
   self.move('approach',g,vertical=True)
   self.m.actuator_forcerange[7:]=[-self.grip_force/2,self.grip_force/2]
   q=self.command[7:].copy()
   for i in range(75):
    self.command[7:]=q+(i+1)/75*(-.02-q);self.step('close')
   self.hold('squeeze',.5)
   lift=g.copy();lift[2]=1.04+self.height_shift
   self.move('lift',lift,speed=.035,vertical=True);self.hold('hold',.7)
   if not self.held or np.mean(self.held)<.8:raise Reject('grasp_or_lift')
   rel=self.vertices()-self.d.site_xpos[self.site]
   try:xy=sample_reference_xy(rel,np.random.default_rng(self.seed+104729),destination=True)
   except ValueError:raise Reject('destination_pose_does_not_fit')
   self.result['destination_grasp_xy']=xy.tolist()
   self.move('transfer',np.r_[xy,1.04+self.height_shift],speed=.04)
   # Keep the tool above the tote floor before release.
   relative_bottom=float(rel[:,2].min());release_z=max(.825+self.height_shift,self.table_top+.015875+.018-relative_bottom)
   self.move('lower',np.r_[xy,release_z],speed=.025,vertical=True)
   q=self.command[7:].copy()
   for i in range(50):self.command[7:]=q+(i+1)/50*(.0195-q);self.step('release')
   self.move('retreat',np.r_[xy,1.04+self.height_shift],speed=.04,vertical=True);self.hold('final_settle',2.)
   v=self.vertices();inside=contains(v,self.m,self.d,'gray',left_half=True,check_height=True)
   speed=float(np.linalg.norm(self.d.qvel[self.vadr:self.vadr+3]));angular=float(np.linalg.norm(self.d.qvel[self.vadr+3:self.vadr+6]))
   released=self.contact_info()[0]==0;positions=np.array([r[4] for r in self.records[-25:]])
   stable=speed<.015 and angular<.1 and np.ptp(positions,axis=0).max()<.003
   self.result.update(success=bool(inside and stable and released and self.pen<.0035),destination_left_half=inside,settled=bool(stable),released=released,final_linear_speed=speed,final_angular_speed=angular)
   self.result['reason']='verified' if self.result['success'] else 'placement_or_physics'
  except Reject as e:self.result['reason']=str(e)
  self.result.update(max_penetration_m=self.pen,hold_fraction=float(np.mean(self.held)) if self.held else 0.,stages=self.stages,artificial_attachment=False)
  return self.result

def main():
 global TABLE_TOP
 p=argparse.ArgumentParser();p.add_argument('--attempts',type=int,default=10);p.add_argument('--assets',nargs='*');p.add_argument('--seed',type=int,default=2026121900);p.add_argument('--out',default='dex1_benchmark_v1');p.add_argument('--offset-y',type=float);p.add_argument('--table-rise',type=float,default=0.);args=p.parse_args()
 if not 0.<=args.table_rise<=.10:raise ValueError('This study supports table increases from 0 to 10 cm')
 TABLE_TOP=.777875+args.table_rise
 for color,pos in list(TOTE_CENTERS.items()):TOTE_CENTERS[color]=(pos[0],pos[1],TABLE_TOP)
 if args.offset_y is not None:
  if abs(args.offset_y)+.6096>.762:raise ValueError('Tote footprint would overhang the table')
  for color,sign in [('blue',1),('gray',-1)]:TOTE_CENTERS[color]=(.45,args.offset_y+sign*(.6096+TOTE_GAP)/2,TABLE_TOP)
 out=ROOT/'outputs'/args.out;out.mkdir(exist_ok=True)
 if (out/'attempts.jsonl').exists():raise RuntimeError('Use a fresh output directory; benchmark does not silently append or retry.')
 catalog=json.loads((ROOT/'assets/catalog.json').read_text())['assets'];ids=[e['id'] for e in catalog if not args.assets or e['id'] in args.assets]
 protocol={'attempts_per_tool':args.attempts,'assets':ids,'seed':args.seed,'scene_sha256':hashlib.sha256((ROOT/'scene/layout.xml').read_bytes()).hexdigest(),'controller_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'conditioning':'whole tool in blue right half; near-robot geometric bias; flat random yaw','failure_counting':'all attempts, including IK and collision rejections; no retry replacement','limitation':'simulation masses mostly provisional; no real-world success inference'}
 protocol.update(table_rise_m=args.table_rise,table_top_m=TABLE_TOP,clearance_policy='Pregrasp, lift, transfer, lower and retreat heights translate with table; relative clearances unchanged',tote_centers=TOTE_CENTERS,tote_gap_m=TOTE_GAP,offset_y_m=args.offset_y,scene_note='Source scene hash above; runtime tote centers overridden as recorded here')
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));all_results=[]
 for index,aid in enumerate(ids):
  root,m,mesh=build(aid)
  scene_dir=out/'scenes';scene_dir.mkdir(exist_ok=True);ET.ElementTree(root).write(scene_dir/(aid+'.xml'),encoding='unicode')
  for attempt in range(args.attempts):
   # Reset any per-episode actuator force limit changes.
   m.actuator_forcerange[7:]=[-20,20]
   trial=Episode(m,mesh,aid,args.seed+index*1000+attempt);r=trial.execute();r['attempt']=attempt;r['spawn']=trial.spawn;r['offset_y_m']=args.offset_y;r['table_top_m']=TABLE_TOP
   all_results.append(r)
   with (out/'attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   print(aid,attempt,r['reason'],flush=True)
   if r['success']:
    directory=out/aid/f'attempt_{attempt:03d}';directory.mkdir(parents=True,exist_ok=True)
    ET.ElementTree(root).write(directory/'scene.xml',encoding='unicode');(directory/'success.json').write_text(json.dumps(r,indent=2))
    rows=trial.records;np.savez_compressed(directory/'trajectory.npz',time=[x[0] for x in rows],qpos=[x[1] for x in rows],qvel=[x[2] for x in rows],actions=[x[3] for x in rows],tool_position=[x[4] for x in rows],actuator_controls=[x[5] for x in rows],stage=[x[6] for x in rows],contact_force_N=[x[7] for x in rows],grasp_position=[x[8] for x in rows])
   summary={a:{'attempts':sum(x['asset_id']==a for x in all_results),'successes':sum(x['asset_id']==a and x['success'] for x in all_results)} for a in ids}
   (out/'summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
