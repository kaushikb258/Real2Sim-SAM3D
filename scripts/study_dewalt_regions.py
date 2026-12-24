"""Paired region screening with geometry-aware floor clearance and common lift height."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,inspect,textwrap,itertools,shutil,concurrent.futures,multiprocessing,time,argparse
from pathlib import Path
import numpy as np,mujoco
import study_dewalt_60percent as h
base=h.base;ROOT=base.ROOT;OUT=ROOT/'outputs/digit_dewalt_region_screen';SOURCE=ROOT/'outputs/digit_other_tools_2000';AID=h.AID;base.OUT=OUT
FLOOR=.016;LIFT=1.12
old_setup=base.setup

def setup(aid,ci):
 global FLOOR
 result=old_setup(aid,ci);FLOOR=result[3]['candidates'][ci]['tcp_floor_clearance_m'];return result
base.setup=setup
# Apply identical geometry-based descent height in feasibility and execution.
s=inspect.getsource(base.b.Episode.execute);s=textwrap.dedent(s).replace('.015875+.011','.015875+get_floor_clearance()').replace('1.04+self.height_shift','get_lift_height()+self.height_shift')
base.b.__dict__.update(get_floor_clearance=lambda:FLOOR,get_lift_height=lambda:LIFT)
exec(compile(s,'<region-execute>','exec'),base.b.__dict__);base.b.Episode.execute=base.b.execute
s=inspect.getsource(__import__('refined_pickup_workspace').__loader__.get_code) if False else (ROOT/'scripts/refined_pickup_workspace.py').read_text()
# Retain the same solver and collision criteria, only aperture and height change.
s=s.replace("e.hold('home_settle',.6)","e.hold('home_settle',.6);e.command[7:]=get_opening()*gripper_signs").replace('.015875+.011','.015875+get_floor_clearance()').replace('1.04+e.height_shift','get_lift_height()+e.height_shift')
base.refined.__dict__.update(get_opening=lambda:h.OPENING,gripper_signs=base.b.SIGNS,get_floor_clearance=lambda:FLOOR,get_lift_height=lambda:LIFT)
exec(compile(s,'<region-screen>','exec'),base.refined.__dict__)

def hand_geometry(m,d,sid,angle):
 d.qpos[7:13]=angle*base.b.SIGNS;mujoco.mj_forward(m,d);R=d.site_xmat[sid].reshape(3,3);edges=[];lowest=[]
 for gi in range(m.ngeom):
  name=m.body(m.geom_bodyid[gi]).name
  if name not in ['genrobot_base','link_Flange','link1','link2','link3','link4','link5','link6'] or not m.geom_contype[gi]:continue
  if m.geom_type[gi]==mujoco.mjtGeom.mjGEOM_MESH:
   mid=m.geom_dataid[gi];adr=m.mesh_vertadr[mid];v=m.mesh_vert[adr:adr+m.mesh_vertnum[mid]]
  else:v=np.array(list(itertools.product([-1,1],repeat=3)))*m.geom_size[gi]
  world=v@d.geom_xmat[gi].reshape(3,3).T+d.geom_xpos[gi];lowest.append(float(((world-d.site_xpos[sid])@R[:,0]).max()))
 for name in ['link3_grip_pad','link4_grip_pad']:
  gi=m.geom(name).id;pos=(d.geom_xpos[gi]-d.site_xpos[sid])@R;axis=d.geom_xmat[gi].reshape(3,3).T@R[:,1];half=np.sum(np.abs(axis)*m.geom_size[gi]);edges.append((pos[1],half))
 return abs(edges[0][0]-edges[1][0])-edges[0][1]-edges[1][1],max(lowest)

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 for name in ['fixed_home.json','schedule.json']:shutil.copy2(SOURCE/name,OUT/name)
 shutil.copy2(SOURCE/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml')
 m=mujoco.MjModel.from_xml_path(str(OUT/'scenes'/f'{AID}.xml'));d=mujoco.MjData(m);sid=m.site('right_grasp').id;mesh=base.b.base.trimesh.load(ROOT/'assets'/AID/'reconstruction/mesh_metric.glb',force='mesh');v=mesh.vertices;com=m.body_ipos[m.body('task_tool').id];candidates=[]
 for x in [-.105,-.095,-.085]:
  slab=v[np.abs(v[:,0]-x)<.004];p=(slab.min(0)+slab.max(0))/2;p[0]=x;region=v[np.abs(v[:,0]-x)<.018];head=v[v[:,0]<-.04]
  candidates.append(dict(label=f'jaw_{round(x*1000)}mm',target=p.tolist(),low=(head.min(0)-.003).tolist(),high=(head.max(0)+.003).tolist(),handle_width_m=float(np.ptp(region[:,1])),region='head'))
 ann=json.loads((ROOT/'outputs/digit_dewalt_60percent_2000/grasp_annotations.json').read_text())[AID]
 for fraction in [.4,.6,.75,.85,.9]:
  for old in ann['candidates']:
   line=np.array(old['centerline']);length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))];target=np.array([np.interp(fraction*length[-1],length,line[:,j]) for j in range(3)]);side=v[(v[:,1]*np.sign(target[1])>0)&(v[:,0]>=0)];section=side[np.abs(side[:,0]-target[0])<.018];low=section.min(0)-.003;high=section.max(0)+.003;low[0]=target[0]-.018;high[0]=target[0]+.018
   candidates.append(dict(label=f"handle_{'positive' if target[1]>0 else 'negative'}_{round(fraction*100)}pct",target=target.tolist(),low=low.tolist(),high=high.tolist(),fraction=fraction,handle_width_m=float(np.ptp(section[:,1])),region='handle'))
 angles=np.linspace(.25,.85,301);geometries=[hand_geometry(m,d,sid,a) for a in angles];closure_floor=max(hand_geometry(m,d,sid,a)[1] for a in np.linspace(.25,.925,136))+.0015
 for c in candidates:
  required=c['handle_width_m']+.006;options=[(g[0]-required,float(a),g) for a,g in zip(angles,geometries) if g[0]>=required]
  if not options:raise ValueError('Required aperture exceeds baseline opening: '+c['label'])
  _,angle,gap=min(options);c.update(pre_descent_linkage_rad=angle,estimated_inner_pad_gap_m=gap[0],tcp_floor_clearance_m=max(closure_floor,gap[1]+.0015),distance_to_simulated_COM_m=float(np.linalg.norm(np.array(c['target'])-com)))
 (OUT/'grasp_annotations.json').write_text(json.dumps({AID:dict(candidates=candidates,simulated_COM_local_m=com.tolist())},indent=2))
 pose_ids=[114,178,199,219,573,789,1479,1865];protocol=dict(asset=AID,pose_ids=pose_ids,candidates=13,total_tests=104,selection='Eight fixed baseline poses that passed initial whole-tool clearance, spanning multiple yaw directions. Diagnostic screening, not uniform-population success rates.',comparison='All regions tested at identical poses, home, physics, controller, 600-iteration/48-start-per-orientation IK. Floor reference accounts for fingertip geometry through full closure; same 1.12m lift/transfer/retreat height for all regions.',retry='Both handles are always tested independently, enabling per-region comparison.',training='Not started')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 for name in ['study_dewalt_regions.py','study_dewalt_60percent.py','study_other_tools_2000.py','benchmark_digit.py','refined_pickup_workspace.py']:(OUT/'source'/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 print('Prepared',len(candidates),'regions; TCP minimum above floor',closure_floor,flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');args=p.parse_args()
 if args.prepare:prepare();return
 protocol=json.loads((OUT/'protocol.json').read_text());schedule=json.loads((OUT/'schedule.json').read_text());rows=[];start=time.time()
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
  futures=[pool.submit(base.candidate_run,AID,schedule[pid],ci) for pid in protocol['pose_ids'] for ci in range(13)]
  for future in concurrent.futures.as_completed(futures):
   r=future.result();rows.append(r)
   with (OUT/'attempts.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary=dict(completed=len(rows),planned=104,elapsed_s=time.time()-start,physical=sum(r['motion_started'] for r in rows),established_grasps=sum(bool(r.get('handle_grasp_established')) for r in rows),verified_pickups=sum(r['pickup_verified'] for r in rows),successes=sum(r['success'] for r in rows));tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json');print(json.dumps(dict(summary=summary,last=[r['attempt'],r['candidate_index'],r['reason']])),flush=True)
 assert len(rows)==104
 (OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes())
if __name__=='__main__':main()
