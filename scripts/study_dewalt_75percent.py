"""DeWalt 75%-along-handle targets and geometry-sized pre-descent opening."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil,inspect,argparse,concurrent.futures,multiprocessing,time
from pathlib import Path
import numpy as np,mujoco
import study_other_tools_2000 as base
ROOT=base.ROOT;OUT=ROOT/'outputs/digit_dewalt_75percent_2000';SOURCE=ROOT/'outputs/digit_other_tools_2000';AID='dewalt_dwht82821';base.OUT=OUT
original_setup=base.setup;original_move=base.b.Episode.move
OPENING=.4

def setup(aid,ci):
 global OPENING
 result=original_setup(aid,ci);OPENING=result[3]['candidates'][ci]['pre_descent_linkage_rad'];return result
base.setup=setup

def move(self,stage,target,speed=.04,vertical=False):
 if stage=='approach':
  # At pregrasp height, actuate to the selected opening before descending.
  old=self.command[7:].copy();goal=OPENING*base.b.SIGNS
  for i in range(50):
   u=(i+1)/50;blend=10*u**3-15*u**4+6*u**5;self.command[7:]=old+blend*(goal-old);self.step('pre_descent_opening')
  self.result['pre_descent_linkage_rad']=OPENING;self.hold('pre_descent_opening',.2)
 return original_move(self,stage,target,speed=speed,vertical=vertical)
base.b.Episode.move=move
# Screen descent/lift with the same hand aperture used in execution; home routing
# still checks the initialized open hand. No changes to IK budget or tolerances.
src=inspect.getsource(base.refined.screen_refined)
src=src.replace("e.hold('home_settle',.6)","e.hold('home_settle',.6);e.command[7:]=get_opening()*gripper_signs")
base.refined.__dict__.update(get_opening=lambda:OPENING,gripper_signs=base.b.SIGNS)
exec(compile(src,'<75percent-screen>','exec'),base.refined.__dict__)

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 for name in ['fixed_home.json','schedule.json']:shutil.copy2(SOURCE/name,OUT/name)
 shutil.copy2(SOURCE/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml')
 m=mujoco.MjModel.from_xml_path(str(OUT/'scenes'/f'{AID}.xml'));mesh=base.b.base.trimesh.load(ROOT/'assets'/AID/'reconstruction/mesh_metric.glb',force='mesh');v=mesh.vertices;com=m.body_ipos[m.body('task_tool').id];candidates=[];d=mujoco.MjData(m);sid=m.site('right_grasp').id
 # The handle junction is approximated by x=0, where two separated shafts emerge
 # in this reconstruction. Use arc length along each local centerline to its tip.
 for sign in [1,-1]:
  side=v[(v[:,1]*sign>0)&(v[:,0]>=0)];end=float(side[:,0].max());line=[]
  for x in np.linspace(0,end,160):
   pts=side[np.abs(side[:,0]-x)<.0025]
   if not len(pts):continue
   center=(pts.min(0)+pts.max(0))/2;center[0]=x;line.append(center)
  line=np.array(line);length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))];target=np.array([np.interp(.75*length[-1],length,line[:,j]) for j in range(3)])
  section=side[np.abs(side[:,0]-target[0])<.018];low=section.min(0)-.003;high=section.max(0)+.003;low[0]=target[0]-.018;high[0]=target[0]+.018
  width=float(section[:,1].max()-section[:,1].min());required=width+.006;options=[]
  for angle in np.linspace(.4,.85,451):
   d.qpos[7:13]=angle*base.b.SIGNS;mujoco.mj_forward(m,d);R=d.site_xmat[sid].reshape(3,3);edges=[]
   for name in ['link3_grip_pad','link4_grip_pad']:
    gid=m.geom(name).id;pos=(d.geom_xpos[gid]-d.site_xpos[sid])@R;axis=d.geom_xmat[gid].reshape(3,3).T@R[:,1];half=np.sum(np.abs(axis)*m.geom_size[gid]);edges.append((pos[1],half))
   gap=abs(edges[0][0]-edges[1][0])-edges[0][1]-edges[1][1]
   if gap>=required:options.append((gap-required,float(angle),float(gap)))
  _,angle,gap=min(options)
  candidates.append(dict(label='positive_y_handle_75pct' if sign==1 else 'negative_y_handle_75pct',target=target.tolist(),low=low.tolist(),high=high.tolist(),fraction=.75,centerline_start=line[0].tolist(),centerline_end=line[-1].tolist(),centerline_length_m=float(length[-1]),pre_descent_linkage_rad=angle,estimated_inner_pad_gap_m=gap,handle_width_m=width,distance_to_simulated_COM_m=float(np.linalg.norm(target-com)),centerline=line.tolist()))
 candidates.sort(key=lambda c:c['distance_to_simulated_COM_m'])
 ann={AID:dict(asset_id=AID,simulated_COM_local_m=com.tolist(),mass_kg=base.b.MASS[AID],mass_source=base.b.MASS_SOURCE[AID],candidates=candidates)}
 (OUT/'grasp_annotations.json').write_text(json.dumps(ann,indent=2));protocol=json.loads((SOURCE/'protocol.json').read_text());protocol.update(assets=[AID],total_initial_poses=2000,workers=2,execution='Only DeWalt, two workers, fresh simulations.',grasp='75% arc length from approximate reconstructed handle junction (local x=0) to each free end. Exact annotation is in grasp_annotations.json.',comparison='Same 2000 initial poses and planner seeds as baseline. TWO changes: grasp location and pre-descent opening; not a location-only ablation.',opening='Pad gap equals local handle width plus at least 6 mm; resized with actuators at pregrasp height before vertical descent. Initial home unchanged.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 for name in ['study_dewalt_75percent.py','study_other_tools_2000.py','benchmark_digit.py','refined_pickup_workspace.py','screwdriver_grasp.py','digit_home_motion.py']:(OUT/'source'/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 print(json.dumps([{k:c[k] for k in ['label','target','pre_descent_linkage_rad','estimated_inner_pad_gap_m','handle_width_m']} for c in candidates]),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');args=p.parse_args()
 if args.prepare:prepare();return
 schedule=json.loads((OUT/'schedule.json').read_text());rows=[];start=time.time()
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
  futures=[pool.submit(base.run,(AID,s)) for s in schedule]
  for future in concurrent.futures.as_completed(futures):
   r=future.result();rows.append(r)
   with (OUT/'attempts.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary=dict(completed=len(rows),planned=2000,elapsed_s=time.time()-start,objects=base.summary(rows,[AID]));tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json')
   if len(rows)%100==0:print(json.dumps(summary),flush=True)
 assert len(rows)==len({r['attempt'] for r in rows})==2000
 for r in rows:
  for key in ['plot_x','plot_y','yaw_deg','planner_seed']:assert r['spawn'][key]==schedule[r['attempt']][key]
 (OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes())
if __name__=='__main__':main()
