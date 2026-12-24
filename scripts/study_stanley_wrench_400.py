"""400-pose Stanley wrench screening using a central coated-handle grasp."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil,time,collections,concurrent.futures,multiprocessing,argparse
import numpy as np,mujoco
import study_dewalt_regions as region
base=region.base;ROOT=base.ROOT;AID='stanley_90_947';OUT=ROOT/'outputs/digit_stanley_wrench_400';base.OUT=OUT
original_new=base.new_episode

def new_episode(*args,**kwargs):
 e=original_new(*args,**kwargs);e.grip_force=40.;e.result.update(grip_target_total_N=40.,force_model='Nominal 40 N setting; linkage torque cap F*0.057.',simulation_only_force_limit=True);return e
base.new_episode=new_episode

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 source=ROOT/'outputs/digit_other_tools_2000';shutil.copy2(source/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml');shutil.copy2(source/'fixed_home.json',OUT/'fixed_home.json')
 original=json.loads((ROOT/'outputs/digit_dewalt_100g_2400/schedule.json').read_text());schedule=[]
 for i in range(100):
  for j in range(4):
   s=dict(original[i*24+j]);s.update(attempt=i*4+j);schedule.append(s)
 (OUT/'schedule.json').write_text(json.dumps(schedule,indent=2))
 m=mujoco.MjModel.from_xml_path(str(OUT/'scenes'/f'{AID}.xml'));mass=float(m.body_mass[m.body('task_tool').id]);assert np.isclose(mass,.17)
 mesh=base.b.base.trimesh.load(ROOT/'assets'/AID/'reconstruction/mesh_metric.glb',force='mesh');v=mesh.vertices;x=-.035;slab=v[np.abs(v[:,0]-x)<.003];target=(slab.min(0)+slab.max(0))/2;target[0]=x;section=v[np.abs(v[:,0]-x)<.018];low=section.min(0)-.003;high=section.max(0)+.003;low[0]=x-.018;high[0]=x+.018;width=float(np.ptp(section[:,1]));d=mujoco.MjData(m);sid=m.site('right_grasp').id;options=[]
 for a in np.linspace(.25,.85,301):
  gap,_=region.hand_geometry(m,d,sid,a)
  if gap>=width+.006:options.append((gap-width-.006,float(a),gap))
 assert options;_,angle,gap=min(options);floor=max(region.hand_geometry(m,d,sid,a)[1] for a in np.linspace(.25,.925,136))+.0015
 c=dict(label='coated_handle_midpoint',target=target.tolist(),low=low.tolist(),high=high.tolist(),pre_descent_linkage_rad=angle,estimated_inner_pad_gap_m=gap,tcp_floor_clearance_m=floor,handle_width_m=width,handle_thickness_m=float(np.ptp(section[:,2])))
 (OUT/'grasp_annotations.json').write_text(json.dumps({AID:dict(mass_kg=mass,mass_source='provisional estimate',candidates=[c])},indent=2))
 (OUT/'protocol.json').write_text(json.dumps(dict(trials=400,locations=100,angles_per_location=4,mass_kg=mass,nominal_force_N=40,grasp=c,sampling='Same 100 uniform XY locations and first four independent uniform [0,360) angles as pliers screen; no replacement of rejected poses.',settings='Fixed Digit torso with 15 degree lean, chest/right home, vertical slow descent, 600-iteration refined IK, 48 starts per orientation, 5mm waypoints, 3cm source clearance, extension <=0.9. Geometry-aware opening and floor clearance; 1.12m transfer height.',training='Not started'),indent=2))
 for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,OUT/'source'/p.name)
 print('Prepared wrench screen',json.dumps(c),flush=True)

def run(s):
 r=base.candidate_run(AID,s,0);r.update(location_id=s['location_id'],angle_index=s['angle_index']);return r

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
 if a.prepare:prepare();return
 rows=[];start=time.time();schedule=json.loads((OUT/'schedule.json').read_text())
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
  for r in pool.map(run,schedule):
   rows.append(r)
   with (OUT/'attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   summary=dict(completed=len(rows),planned=400,full_task_successes=sum(r['success'] for r in rows),verified_pickups=sum(r['pickup_verified'] for r in rows),physical_episodes=sum(r['motion_started'] for r in rows),elapsed_seconds=round(time.time()-start,1),reasons=dict(collections.Counter(r['reason'] for r in rows)))
   tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json')
   if len(rows)%40==0:print(json.dumps(summary),flush=True)
 assert len(rows)==400 and len({r['attempt'] for r in rows})==400
 assert all(r['audit']['passed'] for r in rows if r['success'])
 (OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes())
if __name__=='__main__':main()
