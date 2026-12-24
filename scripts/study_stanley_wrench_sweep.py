"""Paired wrench grasp search: adjustment nut to free handle tip."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil,time,collections,concurrent.futures,multiprocessing,argparse
import numpy as np,mujoco
import study_stanley_wrench_400 as controller
base=controller.base;region=controller.region;ROOT=controller.ROOT;AID=controller.AID
OUT=ROOT/'outputs/digit_stanley_wrench_sweep_9600';base.OUT=OUT

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 source=ROOT/'outputs/digit_other_tools_2000'
 shutil.copy2(source/'fixed_home.json',OUT/'fixed_home.json');shutil.copy2(source/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml')
 seed=2026122009600
 streams=np.random.SeedSequence(seed).spawn(2)
 xy=np.random.default_rng(streams[0]).uniform([.02,-.15],[.25,.1],(200,2));yaw=np.random.default_rng(streams[1]).uniform(0,360,(200,12))
 schedule=[dict(attempt=i*12+j,location_id=i,angle_index=j,plot_x=float(x),plot_y=float(y),yaw_deg=float(yaw[i,j]),seed=202612200000+i,planner_seed=202612200000+i,paired_2400_attempt=i*12+j) for i,(x,y) in enumerate(xy) for j in range(12)]
 (OUT/'schedule.json').write_text(json.dumps(schedule,indent=2))
 m=mujoco.MjModel.from_xml_path(str(OUT/'scenes'/f'{AID}.xml'));mass=float(m.body_mass[m.body('task_tool').id]);assert np.isclose(mass,.17)
 v=base.b.base.trimesh.load(ROOT/'assets'/AID/'reconstruction/mesh_metric.glb',force='mesh').vertices
 nut_x=.033;tip_x=float(v[:,0].min());cs=[];d=mujoco.MjData(m);sid=m.site('right_grasp').id
 angles=np.linspace(.25,.85,301);geometry=[region.hand_geometry(m,d,sid,a) for a in angles];floor=max(region.hand_geometry(m,d,sid,a)[1] for a in np.linspace(.25,.925,136))+.0015
 for fraction in [.2,.4,.6,.8]:
  x=nut_x+fraction*(tip_x-nut_x);slab=v[np.abs(v[:,0]-x)<.003];target=(slab.min(0)+slab.max(0))/2;target[0]=x
  section=v[np.abs(v[:,0]-x)<.018];low=section.min(0)-.003;high=section.max(0)+.003;low[0]=x-.018;high[0]=x+.018;width=float(np.ptp(section[:,1]))
  options=[(g[0]-width-.006,float(a),g[0]) for a,g in zip(angles,geometry) if g[0]>=width+.006];assert options
  _,angle,gap=min(options)
  cs.append(dict(label=f'nut_to_tip_{round(fraction*100)}pct',handle='wrench_handle',fraction=fraction,target=target.tolist(),low=low.tolist(),high=high.tolist(),pre_descent_linkage_rad=angle,estimated_inner_pad_gap_m=gap,tcp_floor_clearance_m=floor,handle_width_m=width,handle_thickness_m=float(np.ptp(section[:,2]))))
 (OUT/'grasp_annotations.json').write_text(json.dumps({AID:dict(mass_kg=mass,candidates=cs)},indent=2))
 (OUT/'protocol.json').write_text(json.dumps(dict(total_tests=9600,tests_per_candidate=2400,locations=200,angles_per_location=12,seed=seed,ranges=dict(x=[.02,.25],y=[-.15,.1],yaw_deg=[0,360]),mass_kg=mass,mass_source='provisional estimate',nominal_force_N=40,nut_x_m=nut_x,free_tip_x_m=tip_x,endpoint_method='Approximate adjustment-nut center visually identified in reconstructed mesh top view; free tip is minimum local X. Percentages interpolate along long axis.',fractions=[.2,.4,.6,.8],retry='None: same poses independently for each candidate',workers=2,execution='Sequential candidates, fresh process pool each; fixed torso, vertical slow descent, refined planner, 3 cm clearance, reach extension <=0.9',training='Not started'),indent=2))
 for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,OUT/'source'/p.name)
 print('PREPARED',json.dumps(cs),flush=True)

def run(task):
 ci,s=task;r=base.candidate_run(AID,s,ci);r.update(location_id=s['location_id'],angle_index=s['angle_index'],paired_2400_attempt=s['paired_2400_attempt'],independent_handle=True)
 (OUT/AID/f"attempt_{s['attempt']:04d}"/f'candidate_{ci}'/'result.json').write_text(json.dumps(r,indent=2));return r

def summarize(rows,start,ann):
 candidates={}
 for ci,c in enumerate(ann):
  rr=[r for r in rows if r['candidate_index']==ci];valid=[r for r in rr if r['reason']!='initial_boundary_clearance'];n=sum(r['success'] for r in rr)
  candidates[str(ci)]=dict(label=c['label'],handle=c['handle'],fraction=c['fraction'],completed=len(rr),planned=2400,successes=n,pickups=sum(r['pickup_verified'] for r in rr),physical_episodes=sum(r['motion_started'] for r in rr),initial_clearance_valid=len(valid),success_rate_all=n/len(rr) if rr else None,success_rate_clearance_valid=n/len(valid) if valid else None,reasons=dict(collections.Counter(r['reason'] for r in rr)))
 return dict(completed=len(rows),planned=9600,elapsed_seconds=round(time.time()-start,1),candidates=candidates)

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
 if a.prepare:prepare();return
 schedule=json.loads((OUT/'schedule.json').read_text());ann=json.loads((OUT/'grasp_annotations.json').read_text())[AID]['candidates'];rows=[];start=time.time()
 for ci in range(4):
  with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
   for r in pool.map(run,[(ci,s) for s in schedule]):
    rows.append(r)
    with (OUT/'attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    if len(rows)%20==0:
     summary=summarize(rows,start,ann);tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json')
    if len(rows)%240==0:print(json.dumps(dict(completed=len(rows),candidate=ann[ci]['label'],elapsed_seconds=round(time.time()-start,1))),flush=True)
 assert len(rows)==9600 and len({(r['attempt'],r['candidate_index']) for r in rows})==9600
 assert all(r['audit']['passed'] for r in rows if r['success'])
 summary=summarize(rows,start,ann);summary['best_candidates_by_handle']={h:[c['label'] for c in summary['candidates'].values() if c['handle']==h and c['successes']==max(t['successes'] for t in summary['candidates'].values() if t['handle']==h)] for h in ['wrench_handle']}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes());print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
