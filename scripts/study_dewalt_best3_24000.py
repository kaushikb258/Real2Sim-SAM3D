"""Fresh 1000 x 24 pose map, ordered A20 / A25 / B40 fallback."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil,time,collections,concurrent.futures,multiprocessing,argparse
import numpy as np,mujoco
import study_dewalt_bend_400 as controller
base=controller.base;ROOT=controller.ROOT;AID=controller.AID
OUT=ROOT/'outputs/digit_dewalt_best3_24000';SOURCE=ROOT/'outputs/digit_dewalt_100g_handle_sweep_9600';base.OUT=OUT
SEED=202612192400003

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 shutil.copy2(SOURCE/'fixed_home.json',OUT/'fixed_home.json');shutil.copy2(SOURCE/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml')
 coarse=json.loads((SOURCE/'grasp_annotations.json').read_text())[AID]['candidates'];a25=json.loads((ROOT/'outputs/digit_dewalt_100g_handle_A25_1200/grasp_annotations.json').read_text())[AID]['candidates'][0]
 cs=[coarse[0],a25,coarse[5]];assert [(c['handle'],c['fraction']) for c in cs]==[('A_negative_y',.2),('A_negative_y',.25),('B_positive_y',.4)]
 (OUT/'grasp_annotations.json').write_text(json.dumps({AID:dict(mass_kg=.1,candidates=cs)},indent=2))
 m=mujoco.MjModel.from_xml_path(str(OUT/'scenes'/f'{AID}.xml'));assert np.isclose(m.body_mass[m.body('task_tool').id],.1)
 xy_rng,angle_rng=np.random.SeedSequence(SEED).spawn(2);xy=np.random.default_rng(xy_rng).uniform([.02,-.15],[.25,.1],(1000,2));angles=np.random.default_rng(angle_rng).uniform(0,360,(1000,24));schedule=[]
 for i,(x,y) in enumerate(xy):
  for j,yaw in enumerate(angles[i]):schedule.append(dict(attempt=i*24+j,location_id=i,angle_index=j,plot_x=float(x),plot_y=float(y),yaw_deg=float(yaw),seed=2026121900000+i,planner_seed=2026121900000+i))
 (OUT/'schedule.json').write_text(json.dumps(schedule,indent=2));(OUT/'locations.json').write_text(json.dumps([dict(location_id=i,plot_x=float(x),plot_y=float(y)) for i,(x,y) in enumerate(xy)],indent=2))
 (OUT/'protocol.json').write_text(json.dumps(dict(trials=24000,locations=1000,angles_per_location=24,sampling_seed=SEED,ranges=dict(x=[.02,.25],y=[-.15,.1],angle_deg=[0,360]),mass_kg=.1,nominal_force_N=40,candidate_order=['A20','A25','B40'],sampling='New IID uniform XY and independent uniform yaw draws; retained rejections, no replacement. All 24 draws per location tested.',retry='Reset identical object pose, robot home and planner seed for each candidate; stop after full placement success. Initial/settled geometry-clearance failures are common to all candidates and skip redundant retries.',controls='Same validated local-tangent alignment, geometry-sized aperture and floor height, 15 degree fixed torso lean, 600 IK iterations, 48 starts per vertical orientation, 5mm waypoints, 3cm clearance, extension <=0.9, slow vertical final descent, 1.12m transfer height.',interpretation='Green means successful full placement using at most three ordered candidate attempts. This maps a finite sampled region; future data uses fresh nearby poses with physics validation, not automatic reuse of these episodes.',training='Not started',workers=2),indent=2))
 for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,OUT/'source'/p.name)
 assert len(schedule)==24000 and np.all((angles>=0)&(angles<360))
 print('Prepared 24,000 new poses, ordered A20/A25/B40',flush=True)

def run(s):
 results=[]
 for ci in range(3):
  r=base.candidate_run(AID,s,ci);results.append(r)
  if r['success'] or r['reason'] in ['initial_boundary_clearance','settled_boundary_clearance']:break
 success=any(t['success'] for t in results)
 r=dict(attempt=s['attempt'],location_id=s['location_id'],angle_index=s['angle_index'],spawn=results[0]['spawn'],success=success,pickup_verified=any(t['pickup_verified'] for t in results),physical_episodes=sum(t['motion_started'] for t in results),candidate_attempts=len(results),retry_used=len(results)>1,winning_candidate=next((t['candidate_index'] for t in results if t['success']),None),reason='verified' if success else results[-1]['reason'],candidate_results=results)
 for c in results:
  for key in ['plot_x','plot_y','yaw_deg','planner_seed']:assert c['spawn'][key]==s[key]
 (OUT/AID/f"attempt_{s['attempt']:04d}"/'result.json').write_text(json.dumps(r,indent=2));return r

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
 if a.prepare:prepare();return
 schedule=json.loads((OUT/'schedule.json').read_text());rows=[];counts=collections.Counter();finished=collections.Counter();wins=collections.Counter();start=time.time()
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
  futures=[pool.submit(run,s) for s in schedule]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();rows.append(r);counts[r['reason']]+=1;finished[r['location_id']]+=1
   for k in ['physical_episodes','candidate_attempts','pickup_verified','success']:counts[k]+=int(r[k])
   if r['success']:wins[['A20','A25','B40'][r['winning_candidate']]]+=1
   with (OUT/'attempts.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   if len(rows)%25==0 or len(rows)==24000:
    summary=dict(completed=len(rows),planned=24000,locations_complete=sum(n==24 for n in finished.values()),full_task_successes=counts['success'],verified_pickups=counts['pickup_verified'],physical_episodes=counts['physical_episodes'],candidate_attempts=counts['candidate_attempts'],successes_by_winning_candidate=dict(wins),elapsed_seconds=round(time.time()-start,1),reasons={k:v for k,v in counts.items() if k not in ['physical_episodes','candidate_attempts','pickup_verified','success']})
    tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json')
    if len(rows)%250==0:print(json.dumps(summary),flush=True)
 assert len(rows)==24000 and len({r['attempt'] for r in rows})==24000 and len(finished)==1000 and all(n==24 for n in finished.values())
 assert all(c['audit']['passed'] for r in rows for c in r['candidate_results'] if c['success'])
 (OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes());print('COMPLETE',flush=True)
if __name__=='__main__':main()
