"""Paired independent 40%-handle trials; no fallback to the other handle."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil,time,collections,concurrent.futures,multiprocessing,argparse
import study_dewalt_100g_2400 as controller
base=controller.base;ROOT=controller.ROOT;AID=controller.AID
SOURCE=controller.OUT;OUT=ROOT/'outputs/digit_dewalt_100g_handles_independent_4800';base.OUT=OUT

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 for n in ['schedule.json','fixed_home.json','grasp_annotations.json']:shutil.copy2(SOURCE/n,OUT/n)
 shutil.copy2(SOURCE/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml')
 schedule=json.loads((OUT/'schedule.json').read_text());assert len(schedule)==2400
 ann=json.loads((OUT/'grasp_annotations.json').read_text())[AID]['candidates'];assert [ann[i]['fraction'] for i in [3,4]]==[.4,.4]
 (OUT/'protocol.json').write_text(json.dumps(dict(total_tests=4800,tests_per_handle=2400,candidate_indices=[3,4],handles={str(i):ann[i] for i in [3,4]},mass_kg=.1,nominal_force_N=40,sampling='Identical 100 XY locations x 24 uniform random angles from the completed 40% study. Each handle tested on every pose independently.',retry='None. Each test resets the scene; failure remains a failure for that handle.',order='Candidate 3 then candidate 4, two workers with a fresh pool per handle.',settings='Same validated 40% controller, fixed home, refined IK, slow vertical descent, force and clearance rules.',training='Not started'),indent=2))
 for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,OUT/'source'/p.name)

def run(task):
 ci,s=task;r=base.candidate_run(AID,s,ci);r.update(location_id=s['location_id'],angle_index=s['angle_index'],independent_handle=True)
 (OUT/AID/f"attempt_{s['attempt']:04d}"/f'candidate_{ci}'/'result.json').write_text(json.dumps(r,indent=2));return r

def summarize(rows,start):
 handles={}
 for ci in [3,4]:
  rr=[r for r in rows if r['candidate_index']==ci];valid=[r for r in rr if r['reason']!='initial_boundary_clearance'];success=sum(r['success'] for r in rr)
  handles[str(ci)]=dict(completed=len(rr),planned=2400,successes=success,verified_pickups=sum(r['pickup_verified'] for r in rr),physical_episodes=sum(r['motion_started'] for r in rr),initial_clearance_valid=len(valid),success_rate_all=success/len(rr) if rr else None,success_rate_clearance_valid=success/len(valid) if valid else None,reasons=dict(collections.Counter(r['reason'] for r in rr)))
 return dict(completed=len(rows),planned=4800,elapsed_seconds=round(time.time()-start,1),handles=handles)

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
 if a.prepare:prepare();return
 rows=[];schedule=json.loads((OUT/'schedule.json').read_text());start=time.time()
 for ci in [3,4]:
  with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
   for r in pool.map(run,[(ci,s) for s in schedule]):
    rows.append(r)
    with (OUT/'attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    if len(rows)%20==0:
     summary=summarize(rows,start);tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json')
     if len(rows)%240==0:print(json.dumps(summary),flush=True)
 assert len(rows)==4800 and len({(r['attempt'],r['candidate_index']) for r in rows})==4800
 assert all(r['audit']['passed'] for r in rows if r['success'])
 by={(r['attempt'],r['candidate_index']):r for r in rows};counts=collections.Counter()
 for i in range(2400):
  a,b=by[i,3],by[i,4]
  for k in ['plot_x','plot_y','yaw_deg','planner_seed']:assert a['spawn'][k]==b['spawn'][k]
  counts['both_success' if a['success'] and b['success'] else 'handle_3_only' if a['success'] else 'handle_4_only' if b['success'] else 'both_failed']+=1
 summary=summarize(rows,start);summary['paired_outcomes']=dict(counts)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes());print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
