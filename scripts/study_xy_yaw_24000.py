"""Exactly 24 independent uniform yaw samples at each of 1000 fixed XY locations."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,time,copy,collections,concurrent.futures,multiprocessing
import numpy as np
import study_uniform_1000_lean15 as base
ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'outputs/digit_uniform_xy_1000_lean15_right_home';OUT=ROOT/'outputs/digit_xy_yaw_24000';ANGLE_SEED=202612270024

def init():base.OUT=OUT;base.init()
def run(spawn):
 result=base.run(spawn);result['location_id']=spawn['location_id'];result['angle_index']=spawn['angle_index']
 folder=OUT/base.b.ASSET/f"attempt_{spawn['attempt']:04d}";(folder/'result.json').write_text(json.dumps(result,indent=2));return result

def main():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir()
 for rel in ['scenes/stanley_stht60039.xml','fixed_home.json']:(OUT/rel).write_bytes((SOURCE/rel).read_bytes())
 locations=json.loads((SOURCE/'schedule.json').read_text());assert len(locations)==1000
 draws=np.random.default_rng(ANGLE_SEED).uniform(0,360,(1000,24));schedule=[]
 for loc in locations:
  for j,yaw in enumerate(draws[loc['attempt']]):
   sp=copy.deepcopy(loc);sp.update(attempt=loc['attempt']*24+j,location_id=loc['attempt'],angle_index=j,yaw_deg=float(yaw));a=np.deg2rad(yaw);sp['quaternion_wxyz']=[float(np.cos(a/2)),0,0,float(np.sin(a/2))];schedule.append(sp)
 (OUT/'locations.json').write_text(json.dumps(locations,indent=2));(OUT/'schedule.json').write_text(json.dumps(schedule,indent=2));protocol=json.loads((SOURCE/'protocol.json').read_text());protocol.update(trials=24000,locations=1000,angles_per_location=24,angle_seed=ANGLE_SEED,angles='24 independent uniform random draws in [0,360) degrees per location; predeclared before screening.',sampling='Same 1000 fixed XY and spawn heights as leaned baseline. Every one of 24 yaw draws tested; no early stopping, retries, replacement or filtering. Fresh simulation states.',planner_seed_policy='Original planner seed held fixed within each XY column to isolate angle changes.',interpretation='24000 trial starts; clearance/planning rejections retained distinctly from physical episodes. Success fraction over 24 random angles estimates orientation robustness at each sampled XY; finite data, not an exact continuous 3D boundary.',comparison='Full random-angle characterization; do not compare its per-angle success rate to the previous early-stop recovery rate.');(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 for name in ['study_xy_yaw_24000.py','study_uniform_1000_lean15.py','benchmark_digit.py','refined_pickup_workspace.py','digit_home_motion.py','pickup_workspace.py','screwdriver_grasp.py']:(OUT/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 counts=collections.Counter();finished=np.zeros(1000,int);started=time.time();n=0
 with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  futures=[pool.submit(run,sp) for sp in schedule]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();n+=1;finished[r['location_id']]+=1;counts['physical_episodes']+=int(r['motion_started']);counts['verified_pickups']+=int(r['pickup_verified']);counts['full_task_successes']+=int(r['success']);counts[r['reason']]+=1
   with (OUT/'attempts.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary={'completed':n,'planned':24000,'locations_with_all_24_complete':int(np.sum(finished==24)),'physical_episodes':counts['physical_episodes'],'verified_pickups':counts['verified_pickups'],'full_task_successes':counts['full_task_successes'],'elapsed_seconds':round(time.time()-started,1),'reasons':{k:v for k,v in counts.items() if k not in ['physical_episodes','verified_pickups','full_task_successes']}}
   temp=OUT/'summary.tmp';temp.write_text(json.dumps(summary,indent=2));temp.replace(OUT/'summary.json')
   if n%250==0:print(summary,flush=True)
 assert n==24000 and np.all(finished==24)
 (OUT/'complete.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',summary,flush=True)
if __name__=='__main__':main()
