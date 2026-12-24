import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing,numpy as np
import audit_uniform_1000_lean15 as audit
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_xy_yaw_24000'
def init():audit.OUT=OUT;audit.init()
def one(r):
 if r.get('home_to_pregrasp_executed'):return audit.one(r)
 assert not r['success'] and not r['pickup_verified']
 t=np.load(OUT/r['asset_id']/f"attempt_{r['attempt']:04d}"/'trajectory.npz');np.testing.assert_array_equal(t['qpos'][0,:7],audit.home);assert t['time'][0]==0
 return {'attempt':r['attempt'],'passed':True,'early_failure':r['reason']}
def main():
 rows=[json.loads(s) for s in (OUT/'attempts.jsonl').read_text().splitlines()];schedule=json.loads((OUT/'schedule.json').read_text());locations=json.loads((OUT/'locations.json').read_text());assert len(rows)==len(schedule)==24000 and len(locations)==1000;assert {r['attempt'] for r in rows}==set(range(24000))
 draws=np.random.default_rng(202612270024).uniform(0,360,(1000,24));counts=np.zeros(1000,int)
 for r in rows:
  sp=r['spawn'];assert sp==schedule[r['attempt']];i,j=divmod(r['attempt'],24);assert i==r['location_id']==sp['location_id'] and j==r['angle_index']==sp['angle_index'];assert sp['yaw_deg']==draws[i,j];assert sp['position']==locations[i]['position'];assert sp['planner_seed']==locations[i]['planner_seed'];counts[i]+=1
 assert np.all(counts==24)
 physical=[r for r in rows if r['motion_started']]
 with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:checks=list(pool.map(one,physical))
 summary={'all_24000_trials_present':True,'exactly_24_angles_per_location':True,'random_angle_schedule_verified':True,'fixed_xyz_and_planner_seed_verified':True,'physical_trajectories_checked':len(checks),'all_passed':all(c['passed'] for c in checks)}
 (OUT/'audit.json').write_text(json.dumps({'summary':summary,'trajectories':checks},indent=2));print(summary,flush=True)
if __name__=='__main__':main()
