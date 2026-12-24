import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing,numpy as np
import audit_uniform_1000_lean15 as audit
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_clearance_angle_retries_100'
def init():audit.OUT=OUT;audit.init()
def one(r):
 if r.get('home_to_pregrasp_executed'):return audit.one(r)
 assert not r['success'] and not r['pickup_verified']
 t=np.load(OUT/r['asset_id']/f"attempt_{r['attempt']:04d}"/'trajectory.npz');np.testing.assert_array_equal(t['qpos'][0,:7],audit.home)
 return {'attempt':r['attempt'],'passed':True,'early_failure_before_pregrasp':r['reason']}
def main():
 rows=[json.loads(s) for s in (OUT/'results.jsonl').read_text().splitlines()];selected=json.loads((OUT/'selected_failures.json').read_text());assert len(rows)==len(selected)==100
 source={r['attempt']:r for r in selected};eligible=sorted([r for r in [json.loads(s) for s in (ROOT/'outputs/digit_uniform_xy_1000_lean15_right_home/attempts.jsonl').read_text().splitlines()] if r['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance']],key=lambda r:r['attempt'])
 indices=np.random.default_rng(202612260100).choice(len(eligible),100,replace=False);assert [r['attempt'] for r in selected]==[eligible[int(i)]['attempt'] for i in indices]
 physical=[]
 for r in rows:
  original=source[r['source_attempt']]['spawn'];assert r['original_spawn']==original
  if r.get('fine_angle_tests'):assert not r['geometry_valid_angles_15deg'] and r['geometry_valid_angles_1deg']
  for t in r['tests']:
   sp=t['spawn'];assert sp['position']==original['position'] and sp['planner_seed']==original['planner_seed'] and sp['seed']==original['seed'];assert sp['plot_x']==original['plot_x'] and sp['plot_y']==original['plot_y'];assert sp['yaw_deg'] in (r['geometry_valid_angles_1deg'] if t.get('fine_grid_followup') else range(0,360,15));a=np.deg2rad(sp['yaw_deg']);np.testing.assert_allclose(sp['quaternion_wxyz'],[np.cos(a/2),0,0,np.sin(a/2)],atol=1e-12)
   if t['motion_started']:physical.append(t)
  assert sum(t['success'] for t in r['tests'])<=1
  if r['full_success_recovered']:assert r['tests'][-1]['success']
 with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:checks=list(pool.map(one,physical))
 summary={'random_selection_verified':True,'locations_checked':100,'only_yaw_changed':True,'physical_trajectories_checked':len(checks),'all_passed':all(c['passed'] for c in checks)}
 (OUT/'audit.json').write_text(json.dumps({'summary':summary,'trajectories':checks},indent=2));print(summary)
if __name__=='__main__':main()
