"""Change yaw only at 100 randomly selected clearance-rejected XY locations."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,copy,concurrent.futures,multiprocessing,collections
import numpy as np
import study_uniform_1000_lean15 as study
from tote_layout import source_xy_bounds
ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'outputs/digit_uniform_xy_1000_lean15_right_home';OUT=ROOT/'outputs/digit_clearance_angle_retries_100';SELECT_SEED=202612260100

def init():
 study.OUT=OUT;study.init()

def fits(spawn,yaw):
 a=np.deg2rad(yaw);c,s=np.cos(a),np.sin(a);v=study.hull@np.array([[c,-s],[s,c]]).T;lo,hi=source_xy_bounds(.03);xy=np.array(spawn['position'][:2])
 return bool(np.all(v.min(0)+xy>=lo) and np.all(v.max(0)+xy<=hi))

def run(old):
 spawn=old['spawn'];original_yaw=spawn['yaw_deg'];angles=sorted(range(0,360,15),key=lambda a:(abs((a-original_yaw+180)%360-180),a))
 angles=[a for a in angles if abs((a-original_yaw+180)%360-180)>1e-8]
 record={'source_attempt':old['attempt'],'original_spawn':spawn,'original_reason':old['planning']['reason'],'candidate_angles_deg':angles,'geometry_valid_angles_15deg':[a for a in angles if fits(spawn,a)],'geometry_valid_angles_1deg':[a for a in range(360) if fits(spawn,a)],'tests':[]}
 for idx,yaw in enumerate(angles):
  test=copy.deepcopy(spawn);test['attempt']=old['attempt']*100+idx;test['yaw_deg']=yaw;a=np.deg2rad(yaw);test['quaternion_wxyz']=[float(np.cos(a/2)),0,0,float(np.sin(a/2))]
  result=study.run(test);result['source_attempt']=old['attempt'];result['original_yaw_deg']=original_yaw
  folder=OUT/study.b.ASSET/f"attempt_{test['attempt']:04d}";(folder/'result.json').write_text(json.dumps(result,indent=2))
  record['tests'].append(result)
  if result['success']:break
 record['pickup_recovered']=any(r['pickup_verified'] for r in record['tests']);record['full_success_recovered']=any(r['success'] for r in record['tests']);record['planning_recovered']=any(r['planning']['green'] for r in record['tests'])
 (OUT/f"location_{old['attempt']:04d}.json").write_text(json.dumps(record,indent=2));return record

def main():
 rows=[json.loads(s) for s in (SOURCE/'attempts.jsonl').read_text().splitlines()];eligible=sorted([r for r in rows if r['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance']],key=lambda r:r['attempt']);assert len(eligible)==840
 choices=np.random.default_rng(SELECT_SEED).choice(len(eligible),100,replace=False);selected=[eligible[int(i)] for i in choices]
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'scenes/stanley_stht60039.xml').write_bytes((SOURCE/'scenes/stanley_stht60039.xml').read_bytes());(OUT/'fixed_home.json').write_bytes((SOURCE/'fixed_home.json').read_bytes())
 (OUT/'selected_failures.json').write_text(json.dumps(selected,indent=2));(OUT/'protocol.json').write_text(json.dumps({'source':str(SOURCE),'selected':100,'eligible':840,'selection_seed':SELECT_SEED,'selection':'Uniform random without replacement from all 840 clearance rejections; no filtering on alternative-angle feasibility.','angles_deg':list(range(0,360,15)),'ordering':'Smallest angular change first; stop at first full physical pick-and-place success. All tested failures retained.','diagnostic':'Also test static geometry on a 1-degree yaw grid, without IK; no claim of continuous impossibility from finite grid.','unchanged':['object XYZ','planner seed','15-degree fixed forward lean','16cm-right fixed chest home','600 IK iterations','48 starts per vertical orientation','5mm path waypoints','3cm whole-tool half-tote inset','0.90 reach limit','vertical slow final descent','black-handle midpoint grasp'],'training':'Not started'},indent=2))
 for name in ['retry_clearance_angles_100.py','study_uniform_1000_lean15.py','benchmark_digit.py','refined_pickup_workspace.py','digit_home_motion.py','pickup_workspace.py','screwdriver_grasp.py']:(OUT/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 done=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  futures=[pool.submit(run,r) for r in selected]
  for f in concurrent.futures.as_completed(futures):
   record=f.result();done.append(record)
   with (OUT/'results.jsonl').open('a') as fp:fp.write(json.dumps(record)+'\n')
   summary={'completed_locations':len(done),'selected_locations':100,'locations_with_geometry_valid_15deg_angle':sum(bool(r['geometry_valid_angles_15deg']) for r in done),'locations_with_geometry_valid_1deg_angle':sum(bool(r['geometry_valid_angles_1deg']) for r in done),'planning_recoveries':sum(r['planning_recovered'] for r in done),'pickup_recoveries':sum(r['pickup_recovered'] for r in done),'full_success_recoveries':sum(r['full_success_recovered'] for r in done),'angle_trials':sum(len(r['tests']) for r in done),'physical_executions':sum(t['motion_started'] for r in done for t in r['tests'])}
   (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
 (OUT/'complete.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
