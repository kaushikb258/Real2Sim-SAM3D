"""Extend the audited angle-only experiment to the full 840 rejected locations."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing
import retry_clearance_angles_100 as base
import refine_clearance_angle_gaps as fine
ROOT=Path(__file__).resolve().parents[1];SOURCE=base.SOURCE;PREVIOUS=ROOT/'outputs/digit_clearance_angle_retries_100';OUT=ROOT/'outputs/digit_clearance_angle_retries_840'
def init():
 base.OUT=OUT;fine.OUT=OUT;base.init()
def run(old):
 r=base.run(old)
 if not r['geometry_valid_angles_15deg'] and r['geometry_valid_angles_1deg']:r=fine.one(r)
 return r

def summary(rows):
 return {'completed_locations':len(rows),'selected_locations':840,'reused_locations':sum('reused_from' in r for r in rows),'new_completed_locations':sum('reused_from' not in r for r in rows),'locations_with_geometry_valid_15deg_angle':sum(bool(r['geometry_valid_angles_15deg']) for r in rows),'locations_with_geometry_valid_1deg_angle':sum(bool(r['geometry_valid_angles_1deg']) for r in rows),'planning_recoveries':sum(r['planning_recovered'] for r in rows),'pickup_recoveries':sum(r['pickup_recovered'] for r in rows),'full_success_recoveries':sum(r['full_success_recovered'] for r in rows),'angle_trials':sum(len(r['tests']) for r in rows),'physical_executions':sum(t['motion_started'] for r in rows for t in r['tests']),'fine_grid_followup_locations':sum('fine_angle_tests' in r for r in rows),'fine_grid_followup_recoveries':sum(bool(r.get('fine_angle_tests')) and r['full_success_recovered'] for r in rows)}

def main():
 rows=[json.loads(s) for s in (SOURCE/'attempts.jsonl').read_text().splitlines()];eligible=sorted([r for r in rows if r['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance']],key=lambda r:r['attempt']);assert len(eligible)==840
 reused=[json.loads(s) for s in (PREVIOUS/'results.jsonl').read_text().splitlines()];assert len(reused)==100
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/base.study.b.ASSET).mkdir()
 for rel in ['scenes/stanley_stht60039.xml','fixed_home.json']:
  assert (SOURCE/rel).read_bytes()==(PREVIOUS/rel).read_bytes();(OUT/rel).write_bytes((SOURCE/rel).read_bytes())
 old_ids={r['source_attempt'] for r in reused};remaining=[r for r in eligible if r['attempt'] not in old_ids];assert len(remaining)==740
 (OUT/'selected_failures.json').write_text(json.dumps(eligible,indent=2));protocol=json.loads((PREVIOUS/'protocol.json').read_text());protocol.update(selected=840,selection='All 840 clearance-rejected starts from the leaned 1000-start study; 100 previously audited results reused unchanged and 740 newly tested.',reused_source=str(PREVIOUS),new_locations=740);protocol.pop('selection_seed',None);protocol['fine_grid_followup']={'rule':'At locations with no valid angle on the 15-degree grid but a valid angle on the 1-degree geometry grid, test all valid 1-degree angles in nearest-original order until full success.'};(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 for r in reused:
  r['reused_from']=str(PREVIOUS);(OUT/f"location_{r['source_attempt']:04d}.json").write_text(json.dumps(r,indent=2))
  for t in r['tests']:
   rel=Path(base.study.b.ASSET)/f"attempt_{t['attempt']:04d}";(OUT/rel).symlink_to(PREVIOUS/rel,target_is_directory=True)
 for name in ['retry_clearance_angles_840.py','retry_clearance_angles_100.py','refine_clearance_angle_gaps.py','study_uniform_1000_lean15.py','benchmark_digit.py','refined_pickup_workspace.py','digit_home_motion.py','pickup_workspace.py','screwdriver_grasp.py']:(OUT/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 done=reused.copy();(OUT/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in done));(OUT/'summary.json').write_text(json.dumps(summary(done),indent=2));print(summary(done),flush=True)
 with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  futures=[pool.submit(run,r) for r in remaining]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();done.append(r)
   with (OUT/'results.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   s=summary(done);(OUT/'summary.json').write_text(json.dumps(s,indent=2))
   if len(done)%20==0 or len(done)==840:print(s,flush=True)
 (OUT/'complete.json').write_text(json.dumps(summary(done),indent=2))
if __name__=='__main__':main()
