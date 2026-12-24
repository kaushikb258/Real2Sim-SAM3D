import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,copy,concurrent.futures,multiprocessing,numpy as np
import retry_clearance_angles_100 as main
OUT=main.OUT

def one(record):
 record['fine_angle_tests']=[];angles=sorted(record['geometry_valid_angles_1deg'],key=lambda a:(abs((a-record['original_spawn']['yaw_deg']+180)%360-180),a));assert len(angles)<=76
 for idx,yaw in enumerate(angles,24):
  spawn=copy.deepcopy(record['original_spawn']);spawn['attempt']=record['source_attempt']*100+idx;spawn['yaw_deg']=yaw;a=np.deg2rad(yaw);spawn['quaternion_wxyz']=[float(np.cos(a/2)),0,0,float(np.sin(a/2))]
  result=main.study.run(spawn);result['source_attempt']=record['source_attempt'];result['original_yaw_deg']=record['original_spawn']['yaw_deg'];result['fine_grid_followup']=True
  folder=OUT/main.study.b.ASSET/f"attempt_{spawn['attempt']:04d}";(folder/'result.json').write_text(json.dumps(result,indent=2));record['tests'].append(result);record['fine_angle_tests'].append(yaw)
  if result['success']:break
 record['pickup_recovered']=any(t['pickup_verified'] for t in record['tests']);record['full_success_recovered']=any(t['success'] for t in record['tests']);record['planning_recovered']=any(t['planning']['green'] for t in record['tests']);(OUT/f"location_{record['source_attempt']:04d}.json").write_text(json.dumps(record,indent=2));return record

def run():
 rows=[json.loads(s) for s in (OUT/'results.jsonl').read_text().splitlines()];selected=[r for r in rows if not r['geometry_valid_angles_15deg'] and r['geometry_valid_angles_1deg']];(OUT/'phase1_results.jsonl').write_bytes((OUT/'results.jsonl').read_bytes());(OUT/'phase1_complete.json').write_bytes((OUT/'complete.json').read_bytes());protocol=json.loads((OUT/'protocol.json').read_text());protocol['fine_grid_followup']={'source_attempts':[r['source_attempt'] for r in selected],'rule':'For the four locations with no 15-degree geometry-valid yaw but valid 1-degree yaw, try their valid 1-degree angles in nearest-original order, stopping at first full success.'};(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=main.init) as pool:
  revised=list(pool.map(one,selected))
 byid={r['source_attempt']:r for r in revised};rows=[byid.get(r['source_attempt'],r) for r in rows];(OUT/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
 summary={'completed_locations':100,'selected_locations':100,'locations_with_geometry_valid_15deg_angle':sum(bool(r['geometry_valid_angles_15deg']) for r in rows),'locations_with_geometry_valid_1deg_angle':sum(bool(r['geometry_valid_angles_1deg']) for r in rows),'planning_recoveries':sum(r['planning_recovered'] for r in rows),'pickup_recoveries':sum(r['pickup_recovered'] for r in rows),'full_success_recoveries':sum(r['full_success_recovered'] for r in rows),'angle_trials':sum(len(r['tests']) for r in rows),'physical_executions':sum(t['motion_started'] for r in rows for t in r['tests']),'fine_grid_followup_locations':len(selected),'fine_grid_followup_recoveries':sum(r['full_success_recovered'] for r in revised)}
 for name in ['summary.json','complete.json']:(OUT/name).write_text(json.dumps(summary,indent=2))
 print(summary,flush=True)
if __name__=='__main__':run()
