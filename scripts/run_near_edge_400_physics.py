"""400 physical episodes from spatially balanced refined near-edge candidates."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing,collections,time,xml.etree.ElementTree as ET
import numpy as np
import benchmark_digit as b
ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'outputs/digit_pickup_refined_near_edge_5mm';OUT=ROOT/'outputs/digit_near_edge_400_physics'
def init():
 global model,mesh
 _,model,mesh=b.build(b.ASSET)
def run(task):
 attempt,row=task;seed=row['seed'];spawn=dict(row['spawn'],planner_seed=seed,yaw_deg=row['yaw_deg'],grid_cell=[row['ix'],row['iy']]);folder=OUT/b.ASSET/f'attempt_{attempt:03d}';folder.mkdir(parents=True)
 e=b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn);e.ik_max_iterations=300
 def selected(target,R):
  if np.linalg.norm(np.array(row['rotation'])-R)<1e-6 and np.linalg.norm(np.array(row['high'])-target)<1e-6:
   return dict(qpos=np.array(row['pregrasp_qpos']),position_error=0.,orientation_error=0.,penetration=0.,score=0.)
  return dict(qpos=e.d.qpos.copy(),position_error=999.,orientation_error=999.,penetration=999.,score=999.)
 e.pregrasp=selected;result=e.execute();result.update(attempt=attempt,spawn=spawn,source_cell=[row['ix'],row['iy']],yaw_deg=row['yaw_deg'],screen_max_extension=row['max_extension_ratio']);(folder/'result.json').write_text(json.dumps(result,indent=2));(folder/'scene.xml').symlink_to('../../scenes/stanley_stht60039.xml')
 r=e.records;np.savez_compressed(folder/'trajectory.npz',time=[x[0] for x in r],qpos=[x[1] for x in r],qvel=[x[2] for x in r],actions=[x[3] for x in r],actuator_controls=[x[5] for x in r],stage=[x[6] for x in r],contact_force_N=[x[7] for x in r],grasp_position=[x[8] for x in r])
 return result

def main():
 deadline=time.monotonic()+7200
 while not (SOURCE/'complete.json').exists():
  if time.monotonic()>deadline:raise TimeoutError('Waiting for near-edge scan')
  time.sleep(5)
 rows=[json.loads(l) for l in (SOURCE/'map.jsonl').read_text().splitlines()];green=[r for r in rows if r['green']];assert len(green)>=400, f'Only {len(green)} unique candidates; need more screening before 400 physical episodes'
 rng=np.random.default_rng(20261223400);groups=collections.defaultdict(list)
 for r in green:groups[tuple((r['ix'],r['iy']))].append(r)
 keys=sorted(groups);rng.shuffle(keys)
 for key in keys:groups[key].sort(key=lambda r:r['yaw_deg']);rng.shuffle(groups[key])
 schedule=[];k=0
 while len(schedule)<400:
  for key in keys:
   if k<len(groups[key]):schedule.append(groups[key][k])
   if len(schedule)==400:break
  k+=1
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();root,_,_=b.build(b.ASSET);ET.ElementTree(root).write(OUT/'scenes/stanley_stht60039.xml',encoding='unicode');(OUT/'schedule.json').write_text(json.dumps(schedule,indent=2));(OUT/'protocol.json').write_text(json.dumps(dict(episodes=400,source=str(SOURCE),sampling='Round robin across all available feasible XY cells, randomized orientation order within cell, no duplicate XY/yaw and no replacement of physical failures.',scope='All poses below plot vertical -0.05 m. Each is initialized at fixed chest home and physically executed with the exact refined candidate. Planning rejects are not counted toward these 400 episodes.',available_green_poses=len(green),available_green_cells=len(groups),selected_cells=len({(r['ix'],r['iy']) for r in schedule}),ik_iterations=300,training='Not started'),indent=2))
 for name in ['run_near_edge_400_physics.py','benchmark_digit.py','refined_pickup_workspace.py','digit_home_motion.py','screwdriver_grasp.py']:(OUT/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 results=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  futures=[pool.submit(run,(i,r)) for i,r in enumerate(schedule)]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();results.append(r)
   with (OUT/'attempts.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary=dict(completed=len(results),planned=400,successes=sum(r['success'] for r in results),home_transit_completed=sum(r['home_to_pregrasp_executed'] for r in results),reasons=dict(collections.Counter(r['reason'] for r in results)));(OUT/'summary.json').write_text(json.dumps(summary));print(summary,flush=True)
 (OUT/'complete.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
