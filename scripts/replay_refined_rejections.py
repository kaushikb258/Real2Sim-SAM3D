import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing,collections
import numpy as np
import benchmark_digit as b
from pickup_workspace import screen
from refined_pickup_workspace import screen_refined
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_refined_matched_replay'
def init():
 global model,mesh
 _,model,mesh=b.build(b.ASSET)
def run(row):
 seed=row['screen_checks'][0]['seed'];spawn=dict(row['spawn'],planner_seed=seed);folder=OUT/f"attempt_{row['attempt']:03d}";folder.mkdir()
 old=screen(b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn));new=screen_refined(b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn));result=dict(attempt=row['attempt'],spawn=spawn,old_screen=old,new_screen=new,physical=None)
 if new['green']:
  e=b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn);e.ik_max_iterations=300
  def selected(target,R):
   if np.linalg.norm(np.array(new['rotation'])-R)<1e-6 and np.linalg.norm(np.array(new['high'])-target)<1e-6:
    return dict(qpos=np.array(new['pregrasp_qpos']),position_error=0.,orientation_error=0.,penetration=0.,score=0.)
   return dict(qpos=e.d.qpos.copy(),position_error=999.,orientation_error=999.,penetration=999.,score=999.)
  e.pregrasp=selected;result['physical']=e.execute()
  r=e.records
  np.savez_compressed(folder/'trajectory.npz',time=[x[0] for x in r],qpos=[x[1] for x in r],qvel=[x[2] for x in r],actions=[x[3] for x in r],actuator_controls=[x[5] for x in r],stage=[x[6] for x in r],contact_force_N=[x[7] for x in r],grasp_position=[x[8] for x in r])
 (folder/'result.json').write_text(json.dumps(result,indent=2));return result

def main():
 OUT.mkdir(exist_ok=False);rows=[json.loads(l) for l in (ROOT/'outputs/digit_pickup_boundary_400/attempts.jsonl').read_text().splitlines()];rows=sorted([r for r in rows if not r['motion_started']],key=lambda r:r['attempt']);chosen=[]
 for reason,n in [('near_extension',8),('vertical_plan_or_collision',8),('pickup_path_collision',4),('pickup_path_ik',3),('home_path_not_found',1)]:
  chosen.extend([r for r in rows if r['screen_checks'][0]['reason']==reason][:n])
 (OUT/'protocol.json').write_text(json.dumps(dict(source='digit_pickup_boundary_400',selection='First attempt IDs per prior rejection category: 8 reach, 8 vertical plan, 4 collision, 3 path IK, up to 1 home path. No success-based selection.',attempts=[r['attempt'] for r in chosen],comparison='Identical spawn and first planner seed; replay baseline screen; refined search; physical execution of refined candidates without replacing failures.',unchanged='Scene, fixed home, vertical grasp, central black handle, reach <=0.90, 3 cm clearance; no dexterity gate.'),indent=2))
 results=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  futures=[pool.submit(run,r) for r in chosen]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();results.append(r)
   with (OUT/'results.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary=dict(completed=len(results),total=len(chosen),baseline_passes=sum(x['old_screen']['green'] for x in results),refined_passes=sum(x['new_screen']['green'] for x in results),physical_successes=sum(bool(x['physical'] and x['physical']['success']) for x in results));(OUT/'progress.json').write_text(json.dumps(summary));print(summary,'attempt',r['attempt'],'physical',r['physical']['reason'] if r['physical'] else None,flush=True)
 (OUT/'complete.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
