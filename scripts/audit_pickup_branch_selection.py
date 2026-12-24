"""Compare existing choice with the other vertical gripper orientation, same pose/seed."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing
import numpy as np
import benchmark_digit as b
from pickup_workspace import screen
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/pickup_planner_audit'
def init():
 global m,mesh
 _,m,mesh=b.build(b.ASSET)
def one(row):
 seed=row['screen_checks'][0]['seed'];spawn=dict(row['spawn'],planner_seed=seed)
 e=b.Episode(m,mesh,b.ASSET,seed,spawn_override=spawn);original=screen(e);results=[]
 for choose in [0,1]:
  e=b.Episode(m,mesh,b.ASSET,seed,spawn_override=spawn);call=[0];orig=e.pregrasp
  def forced(target,R):
   sol=orig(target,R);idx=call[0];call[0]+=1;sol=dict(sol);sol['score']=float(idx!=choose)*1e6;return sol
  e.pregrasp=forced;check=screen(e);results.append(dict(orientation=choose,**check))
 return dict(attempt=row['attempt'],spawn=spawn,original=original,orientations=results)
def main():
 OUT.mkdir(exist_ok=True);rows=[json.loads(l) for l in (ROOT/'outputs/digit_pickup_boundary_400/attempts.jsonl').read_text().splitlines()];rr=[r for r in rows if not r['motion_started'] and r['screen_checks'][0]['reason']=='near_extension'];rr=sorted(rr,key=lambda r:r['attempt'])[:24];results=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  for r in pool.map(one,rr):
   results.append(r);print(r['attempt'],r['original']['reason'],[(x['orientation'],x['reason']) for x in r['orientations']],flush=True)
 (OUT/'orientation_selection.json').write_text(json.dumps(results,indent=2));print('rescued',sum(not r['original']['green'] and any(c['green'] for c in r['orientations']) for r in results),'/',len(results),flush=True)
if __name__=='__main__':main()
