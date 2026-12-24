"""One full physics attempt for each green grid candidate; no retries."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,numpy as np,concurrent.futures,multiprocessing
import benchmark_digit as b
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_green_zones'
def init():
 global model,mesh
 _,model,mesh=b.build(b.ASSET)
def run(row):
 e=b.Episode(model,mesh,b.ASSET,row['seed'],spawn_override=row['spawn']);r=e.execute();r.update(grid=row,spawn=row['spawn']);p=OUT/'validation'/f"x{row['ix']}_y{row['iy']}_yaw{int(row['yaw_deg'])}";p.mkdir(parents=True,exist_ok=False);(p/'result.json').write_text(json.dumps(r,indent=2))
 records=e.records
 np.savez_compressed(p/'trajectory.npz',time=[x[0] for x in records],qpos=[x[1] for x in records],qvel=[x[2] for x in records],actions=[x[3] for x in records],stage=[x[6] for x in records])
 return r
def main():
 rows=[json.loads(l) for l in (OUT/'map.jsonl').read_text().splitlines()];rows=[r for r in rows if r['green']];results=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  for r in pool.map(run,rows):
   results.append(r)
   with (OUT/'validation.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   print('validated',len(results),'/',len(rows),'success',sum(x['success'] for x in results),'reason',r['reason'],flush=True)
 (OUT/'validation_summary.json').write_text(json.dumps(dict(attempts=len(results),successes=sum(x['success'] for x in results)),indent=2))
if __name__=='__main__':main()
