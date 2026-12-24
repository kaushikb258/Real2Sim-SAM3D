"""Continue bounded screening rounds, then run and audit all 200 physical episodes."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import argparse,json,time,concurrent.futures,multiprocessing,subprocess,numpy as np
import study_screwdriver_angles as study
ROOT=Path(__file__).resolve().parents[1];NAME='digit_screwdriver_reach_margin_200';OUT=ROOT/'outputs'/NAME
SEED=2026123100

def main():
 p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);a=p.parse_args()
 while Path(f'/proc/{a.wait_pid}').exists():time.sleep(5)
 rng=np.random.default_rng(SEED);bins=np.tile(np.arange(12),16);bins=np.r_[bins,rng.choice(12,8,replace=False)];rng.shuffle(bins)
 scene=OUT/'scenes/stanley_stht60039.xml'
 for round_id in range(1,16):
  rows=[json.loads(l) for l in (OUT/'screened_spawns.jsonl').read_text().splitlines()];done={r['attempt'] for r in rows};missing=[i for i in range(200) if i not in done]
  if not missing:break
  print('Screening continuation',round_id,'remaining',len(missing),flush=True)
  with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=study.initialize,initargs=(str(scene),)) as pool:
   tasks=[(i,int(bins[i]),SEED+i,round_id*200) for i in missing]
   for row in pool.map(study.prepare_spawn,tasks,chunksize=1):
    row['screening_round']=round_id
    if 'screening_error' in row:
     with (OUT/'screening_errors.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
     print('Still searching angle bin',row['yaw_bin'],'attempt',row['attempt'],flush=True)
    else:
     with (OUT/'screened_spawns.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
     done.add(row['attempt']);print('Prepared',len(done),'/200',flush=True)
 else:raise RuntimeError('Screening budget exhausted; constraints were not relaxed.')
 cmd=[str(ROOT/'.sim-env/bin/python'),str(ROOT/'scripts/study_screwdriver_angles.py'),'--out',NAME,'--attempts','200','--seed',str(SEED),'--workers','8','--resume-screening']
 subprocess.run(cmd,cwd=ROOT,check=True)
 for script in ['audit_reach_margin_sampling.py','audit_screwdriver_study.py','verify_digit_successes.py']:
  subprocess.run([str(ROOT/'.sim-env/bin/python'),str(ROOT/'scripts'/script),'--run',NAME],cwd=ROOT,check=True)
 subprocess.run([str(ROOT/'.sam3d-env/bin/python'),str(ROOT/'scripts/plot_reach_margin_study.py'),'--run',NAME],cwd=ROOT,check=True)
 (OUT/'report_complete.json').write_text(json.dumps(dict(complete=True,episodes=200,audits_passed=True),indent=2));print('Study and reports complete',flush=True)
if __name__=='__main__':main()
