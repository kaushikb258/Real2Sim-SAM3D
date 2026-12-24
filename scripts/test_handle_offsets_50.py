"""Matched-pose test: shift only the black-handle target along the tool axis."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing,xml.etree.ElementTree as ET
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
import benchmark_digit as b
import refined_pickup_workspace as refined
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_handle_offset_failures_50';ORIGINAL_GRASP=b.grasp_local

def init():
 global model,mesh
 _,model,mesh=b.build(b.ASSET)
def set_offset(offset):
 def shifted(aid,mesh):
  g=ORIGINAL_GRASP(aid,mesh).copy()
  if aid==b.ASSET:g[0]+=offset
  return g
 b.grasp_local=shifted;refined.grasp_local=shifted

def run(old):
 attempt=old['attempt'];spawn=old['spawn'];seed=old['seed'];folder=OUT/f'attempt_{attempt:04d}';folder.mkdir();result=dict(source_attempt=attempt,spawn=spawn,seed=seed,baseline=None,offset_tests=[])
 try:
  set_offset(0.);e=b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn);baseline=refined.screen_refined(e,starts=48,iterations=600,path_step=.005);result['baseline']=baseline
  sign=1 if attempt%2==0 else -1
  for offset in [sign*.005,-sign*.005,sign*.010,-sign*.010]:
   set_offset(offset);e=b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn);check=refined.screen_refined(e,starts=48,iterations=600,path_step=.005);item=dict(offset_m=offset,planning=check,physical=None,pickup_verified=False);result['offset_tests'].append(item)
   if not check['green']:continue
   e=b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn);e.ik_max_iterations=600
   def selected(target,R):
    if np.linalg.norm(np.array(check['rotation'])-R)<1e-6 and np.linalg.norm(np.array(check['high'])-target)<1e-6:
     d=mujoco.MjData(model);d.qpos[:]=check['pregrasp_qpos'];mujoco.mj_forward(model,d);pe=float(np.linalg.norm(d.site_xpos[e.site]-target));re=float(Rotation.from_matrix(R@d.site_xmat[e.site].reshape(3,3).T).magnitude())
     return dict(qpos=np.array(check['pregrasp_qpos']),position_error=pe,orientation_error=re,penetration=0.,score=pe+.15*re)
    return dict(qpos=e.d.qpos.copy(),position_error=999.,orientation_error=999.,penetration=999.,score=999.)
   e.pregrasp=selected;physical=e.execute();item['physical']=physical;item['pickup_verified']=bool(physical.get('handle_grasp_established') and physical.get('hold_fraction',0)>=.8 and any(s['stage']=='hold' for s in physical.get('stages',[])))
   sub=folder/f'offset_{offset:+.3f}';sub.mkdir();(sub/'result.json').write_text(json.dumps(dict(physical,spawn=spawn,offset_m=offset,source_attempt=attempt),indent=2));(sub/'scene.xml').symlink_to('../../scene.xml');r=e.records;np.savez_compressed(sub/'trajectory.npz',time=[x[0] for x in r],qpos=[x[1] for x in r],qvel=[x[2] for x in r],actions=[x[3] for x in r],actuator_controls=[x[5] for x in r],stage=[x[6] for x in r],contact_force_N=[x[7] for x in r],grasp_position=[x[8] for x in r])
   if physical['success']:break
  result['pickup_recovered']=bool(not baseline['green'] and any(t['pickup_verified'] for t in result['offset_tests']));result['full_success_recovered']=bool(not baseline['green'] and any(t['physical'] and t['physical']['success'] for t in result['offset_tests']));(folder/'result.json').write_text(json.dumps(result,indent=2));return result
 finally:b.grasp_local=ORIGINAL_GRASP;refined.grasp_local=ORIGINAL_GRASP

def main():
 rows=[json.loads(l) for l in (ROOT/'outputs/digit_uniform_xy_1000/attempts.jsonl').read_text().splitlines()];eligible=sorted([r for r in rows if not r['motion_started'] and r['planning']['reason']=='all_candidates_rejected'],key=lambda r:r['attempt']);rng=np.random.default_rng(202612250050);indices=rng.choice(len(eligible),50,replace=False);chosen=[eligible[int(i)] for i in indices]
 OUT.mkdir(exist_ok=False);root,_,_=b.build(b.ASSET);ET.ElementTree(root).write(OUT/'scene.xml',encoding='unicode');(OUT/'fixed_home.json').write_bytes((ROOT/'scene/digit_v4/fixed_home.json').read_bytes());(OUT/'selected_failures.json').write_text(json.dumps(chosen,indent=2));(OUT/'protocol.json').write_text(json.dumps(dict(selected=50,eligible=len(eligible),selection_seed=202612250050,selection='Uniform random subset of clearance-valid planner rejections from uniform1000 study. No changed object pose or planner seed.',offsets_m=[-.005,.005,-.01,.01],ordering='Nearest offsets first; alternate sign order by source attempt parity. Stop at first full-task success, retaining every tested failure.',grasp_target_local_x_range_m=[.038,.058],handle_contact_roi_unchanged_m=[[.025,-.016,-.016],[.073,.016,.016]],planner=dict(ik_iterations=600,starts_per_orientation=48,path_step_m=.005),unchanged='Fixed body/home, vertical descent, slow final approach, collision/reach/clearance thresholds and black-handle contact checks. No extra dexterity constraint.',training='Not started'),indent=2))
 for name in ['test_handle_offsets_50.py','refined_pickup_workspace.py','benchmark_digit.py','screwdriver_grasp.py']:(OUT/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 results=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  futures=[pool.submit(run,r) for r in chosen]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();results.append(r)
   with (OUT/'results.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary=dict(completed=len(results),planned=50,baseline_rejections=sum(not r['baseline']['green'] for r in results),planning_recoveries=sum(any(t['planning']['green'] for t in r['offset_tests']) and not r['baseline']['green'] for r in results),pickup_recoveries=sum(r['pickup_recovered'] for r in results),full_task_recoveries=sum(r['full_success_recovered'] for r in results),offset_tests=sum(len(r['offset_tests']) for r in results),physical_executions=sum(t['physical'] is not None for r in results for t in r['offset_tests']));(OUT/'summary.json').write_text(json.dumps(summary));print(summary,flush=True)
 (OUT/'complete.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
