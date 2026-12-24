"""Predeclared 200-attempt full-yaw study: fixed home, centered handle only."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,argparse,hashlib,copy,multiprocessing,concurrent.futures
import numpy as np
from screwdriver_grasp import SOURCE_CLEARANCE_M
from pickup_workspace import sample_green,POLICY
ROOT=Path(__file__).resolve().parents[1]
def initialize(scene_path):
 global bench,model,mesh,screening_ledger
 import benchmark_digit as bench
 screening_ledger=Path(scene_path).parent.parent/'screened_spawns.jsonl'
 import mujoco
 model=mujoco.MjModel.from_xml_path(scene_path);mesh=bench.base.trimesh.load(ROOT/'assets'/bench.ASSET/'reconstruction/mesh_metric.glb',force='mesh')
def run_one(task):
 spawn,folder=task;folder=Path(folder);folder.mkdir(parents=True)
 bench.propose=lambda seed,aid:copy.deepcopy(spawn)
 trial=bench.Episode(model,mesh,bench.ASSET,spawn['seed'],spawn_override=spawn)
 result=trial.execute();result.update(attempt=spawn['attempt'],spawn=spawn,yaw_bin=spawn['yaw_bin'],initial_yaw_deg=spawn['yaw_deg'])
 (folder/'result.json').write_text(json.dumps(result,indent=2));(folder/'scene.xml').symlink_to(Path(model_scene_path(folder)))
 if trial.records:
  r=trial.records;np.savez_compressed(folder/'trajectory.npz',time=[x[0] for x in r],qpos=[x[1] for x in r],qvel=[x[2] for x in r],actions=[x[3] for x in r],actuator_controls=[x[5] for x in r],stage=[x[6] for x in r],contact_force_N=[x[7] for x in r],grasp_position=[x[8] for x in r])
 return result
def model_scene_path(folder):return folder.parent.parent/'scenes/stanley_stht60039.xml'
def prepare_spawn(task):
 i,bin_id,seed,*extra=task
 draw_offset=extra[0] if extra else 0
 anchors=[]
 ledger=screening_ledger
 if draw_offset>=600 and ledger.exists():
  for line in ledger.read_text().splitlines():
   try:row=json.loads(line)
   except json.JSONDecodeError:continue
   if row['yaw_bin']==bin_id:anchors.append(row)
 from tote_layout import source_xy_bounds,TOTE_CENTERS,BASE_THICKNESS
 def proposal(draw_seed):
  local_rng=np.random.default_rng(draw_seed)
  yaw_deg=float(local_rng.uniform(30*bin_id,30*(bin_id+1)));yaw=np.deg2rad(yaw_deg);c,s=np.cos(yaw),np.sin(yaw);R=np.array([[c,-s,0],[s,c,0],[0,0,1]]);v=mesh.vertices@R.T;lo,hi=source_xy_bounds(SOURCE_CLEARANCE_M);lo-=v[:,:2].min(0);hi-=v[:,:2].max(0);assert np.all(lo<hi)
  # Later rounds concentrate proposals near the reachable side; retain uniform support.
  anchor=anchors[int(local_rng.integers(len(anchors)))] if anchors and local_rng.random()<.8 else None
  biased=draw_offset>0 and local_rng.random()<.8
  fraction=np.array([local_rng.beta(1.,20.),local_rng.beta(2.,5.)]) if biased else local_rng.random(2)
  xy=lo+fraction*(hi-lo)
  if anchor is not None:xy=np.clip(np.array(anchor['position'][:2])+local_rng.normal(0,.004,2),lo+.0005,hi-.0005)
  planner_seed=anchor.get('planner_seed',anchor['seed']) if anchor else draw_seed
  z=TOTE_CENTERS['blue'][2]+BASE_THICKNESS-v[:,2].min()+.002
  return dict(planner_seed=planner_seed,anchor_attempt=(anchor['attempt'] if anchor else None),proposal_distribution=('80% local jitter around accepted same-bin anchors, remainder reach-biased/uniform' if anchors else '80% low-X/low-Y beta mixture + 20% uniform' if draw_offset>0 else 'uniform'),proposal_was_biased=bool(biased),attempt=i,seed=seed,asset_id=bench.ASSET,yaw_bin=int(bin_id),yaw_deg=yaw_deg,position=[*xy.tolist(),float(z)],quaternion_wxyz=[float(np.cos(yaw/2)),0,0,float(np.sin(yaw/2))],source_clearance_m=SOURCE_CLEARANCE_M,xy_sampling='random proposals inside whole-tool inset bounds; later rounds favor the reachable side; conditioned on pickup workspace screening')
 try:return sample_green(model,mesh,bench.ASSET,seed+draw_offset*100003,proposal,max_draws=200)
 except ValueError as exc:return dict(attempt=i,yaw_bin=int(bin_id),screening_error=str(exc))
def main():
 import benchmark_digit as b
 import xml.etree.ElementTree as E
 from tote_layout import source_xy_bounds,TOTE_CENTERS,BASE_THICKNESS
 p=argparse.ArgumentParser();p.add_argument('--out',default='digit_screwdriver_angles_200');p.add_argument('--attempts',type=int,default=200);p.add_argument('--seed',type=int,default=2026122600);p.add_argument('--workers',type=int,default=4);p.add_argument('--resume-screening',action='store_true');a=p.parse_args();out=ROOT/'outputs'/a.out;out.mkdir(parents=True,exist_ok=a.resume_screening);(out/'scenes').mkdir(exist_ok=a.resume_screening)
 if (out/'attempts.jsonl').exists():raise ValueError('Refusing to overwrite physical episodes')
 root,screen_model,mesh=b.build(b.ASSET);scene=out/'scenes'/f'{b.ASSET}.xml';E.ElementTree(root).write(scene,encoding='unicode')
 rng=np.random.default_rng(a.seed);bins=np.tile(np.arange(12),a.attempts//12);bins=np.r_[bins,rng.choice(12,a.attempts%12,replace=False)];rng.shuffle(bins);schedule=[]
 if a.resume_screening and (out/'screened_spawns.jsonl').exists():schedule=[json.loads(line) for line in (out/'screened_spawns.jsonl').read_text().splitlines()]
 completed={r['attempt'] for r in schedule};screen_errors=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(str(scene),)) as pool:
  futures={pool.submit(prepare_spawn,(i,int(bin_id),a.seed+i)):i for i,bin_id in enumerate(bins) if i not in completed}
  for future in concurrent.futures.as_completed(futures):
   row=future.result()
   if 'screening_error' in row:
    screen_errors.append(row)
    with (out/'screening_errors.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print('screening exhausted',row,flush=True);continue
   schedule.append(row)
   with (out/'screened_spawns.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   print('screened spawn',len(schedule),'/',a.attempts,'draws',row['pickup_workspace']['proposal_draws'],flush=True)
 if screen_errors:
  (out/'screening_incomplete.json').write_text(json.dumps(dict(accepted=len(schedule),planned=a.attempts,errors=screen_errors),indent=2))
  print('Screening incomplete; no constraints relaxed and no physical batch started.',flush=True);return
 schedule.sort(key=lambda row:row['attempt'])
 (out/'schedule.json').write_text(json.dumps(schedule,indent=2))
 sources=['benchmark_digit.py','digit_home_motion.py','screwdriver_grasp.py','study_screwdriver_angles.py','tote_layout.py','pickup_workspace.py']
 for name in sources:(out/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 (out/'fixed_home.json').write_bytes((ROOT/'scene/digit_v4/fixed_home.json').read_bytes())
 protocol=dict(pickup_workspace_policy=POLICY,source_clearance_m=SOURCE_CLEARANCE_M,attempts=a.attempts,seed=a.seed,angle_bins_degrees=list(range(0,361,30)),angle_definition='yaw of tool local +X (toward black handle), CCW from world +X viewed from above; initial roll/pitch zero',sampling='balanced yaw-bin targets; random XY/yaw proposals conditioned on clearance, vertical pickup path, extension and home-path screening; later screening rounds favor low-X/low-Y and accepted same-bin anchor neighborhoods (4 mm XY jitter); random yaw proposals remain within each full bin; planner seeds vary with proposals and are preserved for execution; joint-margin/Jacobian metrics are diagnostic only; rejected proposal counts logged; not an unbiased workspace success estimate',start='identical fixed home; collision-checked actuator-driven path to pregrasp',grasp='center black handle; force-bearing gripper contacts restricted to central handle region',success='full physical home-to-pick-and-place; all IK/path/grasp/placement failures counted; no replacement trials',training='NOT started; explicit user confirmation required',sources_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in sources})
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));results=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(str(scene),)) as pool:
  futures={pool.submit(run_one,(row,str(out/b.ASSET/f"attempt_{row['attempt']:03d}"))):row for row in schedule}
  for future in concurrent.futures.as_completed(futures):
   result=future.result();results.append(result)
   with (out/'attempts.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
   summary=dict(completed=len(results),planned=a.attempts,successes=sum(x['success'] for x in results));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,'attempt',result['attempt'],result['reason'],flush=True)
 (out/'complete.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
