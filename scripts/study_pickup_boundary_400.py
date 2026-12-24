"""400 spatially balanced attempts, retaining pre-motion rejections."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing,xml.etree.ElementTree as ET,collections
import numpy as np
import benchmark_digit as b
import study_screwdriver_angles as study
from pickup_workspace import screen,POLICY
from tote_layout import source_xy_bounds,TOTE_CENTERS,BASE_THICKNESS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_boundary_400'
def run(spawn):
 checks=[]
 for seed in spawn['screen_seeds']:
  s=dict(spawn,planner_seed=seed);e=b.Episode(study.model,study.mesh,b.ASSET,seed,spawn_override=s);check=screen(e);checks.append(dict(seed=seed,**check))
  if check['green']:
   s['pickup_workspace']=check
   result=study.run_one((s,str(OUT/b.ASSET/f"attempt_{spawn['attempt']:03d}")))
   result.update(motion_started=True,screen_checks=checks)
   (OUT/b.ASSET/f"attempt_{spawn['attempt']:03d}"/'result.json').write_text(json.dumps(result,indent=2))
   return result
 result=dict(attempt=spawn['attempt'],spawn=spawn,yaw_bin=spawn['yaw_bin'],success=False,motion_started=False,reason='screen_rejected',screen_checks=checks)
 folder=OUT/b.ASSET/f"attempt_{spawn['attempt']:03d}";folder.mkdir(parents=True);(folder/'result.json').write_text(json.dumps(result,indent=2))
 return result
def main():
 OUT.mkdir(exist_ok=True);(OUT/'scenes').mkdir(exist_ok=True);root,model,mesh=b.build(b.ASSET);scene=OUT/'scenes/stanley_stht60039.xml';ET.ElementTree(root).write(scene,encoding='unicode')
 from scipy.spatial import ConvexHull
 hullxy=mesh.vertices[ConvexHull(mesh.vertices[:,:2]).vertices,:2];minz=float(mesh.vertices[:,2].min())
 rng=np.random.default_rng(20261219400);lo,hi=source_xy_bounds(0);clo,chi=source_xy_bounds(.03);xe=np.linspace(lo[0],hi[0],21);ye=np.linspace(lo[1],hi[1],21);cells=[]
 # Equal effort per cell; geometry only. Reachability and previous successes never affect selection.
 for i in range(20):
  for j in range(20):
   options=[]
   for k in range(1200):
    xy=rng.uniform([xe[i],ye[j]],[xe[i+1],ye[j+1]]);yaw=rng.uniform(0,2*np.pi);c,s=np.cos(yaw),np.sin(yaw);v=hullxy@np.array([[c,-s],[s,c]]).T
    if np.any(v[:,:2].min(0)+xy<clo) or np.any(v[:,:2].max(0)+xy>chi):continue
    options.append(dict(position=[*xy,float(TOTE_CENTERS['blue'][2]+BASE_THICKNESS-minz+.002)],quaternion_wxyz=[float(np.cos(yaw/2)),0,0,float(np.sin(yaw/2))],yaw_deg=float(np.rad2deg(yaw)),yaw_bin=int(np.rad2deg(yaw)//30),cell=[i,j]))
    if len(options)==8:break
   if options:cells.append(options)
 rng.shuffle(cells);schedule=[]
 for k in range(8):
  for options in cells:
   if k>=len(options):continue
   s=options[k];idx=len(schedule);seed=20261219400+idx*10;s.update(attempt=idx,seed=seed,screen_seeds=[seed,seed+1],asset_id=b.ASSET);schedule.append(s)
   if len(schedule)==400:break
  if len(schedule)==400:break
 assert len(schedule)==400
 (OUT/'schedule.json').write_text(json.dumps(schedule,indent=2));(OUT/'protocol.json').write_text(json.dumps(dict(attempts=400,policy=POLICY,spatial_cells_with_geometry_valid_proposals=len(cells),grid=[20,20],sampling='Round-robin across geometry-valid cells, randomized XY and yaw; no reachability or success conditioning. Up to 1200 geometry proposals per cell, at most 8 retained. Equal cell allocation subject to geometry. Two planner seeds; never retry a physical failure.',interpretation='400 scheduled attempts, not necessarily 400 moving episodes. Planning rejections remain counted separately. No dexterity gate. No training.'),indent=2))
 for name in ['study_pickup_boundary_400.py','benchmark_digit.py','pickup_workspace.py']:(OUT/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 results=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=study.initialize,initargs=(str(scene),)) as pool:
  futures=[pool.submit(run,s) for s in schedule]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();results.append(r)
   with (OUT/'attempts.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary=dict(completed=len(results),planned=400,motion_started=sum(x['motion_started'] for x in results),successes=sum(x['success'] for x in results),screen_rejected=sum(not x['motion_started'] for x in results))
   (OUT/'summary.json').write_text(json.dumps(summary));print(summary,flush=True)
 (OUT/'complete.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
