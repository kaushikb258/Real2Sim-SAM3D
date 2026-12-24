"""Spatially balanced pickup-feasibility map; no adaptive spawn sampling."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing,collections
import numpy as np
import map_pickup_workspace as old
from pickup_workspace import POLICY,screen
from tote_layout import source_xy_bounds,TOTE_CENTERS,BASE_THICKNESS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_near_edge'
def one(task):
 i,j,angle,x,y=task
 yaw=np.deg2rad(angle);c,s=np.cos(yaw),np.sin(yaw);v=old.mesh.vertices@np.array([[c,-s,0],[s,c,0],[0,0,1]]).T
 lo,hi=source_xy_bounds(.03);xy=np.array([x,y]);spawn=dict(position=[x,y,float(TOTE_CENTERS['blue'][2]+BASE_THICKNESS-v[:,2].min()+.002)],quaternion_wxyz=[float(np.cos(yaw/2)),0,0,float(np.sin(yaw/2))])
 row=dict(ix=i,iy=j,yaw_deg=angle,x=x,y=y,spawn=spawn)
 if np.any(v[:,:2].min(0)+xy<lo) or np.any(v[:,:2].max(0)+xy>hi):return dict(row,green=False,reason='boundary_clearance',trials=[])
 trials=[]
 for k in range(2):
  seed=2026122100+i*100000+j*1000+int(angle)*2+k
  e=old.b.Episode(old.model,old.mesh,old.b.ASSET,seed,spawn_override=spawn)
  check=screen(e);trials.append(dict(seed=seed,**check))
 return dict(row,green=any(t['green'] for t in trials),reason='screen_pass' if any(t['green'] for t in trials) else trials[-1]['reason'],trials=trials)
def main():
 OUT.mkdir(exist_ok=False)
 lo,hi=source_xy_bounds(0)
 # Centers of equal-area cells cover the entire permitted half, including boundary exclusions.
 xe=np.linspace(lo[0],.40,13);ye=np.linspace(lo[1],hi[1],29);xs=(xe[:-1]+xe[1:])/2;ys=(ye[:-1]+ye[1:])/2
 tasks=[(i,j,float(a),float(x),float(y)) for i,x in enumerate(xs) for j,y in enumerate(ys) for a in range(0,360,15)]
 protocol=dict(policy=POLICY,x_edges=xe.tolist(),y_edges=ye.tolist(),xs=xs.tolist(),ys=ys.tolist(),yaw_degrees=list(range(0,360,15)),planner_seeds_per_clearance_valid_pose=2,total_poses=len(tasks),plot_coordinate_definition='Plot horizontal=0.1648-worldY; vertical=worldX-0.45. This run covers vertical < -0.05 m.',meaning='Green means at least one of two planner seeds passes at this exact XY/yaw; red means both reject or whole-tool clearance fails. This is planning feasibility, not physical success or proof of impossibility. No dexterity gate. No adaptive sampling. Cell boundaries are approximate at grid resolution.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 for name in ['map_pickup_near_edge.py','pickup_workspace.py']:(OUT/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=old.init) as pool:
  futures=[pool.submit(one,t) for t in tasks];rows=[]
  for f in concurrent.futures.as_completed(futures):
   row=f.result();rows.append(row)
   with (OUT/'map.jsonl').open('a') as fp:fp.write(json.dumps(row)+'\n')
   if len(rows)%48==0:
    summary=dict(completed=len(rows),total=len(tasks),green=sum(r['green'] for r in rows));(OUT/'progress.json').write_text(json.dumps(summary));print(summary,flush=True)
 summary=dict(completed=len(rows),total=len(tasks),green=sum(r['green'] for r in rows),reasons=dict(collections.Counter(r['reason'] for r in rows)))
 (OUT/'complete.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
