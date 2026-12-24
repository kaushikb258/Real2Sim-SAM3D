"""Map yaw-conditioned pickup screening and validate selected candidates physically."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,numpy as np,concurrent.futures,multiprocessing
import benchmark_digit as b
from pickup_workspace import screen,POLICY
from tote_layout import source_xy_bounds,TOTE_CENTERS,BASE_THICKNESS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_green_zones'
def init():
 global model,mesh
 _,model,mesh=b.build(b.ASSET)
def one(item):
 ix,iy,angle,x,y=item;yaw=np.deg2rad(angle);c,s=np.cos(yaw),np.sin(yaw);v=mesh.vertices@np.array([[c,-s,0],[s,c,0],[0,0,1]]).T;lo,hi=source_xy_bounds(.03);xy=np.array([x,y]);seed=2026122900+ix*1000+iy*100+int(angle)
 spawn=dict(position=[x,y,float(TOTE_CENTERS['blue'][2]+BASE_THICKNESS-v[:,2].min()+.002)],quaternion_wxyz=[float(np.cos(yaw/2)),0,0,float(np.sin(yaw/2))])
 row=dict(ix=ix,iy=iy,yaw_deg=angle,x=x,y=y,seed=seed,spawn=spawn)
 if np.any(v[:,:2].min(0)+xy<lo) or np.any(v[:,:2].max(0)+xy>hi):return dict(row,green=False,reason='boundary_clearance')
 e=b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn);return dict(row,**screen(e))
def main():
 OUT.mkdir(parents=True,exist_ok=False)
 xs=np.linspace(.35,.55,6);ys=np.linspace(-.035,.095,5);tasks=[(i,j,float(a),float(x),float(y)) for i,x in enumerate(xs) for j,y in enumerate(ys) for a in range(15,360,30)]
 (OUT/'policy.json').write_text(json.dumps(dict(policy=POLICY,xs=xs.tolist(),ys=ys.tolist(),description='Candidate green zones from planning checks; not guaranteed physical success. Extension is shoulder-to-wrist chord divided by upper/lower arm segment sum, not percentage of manufacturer maximum reach.'),indent=2))
 with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  rows=[]
  for row in pool.map(one,tasks,chunksize=1):
   rows.append(row)
   with (OUT/'map.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   if len(rows)%12==0:print('mapped',len(rows),'/',len(tasks),'green',sum(r['green'] for r in rows),flush=True)
 (OUT/'complete.json').write_text(json.dumps(dict(mapped=len(rows),green=sum(r['green'] for r in rows)),indent=2))
if __name__=='__main__':main()
