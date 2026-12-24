import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,concurrent.futures,multiprocessing,collections
import numpy as np
from scipy.spatial import ConvexHull
import benchmark_digit as b
from refined_pickup_workspace import screen_refined
from pickup_workspace import POLICY
from tote_layout import source_xy_bounds,TOTE_CENTERS,BASE_THICKNESS
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_refined_near_edge_5mm'
def init():
 global model,mesh,hull,minz
 _,model,mesh=b.build(b.ASSET);hull=mesh.vertices[ConvexHull(mesh.vertices[:,:2]).vertices,:2];minz=float(mesh.vertices[:,2].min())
def one(task):
 i,j,angle,x,y=task;yaw=np.deg2rad(angle);c,s=np.cos(yaw),np.sin(yaw);v=hull@np.array([[c,-s],[s,c]]).T;lo,hi=source_xy_bounds(.03);xy=np.array([x,y]);seed=2026122300+i*100000+j*1000+int(angle*2)
 spawn=dict(position=[x,y,float(TOTE_CENTERS['blue'][2]+BASE_THICKNESS-minz+.002)],quaternion_wxyz=[float(np.cos(yaw/2)),0,0,float(np.sin(yaw/2))]);row=dict(ix=i,iy=j,yaw_deg=angle,x=x,y=y,seed=seed,spawn=spawn)
 if np.any(v.min(0)+xy<lo) or np.any(v.max(0)+xy>hi):return dict(row,green=False,reason='boundary_clearance')
 e=b.Episode(model,mesh,b.ASSET,seed,spawn_override=spawn);return dict(row,**screen_refined(e))
def main():
 OUT.mkdir(exist_ok=False);lo,hi=source_xy_bounds(0);xe=np.linspace(lo[0],.40,25);ye=np.linspace(lo[1],hi[1],57);xs=(xe[:-1]+xe[1:])/2;ys=(ye[:-1]+ye[1:])/2
 tasks=[(i,j,float(a),float(x),float(y)) for i,x in enumerate(xs) for j,y in enumerate(ys) for a in np.arange(0.,360.,7.5)]
 (OUT/'protocol.json').write_text(json.dumps(dict(policy=POLICY,x_edges=xe.tolist(),y_edges=ye.tolist(),yaw_degrees=list(np.arange(0.,360.,7.5)),total_poses=len(tasks),ik_iterations=300,starts_per_vertical_orientation=24,plot_coordinates='horizontal=0.1648-worldY; vertical=worldX-0.45; scan vertical < -0.05 m',scope='5 mm near-edge grid planning-feasibility map; includes vertical descent/lift and fixed-home path, excludes contact-grasp validation. No dexterity rejection. Not a physical success boundary.'),indent=2))
 for name in ['map_refined_near_edge_5mm.py','refined_pickup_workspace.py','benchmark_digit.py','pickup_workspace.py']:(OUT/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 rows=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  futures=[pool.submit(one,t) for t in tasks]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();rows.append(r)
   with (OUT/'map.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   if len(rows)%120==0:
    summary=dict(completed=len(rows),total=len(tasks),green=sum(r['green'] for r in rows));(OUT/'progress.json').write_text(json.dumps(summary));print(summary,flush=True)
 summary=dict(completed=len(rows),total=len(tasks),green=sum(r['green'] for r in rows));(OUT/'complete.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
