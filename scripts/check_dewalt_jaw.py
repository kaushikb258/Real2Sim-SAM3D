"""Six diagnostic tests: three external jaw/head sections at two recorded poses."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil
from pathlib import Path
import numpy as np
import study_other_tools_2000 as base
ROOT=base.ROOT;OUT=ROOT/'outputs/digit_dewalt_jaw_diagnostic';SOURCE=ROOT/'outputs/digit_other_tools_2000';AID='dewalt_dwht82821'
def main():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();base.OUT=OUT
 shutil.copy2(SOURCE/'fixed_home.json',OUT/'fixed_home.json');shutil.copy2(SOURCE/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml')
 mesh=base.b.base.trimesh.load(ROOT/'assets'/AID/'reconstruction/mesh_metric.glb',force='mesh');v=mesh.vertices;candidates=[]
 for x in [-.105,-.095,-.085]:
  slab=v[np.abs(v[:,0]-x)<.004];p=(slab.min(0)+slab.max(0))/2;p[0]=x;region=v[np.abs(v[:,0]-x)<.022]
  candidates.append(dict(label=f'external_jaw_x_{x}',target=p.tolist(),low=[x-.022,float(region[:,1].min()-.003),float(v[:,2].min()-.003)],high=[x+.022,float(region[:,1].max()+.003),float(v[:,2].max()+.003)],section_width_m=float(np.ptp(slab[:,1])),section_thickness_m=float(np.ptp(slab[:,2]))))
 (OUT/'grasp_annotations.json').write_text(json.dumps({AID:dict(candidates=candidates)},indent=2))
 schedule=json.loads((SOURCE/'schedule.json').read_text());results=[]
 (OUT/'protocol.json').write_text(json.dumps(dict(poses=[178,199],jaw_x_targets=[-.105,-.095,-.085],opening='Baseline .4 rad during descent; closure unchanged. Isolated jaw-target diagnostic, no handle contact permitted.',limits='Same vertical descent, floor clearance, force, IK and robot pose as baseline.'),indent=2))
 for aid in [178,199]:
  for ci in range(3):
   r=base.candidate_run(AID,schedule[aid],ci);results.append(r)
   (OUT/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(dict(attempt=aid,candidate=ci,reason=r['reason'],motion=r['motion_started'],pickup=r['pickup_verified'],success=r['success'],planning_rejections=r['planning'].get('rejected_candidates'))),flush=True)
 (OUT/'complete.json').write_text(json.dumps(dict(trials=len(results),physical=sum(r['motion_started'] for r in results),pickups=sum(r['pickup_verified'] for r in results),successes=sum(r['success'] for r in results)),indent=2))
if __name__=='__main__':main()
