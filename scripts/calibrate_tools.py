"""Create metric tool assets with explicitly recorded scale assumptions."""
from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from plyfile import PlyData,PlyElement
ROOT=Path(__file__).resolve().parents[1]
cat=json.loads((ROOT/'assets/catalog.json').read_text())
for entry in cat['assets']:
 d=ROOT/'assets'/entry['id'];out=d/'reconstruction';meta=json.loads((d/'asset.json').read_text())
 if not (out/'mesh_raw.glb').exists():continue
 mesh=trimesh.load(out/'mesh_raw.glb',force='mesh')
 # SAM's GLB exporter changes z-up to y-up; undo before aligning with GS.
 A=np.array([[1,0,0],[0,0,-1],[0,1,0]])
 mesh.vertices=mesh.vertices@A.T
 center=mesh.vertices.mean(axis=0)
 _,basis=np.linalg.eigh(np.cov((mesh.vertices-center).T));basis=basis[:,::-1]
 if np.linalg.det(basis)<0:basis[:,-1]*=-1
 verts=(mesh.vertices-center)@basis
 midpoint=(verts.max(axis=0)+verts.min(axis=0))/2
 center=center+basis@midpoint
 length=np.ptp(verts[:,0]);dims=meta['dimensions']
 spec=dims.get('overall_length') or dims.get('nominal_length')
 notes=[]
 if spec:
  target=spec['meters'];notes.append('Nominal/retailer overall length applied to longest principal-axis extent; reconstruction accuracy still requires review.')
 else:
  target=.1016*(585-8)/(316-8)
  notes.append('Approximate length derived from 4-inch shaft and source-image landmarks: tip x=8, handle join x=316, end x=585. Not a measured overall length.')
 if entry['id']=='klein_11046':notes.append('Open photographed pose differs from nominal closed-tool length; scale is provisional.')
 scale=target/length
 mesh.vertices=(mesh.vertices-center)@basis*scale
 mesh.export(out/'mesh_metric.glb');mesh.export(out/'mesh_metric.obj')
 ply=PlyData.read(out/'gaussians_raw.ply');data=ply['vertex'].data.copy()
 xyz=np.stack([data[k] for k in ['x','y','z']],axis=1)
 xyz=(xyz-center)@basis*scale
 for i,k in enumerate(['x','y','z']):data[k]=xyz[:,i]
 for i in range(3):data[f'scale_{i}']+=np.log(scale)
 q=np.stack([data[f'rot_{i}'] for i in range(4)],axis=1)
 q_new=(Rotation.from_matrix(basis.T)*Rotation.from_quat(q[:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
 for i in range(4):data[f'rot_{i}']=q_new[:,i]
 PlyData([PlyElement.describe(data,'vertex')],text=False).write(out/'gaussians_metric.ply')
 (out/'calibration.json').write_text(json.dumps({'units':'meters','uniform_scale':float(scale),'raw_center':center.tolist(),'raw_to_metric_rotation':basis.T.tolist(),'target_length_m':target,'metric_mesh_extents':mesh.extents.tolist(),'notes':notes,'status':'provisional_pending_shape_review'},indent=2))
 print('Calibrated',entry['id'],mesh.extents,flush=True)
