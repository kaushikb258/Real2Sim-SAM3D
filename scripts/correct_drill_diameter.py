"""Apply manufacturer drill diameter to mesh, hulls and Gaussian covariances."""
from pathlib import Path
import json,shutil
import numpy as np,trimesh
from plyfile import PlyData,PlyElement
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parents[1]/'assets/precision_twist_5999406/reconstruction'
meta=json.loads((root/'calibration.json').read_text())
if 'diameter_correction' in meta:raise SystemExit('already corrected')
mesh=trimesh.load(root/'mesh_metric.glb',force='mesh');A=np.diag([1,.00635/mesh.extents[1],.00635/mesh.extents[2]])
backup=root/'before_diameter_correction';backup.mkdir(exist_ok=True)
for name in ['mesh_metric.glb','mesh_metric.obj','gaussians_metric.ply','calibration.json']:shutil.copy2(root/name,backup/name)
mesh.vertices=mesh.vertices@A.T;mesh.export(root/'mesh_metric.glb');mesh.export(root/'mesh_metric.obj')
for f in (root/'collision').glob('part_*.obj'):
 m=trimesh.load(f,force='mesh');m.vertices=m.vertices@A.T;m.export(f)
data=PlyData.read(root/'gaussians_metric.ply')['vertex'].data.copy();xyz=np.stack([data[k] for k in ['x','y','z']],1)@A.T
for i,k in enumerate(['x','y','z']):data[k]=xyz[:,i]
q=np.stack([data[f'rot_{i}'] for i in range(4)],1);R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix();s=np.exp(np.stack([data[f'scale_{i}'] for i in range(3)],1));L=A[None]@(R*s[:,None,:]);C=L@L.transpose(0,2,1)
v,b=np.linalg.eigh(C);b[np.linalg.det(b)<0,:,0]*=-1;q=Rotation.from_matrix(b).as_quat()[:,[3,0,1,2]]
for i in range(3):data[f'scale_{i}']=.5*np.log(np.maximum(v[:,i],1e-20))
for i in range(4):data[f'rot_{i}']=q[:,i]
PlyData([PlyElement.describe(data,'vertex')],text=False).write(root/'gaussians_metric.ply')
meta['diameter_correction']={'affine_matrix':A.tolist(),'diameter_m':.00635,'note':'Cross-section envelope fit; reconstructed hidden geometry remains approximate. Hulls transformed by same affine map.'};meta['metric_mesh_extents']=mesh.extents.tolist();(root/'calibration.json').write_text(json.dumps(meta,indent=2));print(meta['metric_mesh_extents'])
