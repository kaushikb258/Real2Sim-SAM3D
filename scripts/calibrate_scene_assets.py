"""Fit scene asset envelopes to listing dimensions; transform GS covariance exactly."""
from pathlib import Path
import numpy as np,json,trimesh
from scipy.spatial.transform import Rotation
from plyfile import PlyData,PlyElement
root=Path(__file__).resolve().parents[1]
for aid,target in [('globalindustrial_318912gy',[1.524,.762,.777875]),('uline_s22723blu',[.381,.6096,.127]),('uline_s22723gr',[.381,.6096,.127])]:
 out=root/'assets'/aid/'reconstruction';mesh=trimesh.load(out/'mesh_raw.glb',force='mesh')
 mesh.vertices=mesh.vertices@np.array([[1,0,0],[0,0,-1],[0,1,0]]).T
 center=(mesh.bounds[0]+mesh.bounds[1])/2;center[2]=mesh.bounds[0,2]
 rotation=Rotation.from_euler('z',90,degrees=True).as_matrix()
 scale=np.array(target)/mesh.extents;A=rotation@np.diag(scale)
 mesh.vertices=(mesh.vertices-center)@A.T
 mesh.export(out/'mesh_metric.glb');mesh.export(out/'mesh_metric.obj')
 data=PlyData.read(out/'gaussians_raw.ply')['vertex'].data.copy()
 xyz=np.stack([data[k] for k in ['x','y','z']],axis=1);xyz=(xyz-center)@A.T
 for i,k in enumerate(['x','y','z']):data[k]=xyz[:,i]
 q=np.stack([data[f'rot_{i}'] for i in range(4)],axis=1)
 R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
 s=np.exp(np.stack([data[f'scale_{i}'] for i in range(3)],axis=1))
 L=A[None]@(R*s[:,None,:]);C=L@L.transpose(0,2,1)
 values,vectors=np.linalg.eigh(C);vectors[np.linalg.det(vectors)<0,:,0]*=-1
 qr=Rotation.from_matrix(vectors).as_quat()[:,[3,0,1,2]]
 for i in range(3):data[f'scale_{i}']=.5*np.log(np.maximum(values[:,i],1e-20))
 for i in range(4):data[f'rot_{i}']=qr[:,i]
 PlyData([PlyElement.describe(data,'vertex')],text=False).write(out/'gaussians_metric.ply')
 info={'units':'meters','raw_center':center.tolist(),'affine_matrix':A.tolist(),'metric_extents':mesh.extents.tolist(),'origin':'bottom center','status':'envelope_scaled_pending_collision_and_render_alignment_validation','notes':['Anisotropic envelope fit to product dimensions; exact Gaussian covariance transformed.','Tote collision interior remains separately specified from manufacturer interior dimensions.']}
 (out/'calibration.json').write_text(json.dumps(info,indent=2))
 print(aid,mesh.extents)
