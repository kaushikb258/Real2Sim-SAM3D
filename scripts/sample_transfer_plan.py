"""Paired geometric targets; does not establish IK or contact feasibility."""
import argparse,json
import numpy as np,trimesh
from scipy.spatial.transform import Rotation
from sample_spawn import propose,ROOT
from tote_layout import sample_reference_xy

def plan(seed,tool_id):
    source=propose(seed,tool_id)
    q=np.asarray(source['quaternion_wxyz'])
    rotation=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
    mesh=trimesh.load(ROOT/'assets'/tool_id/'reconstruction/mesh_metric.glb',force='mesh')
    rotated=mesh.vertices@rotation.T
    xy=sample_reference_xy(rotated,np.random.default_rng(seed+104729),destination=True)
    return {'asset_id':tool_id,'seed':seed,'source':source,
            'destination':{'position':[float(xy[0]),float(xy[1]),source['position'][2]],
                           'quaternion_wxyz':source['quaternion_wxyz'],
                           'region':'gray_tote_left_half','margin_m':.008},
            'bias':'near robot in X; near central tote gap in Y',
            'status':'geometric_only_requires_ik_and_physics_validation'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--tool',default='stanley_stht60083');a=p.parse_args()
    print(json.dumps(plan(a.seed,a.tool),indent=2))
