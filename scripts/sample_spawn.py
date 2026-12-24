"""Seeded geometric spawn proposals; IK/contact feasibility must still be checked."""
from pathlib import Path
import argparse,json
import numpy as np,trimesh
from tote_layout import source_xy_bounds, sample_reference_xy, TOTE_CENTERS, BASE_THICKNESS
ROOT=Path(__file__).resolve().parents[1]

def propose(seed,tool_id=None,margin=.008):
    catalog=json.loads((ROOT/'assets/catalog.json').read_text())['assets']
    rng=np.random.default_rng(seed)
    aid=tool_id or catalog[int(rng.integers(len(catalog)))]['id']
    if aid not in [a['id'] for a in catalog]:raise ValueError('Asset is not one of the ten task tools')
    v=trimesh.load(ROOT/'assets'/aid/'reconstruction/mesh_metric.glb',force='mesh').vertices
    # Robot's right is -Y. Entire tool, not merely center, must fit this half.
    low,high=source_xy_bounds(margin)
    for _ in range(1000):
        yaw=rng.uniform(-np.pi,np.pi);c,s=np.cos(yaw),np.sin(yaw);R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        rotated=v@R.T;lo=rotated.min(0);hi=rotated.max(0)
        min_center=low-lo[:2];max_center=high-hi[:2]
        if np.any(max_center<min_center):continue
        xy=sample_reference_xy(rotated,rng,margin=margin);z=TOTE_CENTERS['blue'][2]+BASE_THICKNESS-lo[2]+.002
        return {'seed':int(seed),'asset_id':aid,'position':[float(xy[0]),float(xy[1]),float(z)],'quaternion_wxyz':[float(np.cos(yaw/2)),0,0,float(np.sin(yaw/2))],'margin_m':margin,'status':'geometric_proposal_requires_settling_ik_and_collision_validation'}
    raise RuntimeError(f'No geometrically valid pose found for {aid}; keep the selected tool and report failure rather than silently bias selection')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--tool');a=p.parse_args();print(json.dumps(propose(a.seed,a.tool),indent=2))
