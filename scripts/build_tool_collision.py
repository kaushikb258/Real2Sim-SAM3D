"""Build provisional convex tool collision parts; these need grasp validation."""
from pathlib import Path
import argparse,json
import trimesh,coacd
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--asset',default='stanley_stht60083');p.add_argument('--all',action='store_true');args=p.parse_args()
ids=[a['id'] for a in json.loads((ROOT/'assets/catalog.json').read_text())['assets']] if args.all else [args.asset]
for aid in ids:
 root=ROOT/'assets'/aid/'reconstruction';out=root/'collision'
 if (out/'metadata.json').exists():
  print('SKIP',aid,flush=True);continue
 print('BUILD',aid,flush=True)
 m=trimesh.load(root/'mesh_metric.glb',force='mesh')
 parts=coacd.run_coacd(coacd.Mesh(m.vertices,m.faces),threshold=.05,max_convex_hull=16,mcts_iterations=50,mcts_nodes=10,resolution=1500,seed=42)
 out.mkdir(exist_ok=True)
 for i,(v,f) in enumerate(parts):trimesh.Trimesh(v,f,process=False).export(out/f'part_{i:02d}.obj')
 metadata={'method':'CoACD','parts':len(parts),'seed':42,'source_mesh':'../mesh_metric.glb','source_watertight':bool(m.is_watertight),'threshold':.05,'max_convex_hull':16,'status':'provisional_not_grasp_validated','mass_kg':.15,'mass_source':'placeholder estimate, not product specification; must calibrate per asset','friction':[.8,.01,.001],'friction_source':'provisional estimate','caution':'Hull cap may prevent requested concavity threshold; review per-asset logs and geometry. Reconstruction scale limitations also apply.'}
 (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
 print('COLLISION_COMPLETE',aid,len(parts),flush=True)
