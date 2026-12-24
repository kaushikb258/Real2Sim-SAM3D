"""Sequential SAM 3D inference. Outputs remain in model units until scale QA."""
import os
os.environ.setdefault('LIDRA_SKIP_INIT','1')
os.environ.setdefault('ATTN_BACKEND','sdpa')
os.environ.setdefault('SPARSE_ATTN_BACKEND','sdpa')
os.environ.setdefault('CUDA_HOME','/usr/local/cuda-12.8')
from pathlib import Path
import json, argparse, time, traceback
import numpy as np
from PIL import Image
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--asset',nargs='*');args=p.parse_args()
config=OmegaConf.load(ROOT/'sam-3d-objects/checkpoints/hf/pipeline.yaml')
config.workspace_dir=str(ROOT/'sam-3d-objects/checkpoints/hf')
config.ss_generator_config_path=str(ROOT/'configs/ss_generator_runtime.yaml')
config.slat_generator_config_path=str(ROOT/'configs/slat_generator_runtime.yaml')
config.compile_model=False
config.depth_model.model.pretrained_model_name_or_path=str(ROOT/'models/moge-vitl/model.pt')
config.rendering_engine='pytorch3d'
print('Loading SAM 3D pipeline',flush=True)
pipeline=instantiate(config)
cat=json.loads((ROOT/'assets/catalog.json').read_text())
entries=cat['assets']+cat['scene_assets']
# Start with a compact graspable screwdriver, then the remaining assets.
entries.sort(key=lambda e:e['id']!='stanley_stht60083')
for entry in entries:
    aid=entry['id']
    if args.asset and aid not in args.asset: continue
    out=ROOT/'assets'/aid/'reconstruction';out.mkdir(exist_ok=True)
    if (out/'result.json').exists(): continue
    start=time.time(); print('START',aid,flush=True)
    try:
        rgba=np.array(Image.open(ROOT/'assets'/aid/'sam_input/rgba.png').convert('RGBA'))
        with torch.inference_mode():
            result=pipeline.run(rgba,None,seed=42,with_mesh_postprocess=False,with_texture_baking=False,with_layout_postprocess=False,use_vertex_color=True)
        result['gs'].save_ply(str(out/'gaussians_raw.ply'))
        if result.get('glb') is not None: result['glb'].export(str(out/'mesh_raw.glb'))
        pose={k:v.detach().cpu().tolist() for k,v in result.items() if k in ['scale','rotation','translation'] and isinstance(v,torch.Tensor)}
        summary={'asset_id':aid,'seed':42,'seconds':time.time()-start,'units':'SAM model units; metric calibration pending','pose':pose,'status':'reconstructed_pending_geometry_and_scale_review'}
        (out/'result.json').write_text(json.dumps(summary,indent=2))
        print('DONE',aid,summary['seconds'],flush=True)
        del result
        torch.cuda.empty_cache()
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc());traceback.print_exc()
        torch.cuda.empty_cache()
