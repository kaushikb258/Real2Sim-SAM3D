"""Render actual SAM 3D Gaussian PLYs using gsplat, not point sprites."""
import os
os.environ.setdefault('CUDA_HOME','/usr/local/cuda-12.8')
os.environ.setdefault('TORCH_CUDA_ARCH_LIST','12.0')
from pathlib import Path
import argparse,json,math
import numpy as np
import torch
from plyfile import PlyData
from gsplat import rasterization
from PIL import Image,ImageDraw
import imageio.v2 as imageio
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--asset',nargs='*');p.add_argument('--video',action='store_true');args=p.parse_args()
def tensor(x):return torch.as_tensor(np.array(x),dtype=torch.float32,device='cuda').contiguous()
for path in sorted((ROOT/'assets').glob('*/reconstruction/gaussians_raw.ply')):
 aid=path.parent.parent.name
 if args.asset and aid not in args.asset:continue
 data=PlyData.read(path)['vertex'].data
 xyz=np.stack([data[k] for k in ['x','y','z']],axis=1)
 center=np.median(xyz,axis=0);span=np.max(np.quantile(xyz,.99,axis=0)-np.quantile(xyz,.01,axis=0));radius=span*1.9
 means=tensor(xyz);scales=tensor(np.exp(np.stack([data[f'scale_{i}'] for i in range(3)],axis=1)))
 quats=tensor(np.stack([data[f'rot_{i}'] for i in range(4)],axis=1));quats=torch.nn.functional.normalize(quats,dim=1)
 colors=tensor(np.clip(np.stack([data[f'f_dc_{i}'] for i in range(3)],axis=1)*.28209479177387814+.5,0,1))
 opacity=torch.sigmoid(tensor(data['opacity']))
 K=tensor([[560,0,256],[0,560,256],[0,0,1]])[None]
 frames=[]
 for i in range(60 if args.video else 4):
  theta=2*math.pi*i/(60 if args.video else 4)
  eye=center+radius*np.array([math.cos(theta)*.92,math.sin(theta)*.92,.38])
  z=center-eye;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1]);x/=np.linalg.norm(x);y=np.cross(z,x)
  R=np.stack([x,y,z]);view=np.eye(4);view[:3,:3]=R;view[:3,3]=-R@eye
  with torch.inference_mode():
   rgb,alpha,_=rasterization(means,quats,scales,opacity,colors,tensor(view)[None],K,512,512,packed=False,backgrounds=tensor([[.92,.92,.92]]))
  frames.append((rgb[0].clamp(0,1).cpu().numpy()*255).astype(np.uint8))
 sheet=Image.new('RGB',(1024,1024))
 for n,i in enumerate([0,len(frames)//4,len(frames)//2,len(frames)*3//4]):sheet.paste(Image.fromarray(frames[i]),((n%2)*512,(n//2)*512))
 sheet.save(path.parent/'splat_views.jpg')
 if args.video:imageio.mimsave(path.parent/'splat_turntable.mp4',frames,fps=15,quality=8)
 print('Rendered',aid,flush=True)
