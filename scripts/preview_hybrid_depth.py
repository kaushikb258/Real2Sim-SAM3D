"""Rigid Gaussian assets composited with native MuJoCo room/robot rendering.

Approximate occlusion uses expected Gaussian depth. Native collision depth is
kept separate; this renderer does not claim calibrated sensor depth or relighting.
"""
from pathlib import Path
import numpy as np
import torch
import mujoco
from gsplat import rasterization
from plyfile import PlyData
ROOT=Path(__file__).resolve().parents[1]

class PreviewHybridDepthRenderer:
    def __init__(self,model,bindings,proxy_geom_ids,width=640,height=480):
        self.model=model;self.width=width;self.height=height
        self.renderer=mujoco.Renderer(model,height,width)
        self.proxy_ids=np.asarray(proxy_geom_ids,dtype=int)
        self.original_groups=model.geom_group.copy();model.geom_group[self.proxy_ids]=5
        self.full=mujoco.MjvOption();self.full.geomgroup[5]=1
        self.hidden=mujoco.MjvOption();self.hidden.geomgroup[5]=0
        self.assets=[]
        arrays={k:[] for k in ['scales','colors','opacities']}
        for binding in bindings:
            p=PlyData.read(ROOT/'assets'/binding['asset_id']/'reconstruction/gaussians_metric.ply')['vertex'].data
            means=np.stack([p[k] for k in ['x','y','z']],1)
            quats=np.stack([p[f'rot_{i}'] for i in range(4)],1)
            self.assets.append((binding,torch.tensor(means,device='cuda',dtype=torch.float32),torch.nn.functional.normalize(torch.tensor(quats,device='cuda',dtype=torch.float32),dim=1)))
            arrays['scales'].append(np.exp(np.stack([p[f'scale_{i}'] for i in range(3)],1)))
            arrays['colors'].append(np.clip(np.stack([p[f'f_dc_{i}'] for i in range(3)],1)*.28209479177387814+.5,0,1))
            arrays['opacities'].append(1/(1+np.exp(-p['opacity'])))
        self.tensors={k:torch.tensor(np.concatenate(v),device='cuda',dtype=torch.float32).contiguous() for k,v in arrays.items()}
    @torch.inference_mode()
    def render(self,data,camera):
        rr=self.renderer;m=self.model
        # Build RGB and occlusion depth from the same proxy-free scene.
        # Never retain collision-proxy pixels via a segmentation mask.
        rr.update_scene(data,camera=camera,scene_option=self.hidden);background=rr.render().copy()
        rr.enable_depth_rendering();rr.update_scene(data,camera=camera,scene_option=self.hidden);depth=rr.render().copy();rr.disable_depth_rendering()
        base=background.astype(np.float32)/255
        means=[];quats=[]
        for binding,xyz,q in self.assets:
            if 'body_name' in binding:
                bid=m.body(binding['body_name']).id;pos=data.xpos[bid];rot=data.xmat[bid].reshape(3,3);qw=data.xquat[bid]
            else:
                pos=np.asarray(binding.get('position',[0,0,0]));rot=np.eye(3);qw=np.array([1.,0,0,0])
            R=torch.as_tensor(rot,device='cuda',dtype=torch.float32);t=torch.as_tensor(pos,device='cuda',dtype=torch.float32)
            means.append(xyz@R.T+t)
            world=torch.as_tensor(qw,device='cuda',dtype=torch.float32)
            scalar=world[0]*q[:,:1]-(q[:,1:]*world[1:]).sum(1,keepdim=True)
            vector=world[0]*q[:,1:]+q[:,:1]*world[1:]+torch.cross(world[1:].expand_as(q[:,1:]),q[:,1:],dim=1)
            quats.append(torch.cat([scalar,vector],dim=1))
        cameras=rr.scene.camera
        pos=(cameras[0].pos+cameras[1].pos)/2
        forward=cameras[0].forward.copy();forward/=np.linalg.norm(forward)
        up=cameras[0].up.copy();up/=np.linalg.norm(up)
        right=np.cross(forward,up)
        R=np.column_stack([right,-up,forward]);T=np.eye(4);T[:3,:3]=R.T;T[:3,3]=-R.T@pos
        f=self.height/(2*np.tan(np.deg2rad(m.vis.global_.fovy)/2))
        K=np.array([[f,0,self.width/2],[0,f,self.height/2],[0,0,1]])
        rgbd,alpha,_=rasterization(**self.tensors,means=torch.cat(means),quats=torch.cat(quats),viewmats=torch.tensor(T[None],device='cuda',dtype=torch.float32),Ks=torch.tensor(K[None],device='cuda',dtype=torch.float32),width=self.width,height=self.height,packed=False,render_mode='RGB+ED')
        rgba=rgbd[0].cpu().numpy();a=alpha[0].cpu().numpy();visible=(rgba[:,:,3]<depth+.002)[:,:,None]
        import os
        if os.environ.get('REAL2SIM_RENDER_DIAGNOSTIC'):
            path=Path(os.environ['REAL2SIM_RENDER_DIAGNOSTIC']);path.mkdir(exist_ok=True)
            np.savez_compressed(path/'composite_debug.npz',rgba=rgba,alpha=a,depth=depth,base=base,view=T)
            print('render depth',np.percentile(depth,[0,50,100]),'gaussian depth',np.percentile(rgba[:,:,3][a[:,:,0]>.1],[0,50,100]) if np.any(a>.1) else [],'alpha max',a.max(),'visible pixels',np.sum((a[:,:,0]>.1)&visible[:,:,0]),flush=True)
        mixed=np.where(visible,rgba[:,:,:3]+(1-a)*base,base)
        # Expected surface depth of visible Gaussian assets, native depth elsewhere.
        asset_visible=visible[:,:,0] & (a[:,:,0]>.5)
        surface_depth=np.where(asset_visible,rgba[:,:,3],depth)
        valid=((a[:,:,0]<.05)|asset_visible|(~visible[:,:,0])) & np.isfinite(surface_depth)
        return (np.clip(mixed,0,1)*255).astype(np.uint8),surface_depth,valid,pos,forward,up
    def close(self):
        self.renderer.close();self.model.geom_group[:]=self.original_groups
