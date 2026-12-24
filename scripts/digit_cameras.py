"""Native RGB and equidistant fisheye from six 90-degree cube faces."""
import numpy as np,mujoco
from scipy.ndimage import map_coordinates

def fisheye(renderer,m,d,size=720,fov_deg=180):
 yy,xx=np.mgrid[:size,:size];u=(xx+.5-size/2)/(size/2);v=-(yy+.5-size/2)/(size/2);rho=np.hypot(u,v);theta=rho*np.deg2rad(fov_deg/2)
 # Optical axis follows the gripper approach axis; provisional wrist mount.
 rays=np.stack([np.sin(theta)*u/np.maximum(rho,1e-12),np.sin(theta)*v/np.maximum(rho,1e-12),-np.cos(theta)],-1)
 forward=np.array([np.cos(np.pi/12),0,np.sin(np.pi/12)]);right=np.array([0.,-1,0]);up=np.cross(right,forward)
 rays=rays@np.column_stack([right,up,-forward]).T
 out=np.zeros((size,size,3),np.uint8);depth=np.full((size,size),-np.inf);base=m.body('genrobot_base').id
 for face in ['front','back','right','left','up','down']:
  name='wrist_cube_'+face;cid=m.camera(name).id
  R=d.xmat[base].reshape(3,3).T@d.cam_xmat[cid].reshape(3,3);cr=rays@R;z=-cr[...,2]
  x=cr[...,0]/np.maximum(z,1e-9);y=cr[...,1]/np.maximum(z,1e-9)
  mask=(rho<=1)&(z>depth)&(z>0)&(np.abs(x)<=1+1e-7)&(np.abs(y)<=1+1e-7)
  renderer.update_scene(d,camera=name);img=renderer.render().copy();h,w=img.shape[:2]
  coords=np.array([(1-y[mask])*h/2-.5,(1+x[mask])*w/2-.5])
  for ch in range(3):out[...,ch][mask]=map_coordinates(img[...,ch],coords,order=1,mode='nearest')
  depth[mask]=z[mask]
 return out

if __name__=='__main__':
 import argparse
 from pathlib import Path
 from PIL import Image,ImageDraw
 p=argparse.ArgumentParser();p.add_argument('scene');p.add_argument('--trajectory');p.add_argument('--out',required=True);a=p.parse_args()
 m=mujoco.MjModel.from_xml_path(a.scene);m.vis.global_.offwidth=1280;m.vis.global_.offheight=720;d=mujoco.MjData(m)
 if a.trajectory:d.qpos[:]=np.load(a.trajectory)['qpos'][0]
 mujoco.mj_forward(m,d);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 with mujoco.Renderer(m,720,1280) as r:
  images=[]
  for name in ['chin_rgb','room_side']:
   r.update_scene(d,camera=name);im=Image.fromarray(r.render());im.save(out/(name+'.png'));images.append(im)
 with mujoco.Renderer(m,720,720) as r:im=Image.fromarray(fisheye(r,m,d));im.save(out/'wrist_fisheye_rgb.png')
 wrist=Image.new('RGB',(1280,720));wrist.paste(im,(280,0));canvas=Image.new('RGB',(3840,760));draw=ImageDraw.Draw(canvas)
 for i,(name,im) in enumerate(zip(['Chin RGB','Wrist fisheye RGB (assumed 180 degrees)','Room side'],[images[0],wrist,images[1]])):
  canvas.paste(im,(i*1280,40));draw.text((i*1280+20,12),name,fill='white')
 canvas.save(out/'three_views.png')
