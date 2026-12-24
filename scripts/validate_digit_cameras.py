"""Check cubemap orientation and fisheye projection against analytic ray colors."""
import mujoco,numpy as np
from digit_cameras import fisheye
m=mujoco.MjModel.from_xml_path('scene/digit_v4/layout_candidate.xml');d=mujoco.MjData(m);mujoco.mj_forward(m,d)
class RayRenderer:
 def update_scene(self,data,camera):self.camera=camera
 def render(self):
  size=256;y,x=np.mgrid[:size,:size];rays=np.stack([(x+.5)*2/size-1,1-(y+.5)*2/size,-np.ones_like(x)],-1)
  rays/=np.linalg.norm(rays,axis=-1,keepdims=True);cid=m.camera(self.camera).id;base=m.body('genrobot_base').id
  R=d.xmat[base].reshape(3,3).T@d.cam_xmat[cid].reshape(3,3);rays=rays@R.T
  return np.rint((rays+1)*127.5).astype(np.uint8)
size=128;actual=fisheye(RayRenderer(),m,d,size=size)
# In the wrist frame: optical axis is 15 degrees above +X, image right is -Y.
y,x=np.mgrid[:size,:size];xx=(x+.5-size/2)/(size/2);yy=-(y+.5-size/2)/(size/2);r=np.hypot(xx,yy);theta=r*np.pi/2
forward=np.array([np.cos(np.pi/12),0,np.sin(np.pi/12)]);right=np.array([0.,-1,0]);up=np.array([-np.sin(np.pi/12),0,np.cos(np.pi/12)])
expected=np.cos(theta)[...,None]*forward+np.sin(theta)[...,None]*(xx[...,None]*right+yy[...,None]*up)/np.maximum(r[...,None],1e-12)
error=np.abs(actual.astype(float)-(expected+1)*127.5)[r<=1];assert error.max()<3,error.max();assert not actual[r>1].any()
print('PASS: all fisheye pixels agree with analytic rays; max channel error',float(error.max()))
