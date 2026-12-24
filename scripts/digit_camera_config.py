"""Provisional chin calibration, clear of head/chest; source USD has no chin camera."""
import numpy as np
CHIN_POSITION=np.array([.15,0,.50])
CHIN_TARGET=np.array([.60,-.12,-.30])
CHIN_FOVY=50.
def apply_chin_camera(root):
 c=root.find(".//camera[@name='chin_rgb']")
 z=CHIN_POSITION-CHIN_TARGET;z/=np.linalg.norm(z);x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
 c.set('pos',' '.join(map(str,CHIN_POSITION)));c.set('xyaxes',' '.join(map(str,np.r_[x,y])));c.set('fovy',str(CHIN_FOVY))
 return root
