import generate_episodes as G
from generate_episodes import *
from scipy.spatial.transform import Rotation
def propose(aid,mesh,rng,attempt):
 yaw=rng.uniform(-.35,.35);rot=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('y',-np.pi/2).as_matrix();v=mesh.vertices@rot.T;lo=v.min(0);pos=np.array([rng.uniform(.29,.33),rng.uniform(-.28,-.255),BASE-lo[2]+.0003]);g=np.array([rng.uniform(.03,.055),0,0]);target=pos+rot@g
 a=np.deg2rad(rng.uniform(35,55));R=np.array([[0,0,1],[-np.sin(a),np.cos(a),0],[-np.cos(a),-np.sin(a),0]])
 site=np.array([rng.uniform(.132,.15),rng.uniform(.03,.055),rng.uniform(-.002,.008)])
 th=rng.uniform(.8,1.04);td=rng.uniform(.7,1.2);f=rng.uniform(.8,1.1);fd=rng.uniform(.8,1.2);closed=np.array([-.15,-th,-td,f,fd,f,fd]);opened=closed.copy();opened[0]=.45
 return {'position':pos,'quat':Rotation.from_matrix(rot).as_quat()[[3,0,1,2]],'grasp':target,'R':R,'site':site,'thumb':1.,'finger':1.,'yaw':yaw,'opening':1.,'closed_hand':closed,'open_hand':opened,'preheight':1.00,'liftheight':1.06,'placeheight':.955}
G.proposal=propose
if __name__=='__main__':G.generate('stanley_stht84401',200,20270601)
