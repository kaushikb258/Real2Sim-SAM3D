import generate_episodes as G
from generate_episodes import *
from scipy.spatial.transform import Rotation
def propose(aid,mesh,rng,attempt):
 g=np.array([rng.uniform(.038,.052),0.,0.]);delta=rng.uniform(-.10,.10);yaw=np.pi+delta;roll=rng.choice([0.,np.pi/2,-np.pi/2,np.pi])+rng.uniform(-.03,.03);rot=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('x',roll).as_matrix();v=mesh.vertices@rot.T;gp=rot@g;lo,hi=v.min(0),v.max(0)
 low=np.maximum(np.array([.45-.5461/2,-.23-.3302/2])+.006-lo[:2]+gp[:2],[.28,-.275]);high=np.minimum(np.array([.45+.5461/2,-.23])-.006-hi[:2]+gp[:2],[.32,-.247])
 if np.any(high<=low):return None
 xy=rng.uniform(low,high);pos=np.r_[xy-gp[:2],BASE-lo[2]+.001];a=np.deg2rad(rng.uniform(47,55));rz=Rotation.from_euler('z',delta).as_matrix();R=rz@np.array([[0,0,1],[-np.sin(a),np.cos(a),0],[-np.cos(a),-np.sin(a),0]])
 target=pos+gp;target[2]+=rng.uniform(-.004,.006)
 return {'position':pos,'quat':Rotation.from_matrix(rot).as_quat()[[3,0,1,2]],'grasp':target,'R':R,'site':np.array([rng.uniform(.145,.16),rng.uniform(.06,.075),0.]),'thumb':float(rng.uniform(.8,1.04)),'finger':float(rng.uniform(.85,1.25)),'yaw':yaw,'opening':float(rng.uniform(.15,.65))}
G.proposal=propose
if __name__=='__main__':G.generate('stanley_stht84401',400,20270502)
