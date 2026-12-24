"""Sample settled side orientations for rigid tool pickups."""
import generate_episodes as G
from generate_episodes import *
from scipy.spatial.transform import Rotation
def propose(aid,mesh,rng,attempt):
 g=handle(aid,mesh)
 if '7406' in aid or '7410' in aid or aid=='stanley_90_947':g[0]=-np.sign(g[0])*mesh.extents[0]*rng.uniform(.28,.38);g[1]=0
 if aid=='stanley_stht84401':g=np.array([rng.uniform(-.045,-.02),0.,0.])
 yaw=(math.pi if g[0]>=0 else 0)+rng.uniform(-.12,.12)
 roll=rng.choice([-1,1])*np.pi/2+rng.uniform(-.04,.04)
 if aid=='stanley_stht84401':g[1]=0.
 rot=Rotation.from_euler('zx',[yaw,roll]).as_matrix() if False else Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('x',roll).as_matrix()
 v=mesh.vertices@rot.T;gp=rot@g;lo,hi=v.min(0),v.max(0)
 low=np.maximum(np.array([.45-.5461/2,-.23-.3302/2])+.008-lo[:2]+gp[:2],[.28,-.27]);high=np.minimum(np.array([.45+.5461/2,-.23])-.008-hi[:2]+gp[:2],[.32,-.25])
 if np.any(high<=low):return None
 xy=rng.uniform(low,high);pos=np.r_[xy-gp[:2],BASE-lo[2]+.001]
 a=np.deg2rad(rng.uniform(40,55));R=np.array([[0,0,1],[-np.sin(a),np.cos(a),0],[-np.cos(a),-np.sin(a),0]])
 q=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]
 return {'position':pos,'quat':q,'grasp':pos+gp+np.array([0,0,rng.uniform(-.004,.004)]),'R':R,'site':np.array([.136,.06,0.]),'thumb':float(rng.uniform(.75,.98)),'finger':float(rng.uniform(.75,1.05)),'yaw':yaw,'opening':.35}
G.proposal=propose
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--asset',nargs='*');p.add_argument('--attempts',type=int,default=100);args=p.parse_args()
 for i,e in enumerate(CAT):
  if args.asset and e['id'] not in args.asset:continue
  G.generate(e['id'],args.attempts,20270103+i*1000)
