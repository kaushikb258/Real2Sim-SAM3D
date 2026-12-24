"""Two-finger opposition search using the Dex3 thumb abduction joint."""
import generate_episodes as G
from generate_episodes import *
def propose(aid,mesh,rng,attempt):
 g=handle(aid,mesh);g[0]+=rng.uniform(-.008,.008)
 delta=rng.uniform(-.08,.08);yaw=(math.pi if g[0]>=0 else 0)+delta
 rot=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
 v=mesh.vertices@rot.T;gp=rot@g;lo,hi=v.min(0),v.max(0)
 low=np.maximum(np.array([.45-.5461/2,-.23-.3302/2])+.008-lo[:2]+gp[:2],[.245,-.27]);high=np.minimum(np.array([.45+.5461/2,-.23])-.008-hi[:2]+gp[:2],[.28,-.25])
 if np.any(high<=low):return None
 xy=rng.uniform(low,high);pos=np.r_[xy-gp[:2],BASE-lo[2]+.001]
 angle=np.deg2rad(rng.uniform(-10,30));R=np.array([[0,0,1],[-np.sin(angle),np.cos(angle),0],[-np.cos(angle),-np.sin(angle),0]])
 anglez=np.pi/2+delta;rz=np.array([[np.cos(anglez),-np.sin(anglez),0],[np.sin(anglez),np.cos(anglez),0],[0,0,1]])
 section=mesh.vertices[abs(mesh.vertices[:,0]-g[0])<.005];width=np.ptp(section[:,1])
 site=np.array([rng.uniform(.145,.157),rng.uniform(.028,.052),.015-width/2+rng.uniform(-.003,.003)])
 th=rng.uniform(.82,1.04);td=rng.uniform(.7,1.2);f=rng.uniform(.8,1.1);fd=rng.uniform(.8,1.2)
 closed=np.array([-.2,-th,-td,f,fd,f,fd]);opened=closed.copy();opened[0]=.45
 target=pos+gp;target[2]+=rng.uniform(-.003,.003)
 return {'position':pos,'quat':np.array([np.cos(yaw/2),0,0,np.sin(yaw/2)]),'grasp':target,'R':rz@R,'site':site,'thumb':1.,'finger':1.,'yaw':yaw,'opening':1.,'closed_hand':closed,'open_hand':opened}
G.proposal=propose
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--asset',nargs='*');p.add_argument('--attempts',type=int,default=100);args=p.parse_args()
 for i,e in enumerate(CAT):
  if args.asset and e['id'] not in args.asset:continue
  G.generate(e['id'],args.attempts,20270201+i*1000)
