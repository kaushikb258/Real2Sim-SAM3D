"""Fixed-home to pregrasp planning and actuator-driven execution."""
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
from benchmark_dex1 import Reject
class CollisionChecker:
 def __init__(self,episode):
  self.e=episode;self.d=mujoco.MjData(episode.m);self.d.qpos[:]=episode.d.qpos
 def clear(self,q):
  self.d.qpos[:7]=q;mujoco.mj_forward(self.e.m,self.d)
  return not collision(self.e,self.d,5e-5)
 def edge(self,a,b):
  return all(self.clear(q) for q in np.linspace(a,b,max(2,int(np.ceil(np.max(np.abs(b-a))/.025))+1)))
def collision(e,d,tolerance):
 for c in d.contact:
  if c.dist>=-tolerance:continue
  a,b=e.m.geom_bodyid[c.geom1],e.m.geom_bodyid[c.geom2]
  # A resting tool may contact its tote; no moving robot may contact the tool.
  if e.tool in (a,b):
   other=e.m.body(b if a==e.tool else a).name
   if other in {'blue_tote','gray_tote','world'}:continue
  return True
 return False
def plan(e,target):
 checker=CollisionChecker(e);start=e.d.qpos[:7].copy();target=np.array(target[:7]);rng=np.random.default_rng(e.seed+4801)
 if not checker.clear(start) or not checker.clear(target):raise Reject('home_path_endpoint_collision')
 if checker.edge(start,target):return [start,target]
 # Bounded bidirectional RRT-Connect. Every edge is sampled at <=.025 rad/joint.
 trees=[([start],[-1]),([target],[-1])]
 def extend(tree,goal):
  nodes,parents=tree;j=int(np.argmin(np.linalg.norm(np.asarray(nodes)-goal,axis=1)));delta=goal-nodes[j];length=np.linalg.norm(delta);q=nodes[j]+delta*min(1.,.25/max(length,1e-12))
  if not checker.edge(nodes[j],q):return None
  nodes.append(q);parents.append(j);return len(nodes)-1
 def path(tree,index):
  out=[]
  while index!=-1:out.append(tree[0][index]);index=tree[1][index]
  return out[::-1]
 for iteration in range(400):
  side=iteration%2;other=1-side;sample=trees[other][0][0] if rng.random()<.2 else rng.uniform(e.m.jnt_range[:7,0]+.02,e.m.jnt_range[:7,1]-.02)
  ia=extend(trees[side],sample)
  if ia is None:continue
  target_a=trees[side][0][ia]
  for _ in range(40):
   ib=extend(trees[other],target_a)
   if ib is None:break
   if np.linalg.norm(trees[other][0][ib]-target_a)<1e-8:
    pa,pb=path(trees[side],ia),path(trees[other],ib);route=pa+pb[-2::-1] if side==0 else pb+pa[-2::-1]
    # Deterministic shortcutting of checked joint-space edges.
    short=[route[0]];i=0
    while i<len(route)-1:
     j=len(route)-1
     while j>i+1 and not checker.edge(route[i],route[j]):j-=1
     short.append(route[j]);i=j
    return short
 raise Reject('home_to_pregrasp_path_not_found')
def move_to_pregrasp(e,solution,target):
 route=plan(e,solution['qpos']);e.result['home_path_waypoints']=[q.tolist() for q in route]
 for end in route[1:]:
  start=e.command[:7].copy();duration=max(.5,1.875*np.max(np.abs(end-start))/.35);count=int(np.ceil(duration/.02))
  for i in range(1,count+1):
   u=i/count;blend=10*u**3-15*u**4+6*u**5;e.command[:7]=start+blend*(end-start);e.step('home_to_pregrasp')
   if collision(e,e.d,.0005):raise Reject('home_motion_collision')
   if np.max(np.abs(e.d.qpos[:7]-e.command[:7]))>.12:raise Reject('home_motion_tracking_error')
 e.hold('pregrasp',.5)
 if np.linalg.norm(e.d.site_xpos[e.site]-target)>.005:raise Reject('pregrasp_arrival_position_error')
 if Rotation.from_matrix(e.R@e.d.site_xmat[e.site].reshape(3,3).T).magnitude()>.0873:raise Reject('pregrasp_arrival_orientation_error')
 e.result['home_to_pregrasp_executed']=True
