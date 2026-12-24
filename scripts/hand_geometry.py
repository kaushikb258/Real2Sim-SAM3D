from generate_episodes import *
from scipy.spatial import cKDTree
r,m,mesh=build('milwaukee_48_22_7406');d=mujoco.MjData(m)
def verts(name):
 b=m.body(name).id;vs=[]
 for gid in range(m.ngeom):
  if m.geom_bodyid[gid]!=b:continue
  mid=m.geom_dataid[gid];v=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
  v=v@d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid];w=m.body('right_wrist_yaw_link').id;v=(v-d.xpos[w])@d.xmat[w].reshape(3,3);vs.append(v)
 return np.concatenate(vs)
for t,f in [(.85,.85),(.95,1.07),(1.04,1.3),(.7,.7)]:
 d.qpos[7:14]=[0,-t,-t,f,f,f,f];mujoco.mj_forward(m,d)
 th=verts('right_hand_thumb_2_link');fi=verts('right_hand_middle_1_link');dist,ix=cKDTree(th).query(fi);k=dist.argmin();print(t,f,'thumbbox',th.min(0),th.max(0),'fingerbox',fi.min(0),fi.max(0),'nearest',th[ix[k]],fi[k],'gap',dist[k],'mid',(th[ix[k]]+fi[k])/2)
