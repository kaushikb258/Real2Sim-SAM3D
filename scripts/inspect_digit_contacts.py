import benchmark_digit as b
import mujoco,numpy as np
r,m,mesh=b.build('stanley_stht60083');e=b.Episode(m,mesh,'stanley_stht60083',2026122000)
old=e.pregrasp
def probe(p,R):
 s=old(p,R);d=mujoco.MjData(m);d.qpos[:]=s['qpos'];mujoco.mj_forward(m,d)
 print('solution',s['position_error'],s['penetration'])
 for c in d.contact:
  if c.dist<-.001:print(round(c.dist,5),*[m.body(m.geom_bodyid[g]).name+':'+str(m.geom(g).name) for g in [c.geom1,c.geom2]])
 return s
e.pregrasp=probe;print(e.execute())
