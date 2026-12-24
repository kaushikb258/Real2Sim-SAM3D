import benchmark_digit as b
import numpy as np,mujoco
r,m,mesh=b.build('dewalt_dwht82821');e=b.Episode(m,mesh,'dewalt_dwht82821',2026122000);result=e.execute();print(result)
print('error',e.d.qpos[:7]-e.command[:7]);print('force',e.d.actuator_force);print('bias',e.d.qfrc_bias[:7]);print('constraint',e.d.qfrc_constraint[:7]);print('tcp',e.d.site_xpos[e.site]);print('trace',e.trace[-1:])
for c in e.d.contact:
 if c.dist<0:print(c.dist,*[m.body(m.geom_bodyid[g]).name for g in [c.geom1,c.geom2]])
