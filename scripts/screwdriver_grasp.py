"""Handle-only grasp annotation for the current Stanley screwdriver asset."""
import numpy as np
import mujoco
ASSET='stanley_stht60039'
# Minimum spawn clearance for every mesh vertex, including shaft and handle.
SOURCE_CLEARANCE_M=.03
# Mesh-local metres. Vertex colours identify the black handle at x=0..0.095 m;
# the silver shaft lies at negative x. Target the handle midpoint; permit only
# its central section for force-bearing contacts. This is not a measured tool COM.
HANDLE_LOW=np.array([.025,-.016,-.016])
HANDLE_HIGH=np.array([.073,.016,.016])
HANDLE_CENTER=np.array([.048,0.,0.])
MIN_CONTACT_FORCE=.1
GUARDED_STAGES={'approach','close','squeeze','lift','hold','transfer','lower','release'}
def in_handle(point):
 return bool(np.all(point>=HANDLE_LOW) and np.all(point<=HANDLE_HIGH))
def handle_contacts(model,data,tool):
 valid=set();invalid=[];points=[]
 for i,c in enumerate(data.contact):
  a,b=model.geom_bodyid[c.geom1],model.geom_bodyid[c.geom2]
  if tool not in (a,b):continue
  other=model.body(b if a==tool else a).name
  if other not in {'genrobot_base','link_Flange','link1','link2','link3','link4','link5','link6'}:continue
  force=np.zeros(6);mujoco.mj_contactForce(model,data,i,force)
  if force[0]<MIN_CONTACT_FORCE:continue
  local=(c.pos-data.xpos[tool])@data.xmat[tool].reshape(3,3)
  points.append(local.tolist())
  if not in_handle(local):invalid.append(dict(body=other,point_local=local.tolist(),force_N=float(force[0])))
  elif other in {'link3','link4'}:valid.add(other)
 return valid,invalid,points
