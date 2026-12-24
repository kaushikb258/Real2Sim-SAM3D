"""Fixed-body Digit V4 USD import for geometry inspection, not validated dynamics."""
from pathlib import Path
import xml.etree.ElementTree as E,json
import numpy as np,trimesh,mujoco
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'scene/digit_v4';meshes=out/'meshes';meshes.mkdir(parents=True,exist_ok=True)
s=Usd.Stage.Open(str(ROOT/'vendor/digit_v4/digit_v4.usd'));cache=UsdGeom.XformCache()
def transform(p):return np.array(cache.GetLocalToWorldTransform(p)).T
def fmt(v):return ' '.join(f'{x:.12g}' for x in np.ravel(v))
def quat(R):q=Rotation.from_matrix(R).as_quat();return q[[3,0,1,2]]
def matrixq(q):return Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
rb={str(p.GetPath()):p for p in s.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
armj={}
for p in s.Traverse():
 if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName().startswith('right_arm_'):
  j=UsdPhysics.RevoluteJoint(p);armj[str(j.GetBody1Rel().GetTargets()[0])]=j
r=E.Element('mujoco',model='digit_v4_fixed_body_preview');E.SubElement(r,'compiler',angle='radian',meshdir=str(meshes));E.SubElement(r,'option',timestep='.002',gravity='0 0 -9.81',integrator='implicitfast')
a=E.SubElement(r,'asset');w=E.SubElement(r,'worldbody');robot=E.SubElement(w,'body',name='digit_base',pos='0 0 0');nodes={};worlds={p:transform(b) for p,b in rb.items()};arm_names=[];notes=[]
def addbody(path):
 if path in nodes:return nodes[path]
 p=rb[path];T=worlds[path]
 if path in armj:
  j=armj[path];parentpath=str(j.GetBody0Rel().GetTargets()[0]);parent=addbody(parentpath);local=np.linalg.inv(worlds[parentpath])@T
 else:parent=robot;local=T
 body=E.SubElement(parent,'body',name=p.GetName(),pos=fmt(local[:3,3]),quat=fmt(quat(local[:3,:3])));nodes[path]=body
 mass=UsdPhysics.MassAPI(p);m=mass.GetMassAttr().Get();I=mass.GetDiagonalInertiaAttr().Get();com=mass.GetCenterOfMassAttr().Get();pq=mass.GetPrincipalAxesAttr().Get()
 if m and I:
  q=np.array([pq.GetReal(),*pq.GetImaginary()]);norm=np.linalg.norm(q)
  if norm<1e-9:q=np.array([1,0,0,0]);notes.append('Zero principalAxes replaced by identity for '+p.GetName())
  else:q/=norm
  E.SubElement(body,'inertial',mass=str(m),pos=fmt(com),diaginertia=fmt(I),quat=fmt(q))
 if path in armj:
  j=armj[path];axis=matrixq(j.GetLocalRot1Attr().Get())@np.eye(3)[:,{'X':0,'Y':1,'Z':2}[j.GetAxisAttr().Get()]]
  name=p.GetName();arm_names.append(name)
  E.SubElement(body,'joint',name=name,type='hinge',pos=fmt(j.GetLocalPos1Attr().Get()),axis=fmt(axis),limited='false',damping='2',armature=str(j.GetPrim().GetAttribute('physxJoint:armature').Get() or .01))
 return body
for path in rb:addbody(path)
counts=0
for p in Usd.PrimRange.Stage(s,Usd.TraverseInstanceProxies()):
 if not p.IsA(UsdGeom.Mesh):continue
 anc=p.GetParent()
 while anc and str(anc.GetPath()) not in rb:anc=anc.GetParent()
 if not anc:continue
 path=str(anc.GetPath());g=UsdGeom.Mesh(p);v=np.array(g.GetPointsAttr().Get(),dtype=float);ix=np.array(g.GetFaceVertexIndicesAttr().Get());ns=np.array(g.GetFaceVertexCountsAttr().Get());faces=[];start=0
 for n in ns:
  poly=ix[start:start+n];start+=n
  for k in range(1,n-1):faces.append([poly[0],poly[k],poly[k+1]])
 if not faces:continue
 local=np.linalg.inv(worlds[path])@transform(p);v=v@local[:3,:3].T+local[:3,3]
 name='digit_mesh_'+str(counts);mesh=trimesh.Trimesh(v,faces,process=False);mesh.export(meshes/(name+'.obj'))
 E.SubElement(a,'mesh',name=name,file=name+'.obj')
 # Convex mesh contacts are a provisional envelope; retain visual detail separately.
 E.SubElement(nodes[path],'geom',name=name,type='mesh',mesh=name,rgba='.20 .36 .39 1',group='2',contype='0',conaffinity='0',mass='0')
 E.SubElement(nodes[path],'geom',name=name+'_collision',type='mesh',mesh=name,rgba='0 0 0 0',group='3',mass='0')
 counts+=1
act=E.SubElement(r,'actuator')
for n in arm_names:E.SubElement(act,'position',name=n,joint=n,kp='120',kv='12')
contact=E.SubElement(r,'contact')
for path,j in armj.items():E.SubElement(contact,'exclude',body1=rb[str(j.GetBody0Rel().GetTargets()[0])].GetName(),body2=rb[path].GetName())
E.indent(r);E.ElementTree(r).write(out/'robot.xml',encoding='unicode')
m=mujoco.MjModel.from_xml_path(str(out/'robot.xml'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
errors={p:float(np.max(np.abs(d.xpos[m.body(rb[p].GetName()).id]-T[:3,3]))) for p,T in worlds.items()}
assert max(errors.values())<1e-6
meta={'source':'NVIDIA Isaac Sim 5.1 Digit V4 USD (asset metadata: V4 Alpha)','nq':m.nq,'nu':m.nu,'right_arm_joints':arm_names,'meshes':counts,'rest_position_max_error_m':max(errors.values()),'status':'geometry_import_only; NOT hardware-validated or episode-ready','limitations':['USD has no finite arm joint limits; import preserves unlimited joints','Actuator gains provisional; torque caps absent from source','Mesh collision envelopes provisional convex hulls','Legs, torso, left arm fixed at authored USD pose','Gripper not yet mounted; flange alignment requires calibration'], 'inertia_notes':notes}
(out/'import_report.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
