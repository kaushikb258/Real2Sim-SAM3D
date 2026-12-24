"""Export USD material face subsets without altering Digit collision/dynamic geometry."""
from pathlib import Path
import json,hashlib,numpy as np,trimesh
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'scene/digit_v4/visual_meshes';OUT.mkdir(exist_ok=True)
stage=Usd.Stage.Open(str(ROOT/'vendor/digit_v4/digit_v4.usd'));cache=UsdGeom.XformCache();materials={};items=[];index=0;omitted=[]
def transform(p):return np.array(cache.GetLocalToWorldTransform(p)).T
def material(prim):
 mat,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial();name=mat.GetPrim().GetName() if mat else 'unbound';values={};preview={}
 if mat:
  for child in Usd.PrimRange(mat.GetPrim(),Usd.TraverseInstanceProxies()):
   for attr in child.GetAttributes():
    if attr.GetName().startswith('inputs:') and attr.Get() is not None:
     values[attr.GetName()]=attr.Get()
     if child.GetAttribute('info:id').Get()=='UsdPreviewSurface':preview[attr.GetName()]=attr.Get()
 color=preview.get('inputs:diffuseColor',values.get('inputs:diffuse_reflection_color',values.get('inputs:diffuse_color_constant')))
 fallback={'Eyes':[1,1,1],'Green_Led':[.07722,1,0],'Aluminum_Anodized':[.35,.35,.35],'Aluminum_Cast':[.45,.45,.45],'Plastic_ABS':[.025,.025,.025]}
 if color is None:color=fallback.get(name,[.4,.4,.4])
 alpha=1.;emission=0.
 if name in ['Translucent','OmniGlass']:color=[.92,.94,.96];alpha=.85
 if name in ['Eyes','Green_Led']:color=fallback[name];emission=1.
 rough=float(preview.get('inputs:roughness',values.get('inputs:reflection_roughness_constant',.5)))
 metal=float(preview.get('inputs:metallic',values.get('inputs:metalness',values.get('inputs:metallic_constant',0))))
 params=dict(rgba=[*np.clip(np.array(color,dtype=float),0,1).tolist(),alpha],specular=.5+.4*metal,shininess=max(.05,1-rough),reflectance=.1*metal,emission=emission)
 key='digit_mat_'+hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()[:10]
 materials.setdefault(key,dict(name=key,source_name=name,parameters=params));return key
for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
 if not prim.IsA(UsdGeom.Mesh):continue
 ancestor=prim.GetParent()
 while ancestor and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):ancestor=ancestor.GetParent()
 if not ancestor:continue
 source_name='digit_mesh_'+str(index);index+=1
 if 'OmniverseKitViewportCameraMesh' in str(prim.GetPath()):omitted.append(source_name);continue
 mesh=UsdGeom.Mesh(prim);points=np.array(mesh.GetPointsAttr().Get(),float);indices=np.array(mesh.GetFaceVertexIndicesAttr().Get());counts=np.array(mesh.GetFaceVertexCountsAttr().Get());faces=[];owners=[];start=0
 for face_id,n in enumerate(counts):
  polygon=indices[start:start+n];start+=n
  for k in range(1,n-1):faces.append([polygon[0],polygon[k],polygon[k+1]]);owners.append(face_id)
 faces=np.array(faces);owners=np.array(owners);T=np.linalg.inv(transform(ancestor))@transform(prim);points=points@T[:3,:3].T+T[:3,3]
 groups=[];covered=set()
 for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
  ids=list(subset.GetIndicesAttr().Get());covered.update(ids);mask=np.isin(owners,ids)
  if mask.any():groups.append((faces[mask],material(subset.GetPrim())))
 leftover=~np.isin(owners,list(covered))
 if leftover.any():groups.append((faces[leftover],material(prim)))
 assert sum(len(f) for f,_ in groups)==len(faces),(prim.GetPath(),'face partition mismatch')
 for j,(part,mat) in enumerate(groups):
  name=f'digit_visual_{index-1}_{j}';path=OUT/(name+'.obj');trimesh.Trimesh(points,part,process=False).export(path)
  items.append(dict(name=name,source_geom=source_name,body=ancestor.GetName(),file=str(path),material=mat,triangles=len(part)))
report=dict(source='Digit V4 USD face material subsets',materials=list(materials.values()),visuals=items,omitted_viewport_helpers=omitted,limitations=['USD PreviewSurface approximated by native MuJoCo materials','Glass/LED appearance approximated; no MDL ray tracing'])
(ROOT/'scene/digit_v4/visual_materials.json').write_text(json.dumps(report,indent=2));print(json.dumps({'materials':len(materials),'visual_parts':len(items),'viewport_helpers_omitted':omitted}))
