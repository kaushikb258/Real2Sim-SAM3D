"""Visual-only Digit material patch; collision geometry and generalized state unchanged."""
from pathlib import Path
import json,re,xml.etree.ElementTree as E
from room_visuals import apply_room_visuals
ROOT=Path(__file__).resolve().parents[1]
def apply_visuals(root):
 manifest=json.loads((ROOT/'scene/digit_v4/visual_materials.json').read_text());assets=root.find('asset')
 for parent in root.iter():
  for child in list(parent):
   name=child.get('name','')
   if child.tag=='geom' and (re.fullmatch(r'digit_mesh_\d+',name) or name.startswith('digit_visual_')):parent.remove(child)
   elif parent is assets and name.startswith(('digit_visual_','digit_mat_')):parent.remove(child)
 for mat in manifest['materials']:
  params={k:(' '.join(map(str,v)) if isinstance(v,list) else str(v)) for k,v in mat['parameters'].items()};E.SubElement(assets,'material',name=mat['name'],**params)
 # MuJoCo lacks the USD translucent diffuser shader. Approximate the white
 # front diffuser with two translucent layers so source LED eyes remain visible.
 E.SubElement(assets,'material',name='digit_mat_face_diffuser',rgba='.92 .94 .96 .35',specular='.3',shininess='.4')
 for visual in manifest['visuals']:
  E.SubElement(assets,'mesh',name=visual['name'],file=visual['file']);body=root.find(".//body[@name='"+visual['body']+"']")
  E.SubElement(body,'geom',name=visual['name'],type='mesh',mesh=visual['name'],material=('digit_mat_face_diffuser' if visual['source_geom'] in ['digit_mesh_41','digit_mesh_45'] else visual['material']),group='2',mass='0',contype='0',conaffinity='0')
 return apply_room_visuals(root)

def set_camera_near_plane(model):
 # MuJoCo scales znear by scene extent; default .01 becomes 9 cm in this room.
 model.vis.map.znear=.001/model.stat.extent
