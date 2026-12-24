"""Reusable room materials and lower-contrast lighting; no physics edits."""
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
def apply_room_visuals(root):
 assets=root.find('asset');world=root.find('worldbody')
 for name,file in [('room_floor_texture','concrete_floor_02_diff_4k.png'),('room_wall_texture','plastered_wall_02_diff_4k.png')]:
  node=assets.find(f"texture[@name='{name}']")
  if node is not None:node.set('file',str(ROOT/'assets/room_materials'/file))
 floor_tex=assets.find("texture[@name='room_floor_texture']")
 if floor_tex is not None:
  floor_tex.attrib.clear();floor_tex.attrib.update(name='room_floor_texture',type='2d',builtin='checker',width='512',height='512',rgb1='.63 .66 .68',rgb2='.60 .63 .65')
 settings={'room_floor_material':dict(texrepeat='1.666667 1.666667',rgba='1 1 1 1',specular='.12',shininess='.22',reflectance='0'),
           'room_wall_material':dict(texrepeat='.45 .45',rgba='1 1 1 1',specular='.015',shininess='.05'),
           'trim_material':dict(rgba='.46 .49 .50 1',specular='.15',shininess='.15')}
 for name,values in settings.items():
  node=assets.find(f"material[@name='{name}']")
  if node is not None:node.attrib.update(values)
 for node in world.findall('geom'):
  if node.get('name','').startswith('floor_joint_'):node.set('rgba','.47 .49 .50 1')
 for light in list(world.findall('light')):world.remove(light)
 ET.SubElement(world,'light',name='ceiling_key',pos='-.3 -.6 2.85',dir='.15 .15 -1',diffuse='.52 .51 .49',ambient='.12 .12 .12',specular='.025 .025 .025',castshadow='true',directional='false')
 ET.SubElement(world,'light',name='ceiling_fill',pos='1.2 1.2 2.7',dir='-.3 -.3 -1',diffuse='.38 .40 .43',ambient='.08 .08 .08',specular='.015 .015 .015',castshadow='false')
 visual=root.find('visual')
 if visual is None:visual=ET.SubElement(root,'visual')
 head=visual.find('headlight')
 if head is None:head=ET.SubElement(visual,'headlight')
 head.attrib.update(ambient='.48 .48 .48',diffuse='.42 .42 .42',specular='0 0 0')
 quality=visual.find('quality')
 if quality is None:quality=ET.SubElement(visual,'quality')
 quality.set('shadowsize','4096');quality.set('offsamples','4')
 return root
