"""Static hybrid appearance preview; not a rollout or a successful episode."""
import os
os.environ.setdefault('CUDA_HOME','/usr/local/cuda-12.8')
from pathlib import Path
from tote_layout import TOTE_CENTERS
import xml.etree.ElementTree as ET
import numpy as np
import torch
from gsplat import rasterization
from plyfile import PlyData
from PIL import Image
import mujoco
ROOT=Path(__file__).resolve().parents[1]
r=ET.parse(ROOT/'scene/layout.xml').getroot()
for w in r.findall('worldbody'):
 for g in w.findall('geom'):
  if g.get('name','').startswith('table_'):g.set('group','5')
for color in ['blue','gray']:
 for g in r.find(f".//body[@name='{color}_tote']").findall('geom'):g.set('group','5')
asset=r.find('asset');ET.SubElement(asset,'mesh',name='preview_tool_mesh',file=str(ROOT/'assets/stanley_stht60083/reconstruction/mesh_metric.obj'))
z=.777875+.015875+.01833028
body=ET.SubElement(r.find('worldbody'),'body',name='preview_tool',pos=f'.45 {TOTE_CENTERS["blue"][1]-.135} {z}',quat='.7071067811865476 0 0 .7071067811865476')
ET.SubElement(body,'geom',name='preview_tool',type='mesh',mesh='preview_tool_mesh',group='5',rgba='.8 .6 .1 1')
ET.SubElement(r.find('worldbody'),'camera',name='layout_top',pos='.46 0 2.8',xyaxes='0 -1 0 1 0 0',fovy='52')
model=mujoco.MjModel.from_xml_string(ET.tostring(r,encoding='unicode'));data=mujoco.MjData(model);mujoco.mj_forward(model,data)
from hybrid_renderer import HybridRenderer
bindings=[{'asset_id':'globalindustrial_318912gy','position':[.46,0,0]},
          {'asset_id':'uline_s22723blu','body_name':'blue_tote'},
          {'asset_id':'uline_s22723gr','body_name':'gray_tote'},
          {'asset_id':'stanley_stht60083','body_name':'preview_tool'}]
out=ROOT/'outputs/scene_preview_touching_totes_hd';out.mkdir(exist_ok=True)
renderer=HybridRenderer(model,bindings,np.where(model.geom_group==5)[0],1920,1080)
try:
 for camera in ['overview','head_rgb','right_wrist_rgb','layout_top']:
  Image.fromarray(renderer.render(data,camera)).save(out/f'{camera}.png')
  print('Rendered hybrid preview',camera,flush=True)
finally:renderer.close()
