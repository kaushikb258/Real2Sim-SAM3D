"""Build a fixed-body G1 scene with physical open totes (layout preview)."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import argparse,json
from tote_layout import TOTE_CENTERS, TOTE_QUAT, TOTE_GAP, PAIR_OFFSET_Y
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--gripper',choices=['dex1','dex3'],default='dex1')
args=parser.parse_args()
robot_dir=ROOT/'vendor/unitree_ros/robots/g1_description'
if args.gripper=='dex1':
    src=robot_dir/'g1_29dof_mode_15_with_dex1_1.urdf'
    urdf=ET.parse(src).getroot()
    compiler=urdf.find('mujoco/compiler');compiler.set('meshdir',str(robot_dir));compiler.set('fusestatic','false')
    converted=mujoco.MjModel.from_xml_string(ET.tostring(urdf,encoding='unicode'))
    (ROOT/'scene').mkdir(exist_ok=True)
    converted_path=ROOT/'scene/g1_dex1_import.xml'
    mujoco.mj_saveLastXML(str(converted_path),converted)
    root=ET.parse(converted_path).getroot()
else:
    src=robot_dir/'g1_29dof_with_hand_rev_1_0.xml'
    root=ET.parse(src).getroot()
root.find('compiler').set('meshdir',str(robot_dir if args.gripper=='dex1' else robot_dir/'meshes'))
for tag in ['actuator','sensor','visual','statistic']:
    for node in root.findall(tag):root.remove(node)
# Only seven right-arm joints and seven Dex3 joints remain dynamic.
active={}
for body in root.iter('body'):
    for joint in list(body.findall('joint')):
        name=joint.get('name','')
        if name.startswith('right_') and any(s in name for s in ['shoulder','elbow','wrist','hand','dex1']):
            active[name]=joint
            joint.set('damping','2' if 'dex1' in name else ('1' if 'hand' in name else '2'))
            joint.set('armature','.001' if 'dex1' in name else ('.005' if 'hand' in name else '.02'))
            if 'dex1' in name:
                joint.set('range','-.02 .0195615827')
                joint.set('actuatorfrcrange','-20 20')
        else:
            if name=='left_shoulder_pitch_joint':
                q=np.array(list(map(float,body.get('quat','1 0 0 0').split())))
                dq=np.zeros(4);mujoco.mju_axisAngle2Quat(dq,np.array([0.,1.,0.]),1.2)
                result=np.zeros(4);mujoco.mju_mulQuat(result,q,dq)
                body.set('quat',' '.join(map(str,result)))
            body.remove(joint)
# Hide duplicate collision geometry; separate visual meshes remain visible.
for body in root.iter('body'):
    if any(g.get('contype')=='0' for g in body.findall('geom')):
        for g in body.findall('geom'):
            if g.get('contype','1')!='0':
                g.set('rgba','0 0 0 0')
for world in root.findall('worldbody'):
    for g in list(world.findall('geom')):world.remove(g)
    for l in list(world.findall('light')):world.remove(l)
# Robot's right is -Y, and forward is +X.
pelvis=root.find(".//body[@name='pelvis']");pelvis.set('pos','0 0 0.793')
ET.SubElement(root,'option',timestep='0.002',gravity='0 0 -9.81',integrator='implicitfast',iterations='100',cone='elliptic')
vis=ET.SubElement(root,'visual');ET.SubElement(vis,'global',offwidth='1920',offheight='1080')
ET.SubElement(vis,'quality',shadowsize='8192',offsamples='4');ET.SubElement(vis,'headlight',ambient='.25 .25 .25',diffuse='.5 .5 .5',specular='.2 .2 .2')
world=root.find('worldbody')
ET.SubElement(world,'light',name='ceiling_key',pos='.2 -1.2 2.8',dir='.1 .2 -1',diffuse='.65 .62 .58',specular='.12 .12 .12',castshadow='true')
ET.SubElement(world,'light',name='window_fill',pos='1.5 .8 2.3',dir='-.3 -.3 -1',diffuse='.32 .36 .40',specular='.05 .05 .05',castshadow='false')
asset=root.find('asset')
for name,file,repeat,spec in [('floor','beige_wall_001_diff_4k.png','.8 .8','.12'),('wall','beige_wall_001_diff_4k.png','.333 .333','.025')]:
    ET.SubElement(asset,'texture',name='room_'+name+'_texture',type='2d',file=str(ROOT/'assets/room_materials'/file))
    ET.SubElement(asset,'material',name='room_'+name+'_material',texture='room_'+name+'_texture',texuniform='true',texrepeat=repeat,specular=spec,shininess='.08',reflectance='0',rgba='.65 .70 .74 1' if name=='floor' else '1 1 1 1')
ET.SubElement(asset,'material',name='trim_material',rgba='.25 .28 .30 1',specular='.25',shininess='.2')
ET.SubElement(world,'geom',name='room_floor',type='plane',size='3 3 .1',material='room_floor_material',friction='.8 .01 .001')
# Invisible wall boxes provide collision; oriented planes provide unstretched UVs.
for name,pos,size,face,quat in [
    ('back_wall','2 0 1.5','.05 2 1.5','1.949 0 1.5','.70710678 0 -.70710678 0'),
    ('rear_wall','-2 0 1.5','.05 2 1.5','-1.949 0 1.5','.70710678 0 .70710678 0'),
    ('side_wall','0 2 1.5','2 .05 1.5','0 1.949 1.5','.70710678 .70710678 0 0'),
    ('front_wall','0 -2 1.5','2 .05 1.5','0 -1.949 1.5','.70710678 -.70710678 0 0')]:
    ET.SubElement(world,'geom',name=name,type='box',pos=pos,size=size,rgba='0 0 0 0')
    ET.SubElement(world,'geom',name=name+'_finish',type='plane',pos=face,quat=quat,size='3 3 .01',material='room_wall_material',contype='0',conaffinity='0',mass='0')
for name,pos,size in [('back_baseboard','1.94 0 .055','.01 1.95 .055'),('rear_baseboard','-1.94 0 .055','.01 1.95 .055'),('side_baseboard','0 1.94 .055','1.95 .01 .055'),('front_baseboard','0 -1.94 .055','1.95 .01 .055')]:
    ET.SubElement(world,'geom',name=name,type='box',pos=pos,size=size,material='trim_material')
for index,line in enumerate(np.arange(-1.8,2,.6)):
    for axis in [0,1]:
        pos=[0.,0.,.0002];pos[axis]=float(line)
        size=[1.94,1.94,.00015];size[axis]=.001
        ET.SubElement(world,'geom',name=f'floor_joint_{axis}_{index}',type='box',pos=' '.join(map(str,pos)),size=' '.join(map(str,size)),rgba='.38 .40 .41 1',contype='0',conaffinity='0',mass='0')
top=.777875
ET.SubElement(world,'geom',name='table_top',type='box',pos=f'.46 0 {top-.01905}',size='.381 .762 .01905',rgba='.65 .46 .27 1',friction='.7 .01 .001')
for x in [.13,.79]:
    for y in [-.66,.66]:ET.SubElement(world,'geom',name=f'table_leg_{x}_{y}',type='box',pos=f'{x} {y} {(top-.0381)/2}',size=f'.025 .025 {(top-.0381)/2}',rgba='.4 .4 .42 1')
# Each tote has its own five-part collision shell. Envelope dimensions follow
# the listing; uniform shell thickness is an approximation of the ribbed walls.
for name,color in [('blue','.03 .32 .75 1'),('gray','.42 .44 .44 1')]:
    body=ET.SubElement(world,'body',name=name+'_tote',pos=' '.join(map(str,TOTE_CENTERS[name])),quat=' '.join(map(str,TOTE_QUAT)))
    hx,hy=.6096/2,.381/2; ix,iy=.5461/2,.3302/2; height=.127;base=.127-.111125
    geoms=[('base',(0,0,base/2),(hx,hy,base/2)),('front',(-(hx+ix)/2,0,height/2),((hx-ix)/2,hy,height/2)),('back',((hx+ix)/2,0,height/2),((hx-ix)/2,hy,height/2)),('right',(0,-(hy+iy)/2,height/2),(ix,(hy-iy)/2,height/2)),('left',(0,(hy+iy)/2,height/2),(ix,(hy-iy)/2,height/2))]
    for part,pos,size in geoms:ET.SubElement(body,'geom',name=name+'_'+part,type='box',pos=' '.join(map(str,pos)),size=' '.join(map(str,size)),rgba=color,friction='.6 .01 .001',condim='4')
def camera(parent,name,eye,target,fovy):
    eye=np.array(eye); z=eye-np.array(target);z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    ET.SubElement(parent,'camera',name=name,pos=' '.join(map(str,eye)),xyaxes=' '.join(map(str,np.r_[x,y])),fovy=str(fovy))
camera(world,'overview',[1.65,-1.8,1.75],[.35,0,.85],48)
torso=root.find(".//body[@name='torso_link']")
camera(torso,'head_rgb',[.12,0,.40],[.5,0,-.17],69)
wrist=root.find(".//body[@name='right_wrist_yaw_link']")
ET.SubElement(wrist,'site',name='right_grasp',pos='.1715 0 0' if args.gripper=='dex1' else '.136 .06 0',size='.008',rgba='1 0 0 0')
camera(wrist,'right_wrist_rgb',[.055,0,.055],[.1715,0,0],75)
act=ET.SubElement(root,'actuator')
for name,joint in active.items():
    ET.SubElement(act,'position',name=name,joint=name,kp='4000' if 'dex1' in name else ('12' if 'hand' in name else '120'),kv='20' if 'dex1' in name else ('1' if 'hand' in name else '12'),ctrlrange=joint.get('range'),forcerange=joint.get('actuatorfrcrange','-10 10'))
if args.gripper=='dex1':
    equality=ET.SubElement(root,'equality')
    ET.SubElement(equality,'joint',name='dex1_mechanical_coupling',joint1='right_dex1_finger_joint_1',joint2='right_dex1_finger_joint_2',polycoef='0 1 0 0 0',solref='.004 1')
# Imported convex link envelopes overlap at mechanically adjacent joints.
# Exclude nearby links within the same kinematic chain; retain arm/scene,
# finger/object, cross-finger, and non-adjacent robot contacts.
contact=ET.SubElement(root,'contact')
for ancestor in root.iter('body'):
    frontier=list(ancestor.findall('body'))
    for depth in range(3):
        for child in frontier:
            ET.SubElement(contact,'exclude',body1=ancestor.get('name'),body2=child.get('name'))
        frontier=[c for b in frontier for c in b.findall('body')]
output=ROOT/'scene';output.mkdir(exist_ok=True)
ET.indent(root);ET.ElementTree(root).write(output/'layout.xml',encoding='unicode')
m=mujoco.MjModel.from_xml_path(str(output/'layout.xml'))
metadata={'gripper':args.gripper,'source':str(src),'active_joints':list(active),'nu':m.nu,'nq':m.nq,'totes_yaw_deg':90,'tote_gap_m':TOTE_GAP,'tote_pair_offset_y_m':PAIR_OFFSET_Y,'status':'model_loaded; pick_and_place_not_validated'}
if args.gripper=='dex1':
    metadata.update(grasp_site_wrist_xyz=[.1715,0,0],jaw_aperture_formula_m='0.04587683454 + q_finger_1 + q_finger_2',model_aperture_range_m=[.00587683454,.085],force_cap_per_jaw_N=20,force_cap_total_N=40,manufacturer_gripper_mass_kg=.55,manufacturer_friction_test_payload_kg=5,manufacturer_url='https://www.unitree.com/mobile/Dex1-1/',note='Official collision mesh gives minimum opening 5.88 mm; do not assume it can pinch smaller objects. Mesh/inertial model may differ from current hardware.')
(output/'layout_metadata.json').write_text(json.dumps(metadata,indent=2))
print('Built',output/'layout.xml','with',len(active),'active joints and',args.gripper)
