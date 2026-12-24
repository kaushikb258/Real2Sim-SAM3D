import mujoco,numpy as np
m=mujoco.MjModel.from_xml_path('scene/layout.xml');d=mujoco.MjData(m)
w=m.body('right_wrist_yaw_link').id
for f in [0,.4,.8,1.2]:
 d.qpos[:]=0
 for name,v in [('thumb_0',0),('thumb_1',-f),('thumb_2',-f),('index_0',f),('index_1',f),('middle_0',f),('middle_1',f)]:d.qpos[m.joint('right_hand_'+name+'_joint').qposadr]=v
 mujoco.mj_forward(m,d);R=d.xmat[w].reshape(3,3)
 points=[]
 for name,tip in [('thumb_2',[0,.03,0]),('index_1',[.03,0,0]),('middle_1',[.03,0,0])]:
  b=m.body('right_hand_'+name+'_link').id;p=d.xpos[b]+d.xmat[b].reshape(3,3)@tip;points.append((R.T@(p-d.xpos[w])).round(3).tolist())
 print(f,points)
